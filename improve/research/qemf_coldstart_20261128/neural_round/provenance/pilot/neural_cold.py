"""Inductive decoder trained in physically entity-masked graph contexts."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from profile_transfer import (digest, expert_stem, load_inputs, known_matrix, qemf_scores,
                              ranking_records, sampled_scores, validation_metrics, write_json)
from entity_masking import QueryHollowEncoder
from incrd_hg_m123.engine import seed_all
from sklearn.metrics import average_precision_score, roc_auc_score


def code_hashes():
    return {name: digest(path) for name, path in
            (("neural_cold.py", Path(__file__)),
             ("profile_transfer.py", HERE.parent / "profile_transfer.py"),
             ("entity_masking.py", HERE.parent / "entity_masking.py"))}


def tensor_contexts(kind, dataset, fold, data, graph, groups, device):
    teacher = "coldmask" if kind == "drug" else "qemf"
    checkpoint = expert_stem(kind, dataset, fold, teacher).with_suffix(".pt")
    hashes = dict(checkpoint_sha256=digest(checkpoint), source_sha256=digest(__file__))
    cache = HERE / "cache" / f"contexts_{kind}_{dataset}_f{fold}.pt"
    if cache.exists():
        value = torch.load(cache, map_location=device)
        assert value["hashes"] == hashes
        return value
    graph = graph.clone().to(device)
    encoder = QueryHollowEncoder(graph, 256, 2).to(device)
    with torch.no_grad():
        encoder.original(graph.x_dict, graph.edge_index_dict)
    state = torch.load(checkpoint, map_location=device)
    encoder.load_state_dict({key[len("encoder."):]: value for key, value in state.items()
                             if key.startswith("encoder.")})
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    node, partner = ("miRNA", "drug") if kind == "rna" else ("drug", "miRNA")
    side = 0 if kind == "rna" else 1
    target = graph["miRNA", "MiDrug", "drug"].edge_index
    blocks = np.array_split(np.random.RandomState(42).permutation(groups["train"]), 5)
    contexts = []
    audits = []
    with torch.no_grad():
        full = encoder.original(graph.x_dict, graph.edge_index_dict)
        full = {name: full[name].detach() for name in ("miRNA", "drug")}
        for block in blocks:
            ids = np.sort(block)
            alternate = graph.clone()
            keep = ~torch.isin(target[side], torch.as_tensor(ids, device=device))
            edge = target[:, keep]
            alternate["miRNA", "MiDrug", "drug"].edge_index = edge
            alternate["drug", "rev_MiDrug", "miRNA"].edge_index = edge.flip(0)
            assert not torch.isin(edge[side], torch.as_tensor(ids, device=device)).any()
            z = encoder.original(alternate.x_dict, alternate.edge_index_dict)
            z = {name: z[name].detach() for name in ("miRNA", "drug")}
            contexts.append(dict(ids=torch.as_tensor(ids, dtype=torch.long, device=device), states=z))
            audits.append(dict(entities=ids.tolist(), removed_positive_edges=int((~keep).sum()),
                               remaining_positive_edges=int(edge.shape[1]), masked_target_degree=0))
        cold = torch.cat([ctx["states"][node][ctx["ids"]] for ctx in contexts])
        partner_ids = np.unique(data["train_pairs"][:, 1 - side])
        warm = torch.cat([ctx["states"][partner][partner_ids] for ctx in contexts])
        stats = {}
        attributes = {}
        for col, name in enumerate(("miRNA", "drug")):
            seen = np.unique(data["train_pairs"][:, col])
            x = graph[name].x
            attributes[name] = ((x - x[seen].mean(0)) / x[seen].std(0, unbiased=False).clamp(min=1e-3)).clamp(-8, 8)
            fit = cold if name == node else warm
            stats[name] = dict(mean=fit.mean(0), sd=fit.std(0, unbiased=False).clamp(min=1e-3))
    value = dict(hashes=hashes, teacher=teacher, contexts=contexts, full=full,
                 stats=stats, attributes=attributes, audit=audits)
    def cpu(value):
        if torch.is_tensor(value):
            return value.cpu()
        if isinstance(value, dict):
            return {key: cpu(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cpu(item) for item in value]
        return value
    torch.save(cpu(value), cache)
    del encoder
    torch.cuda.empty_cache()
    return value


class InductiveDecoder(nn.Module):
    def __init__(self, prepared):
        super().__init__()
        for name, short in (("miRNA", "rna"), ("drug", "drug")):
            attrs = prepared["attributes"][name]
            self.register_buffer(short + "_attributes", attrs)
            self.register_buffer(short + "_mean", prepared["stats"][name]["mean"])
            self.register_buffer(short + "_sd", prepared["stats"][name]["sd"])
            network = nn.Sequential(nn.Linear(attrs.shape[1] + 256, 128), nn.LeakyReLU(.1),
                                    nn.Dropout(.2), nn.Linear(128, 64), nn.LayerNorm(64))
            setattr(self, short + "_projection", network)
            bias = nn.Linear(64, 1)
            nn.init.zeros_(bias.weight)
            nn.init.zeros_(bias.bias)
            setattr(self, short + "_bias", bias)

    def embedding(self, states, name, short):
        graph = ((states[name] - getattr(self, short + "_mean")) / getattr(self, short + "_sd")).clamp(-8, 8)
        values = torch.cat((getattr(self, short + "_attributes"), graph), 1)
        return getattr(self, short + "_projection")(values)

    def forward(self, states, ids, kind):
        r = self.embedding(states, "miRNA", "rna")
        d = self.embedding(states, "drug", "drug")
        rb, db = self.rna_bias(r).flatten(), self.drug_bias(d).flatten()
        if kind == "rna":
            return r[ids] @ d.T / math.sqrt(64) + rb[ids, None] + db[None, :]
        return d[ids] @ r.T / math.sqrt(64) + db[ids, None] + rb[None, :]


def hard_negative_ranking(scores, known, k):
    positive_row, positive_col = known.nonzero(as_tuple=True)
    if not len(positive_row):
        return scores.sum() * 0
    negatives = scores.masked_fill(known, -torch.inf)
    hard = negatives.topk(min(k, scores.shape[1]), dim=1).values
    finite = torch.isfinite(hard)
    losses = F.softplus(hard[positive_row] - scores[positive_row, positive_col, None])
    losses = (losses * finite[positive_row]).sum(1) / finite[positive_row].sum(1).clamp(min=1)
    counts = known.sum(1)
    per_entity = scores.new_zeros(len(scores)).index_add(0, positive_row, losses)
    return (per_entity / counts.clamp(min=1))[counts > 0].mean()


def prepare_training(prepared, data, association, kind, device):
    side = 0 if kind == "rna" else 1
    output = []
    for ctx in prepared["contexts"]:
        ids = ctx["ids"].cpu().numpy()
        retain = np.isin(data["train_pairs"][:, side], ids)
        pairs = data["train_pairs"][retain]
        output.append(dict(states=ctx["states"], ids=ctx["ids"],
                           row=torch.as_tensor(np.searchsorted(ids, pairs[:, side]), device=device),
                           col=torch.as_tensor(pairs[:, 1 - side], device=device),
                           y=torch.as_tensor(data["train_y"][retain], dtype=torch.float32, device=device),
                           known=torch.as_tensor(association[ids] != 0, device=device)))
    return output


def replay_fusion(recipe, neural, baselines):
    baseline = baselines[recipe["expert"]]
    if not recipe["beta"]:
        return baseline.copy()
    return ((1 - recipe["beta"]) * (baseline - recipe["baseline_mean"]) / recipe["baseline_scale"]
            + recipe["beta"] * (neural - recipe["neural_mean"]) / recipe["neural_scale"])


def select(kind, dataset, fold, device, epochs):
    started = time.monotonic()
    assert not (HERE / "selection_lock.json").exists()
    data, graph, groups, _, association, split = load_inputs(kind, dataset, fold)
    side = 0 if kind == "rna" else 1
    ids = groups["val"]
    known = known_matrix(data, "val", ids, association.shape[1], side)
    experts = ("qemf", "coldmask") if kind == "drug" else ("qemf",)
    baselines = {expert: qemf_scores(kind, dataset, fold, "val", data, graph, ids, device, expert)
                 for expert in experts}
    base_metrics = {expert: validation_metrics(scores, data, ids, known, side)
                    for expert, scores in baselines.items()}
    base_stats = {expert: (float(scores.mean()), max(float(scores.std()), 1e-6))
                  for expert, scores in baselines.items()}
    best = {}
    for criterion in ("auc", "ndcg10", "ndcg30"):
        expert = max(experts, key=lambda e: base_metrics[e][criterion] if base_metrics[e][criterion] is not None else -1)
        mean, scale = base_stats[expert]
        best[criterion] = dict(recipe=dict(beta=0, expert=expert, baseline_mean=mean, baseline_scale=scale),
                               validation=base_metrics[expert])
    prepared = tensor_contexts(kind, dataset, fold, data, graph, groups, device)
    training = prepare_training(prepared, data, association, kind, device)
    queries = torch.as_tensor(ids, dtype=torch.long, device=device)
    records = []
    for rank_weight in (0., .05, .2):
        seed_all(42)
        model = InductiveDecoder(prepared).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        rng = np.random.RandomState(20261128 + fold)
        directory = HERE / "fits" / f"{kind}_{dataset}_f{fold}" / ("rank_" + str(rank_weight))
        directory.mkdir(parents=True, exist_ok=True)
        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            for index in rng.permutation(len(training)):
                context = training[int(index)]
                optimizer.zero_grad()
                score = model(context["states"], context["ids"], kind)
                classification = F.binary_cross_entropy_with_logits(score[context["row"], context["col"]], context["y"])
                ranking = hard_negative_ranking(score, context["known"], 10 if kind == "rna" else 30)
                loss = classification + rank_weight * ranking
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                losses.append((float(classification.detach()), float(ranking.detach())))
            if epoch % 5:
                continue
            model.eval()
            with torch.no_grad():
                neural = model(prepared["full"], queries, kind).cpu().numpy().astype(np.float64)
            mean, scale = float(neural.mean()), max(float(neural.std()), 1e-6)
            raw_metrics = validation_metrics(neural, data, ids, known, side)
            records.append(dict(stage="decoder", rank_weight=rank_weight, epoch=epoch,
                                bce=float(np.mean([loss[0] for loss in losses])),
                                hard_rank_loss=float(np.mean([loss[1] for loss in losses])), validation=raw_metrics))
            checkpoint = directory / f"epoch_{epoch:03d}.pt"
            save = False
            for expert in experts:
                base_mean, base_scale = base_stats[expert]
                for beta in (.25, .5, .75, 1.):
                    recipe = dict(expert=expert, beta=beta, rank_weight=rank_weight, epoch=epoch,
                                  checkpoint=str(checkpoint.relative_to(HERE)),
                                  baseline_mean=base_mean, baseline_scale=base_scale,
                                  neural_mean=mean, neural_scale=scale)
                    fused = replay_fusion(recipe, neural, baselines)
                    metrics = validation_metrics(fused, data, ids, known, side)
                    records.append(dict(stage="fusion", recipe=recipe, validation=metrics))
                    for criterion in best:
                        value, previous = metrics[criterion], best[criterion]["validation"][criterion]
                        if value is not None and (previous is None or value > previous + 1e-12):
                            best[criterion] = dict(recipe=recipe, validation=metrics)
                            save = True
            if save:
                torch.save({name: value.cpu() for name, value in model.state_dict().items()}, checkpoint)
            if epoch % 50 == 0:
                print(json.dumps(dict(kind=kind, dataset=dataset, fold=fold, rank_weight=rank_weight,
                                      epoch=epoch, pure_decoder_validation=raw_metrics)), flush=True)
        del optimizer, model
        torch.cuda.empty_cache()
    for selected in best.values():
        recipe = selected["recipe"]
        if recipe["beta"]:
            checkpoint = HERE / recipe["checkpoint"]
            recipe["checkpoint_sha256"] = digest(checkpoint)
            model = InductiveDecoder(prepared).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device))
            model.eval()
            with torch.no_grad():
                neural = model(prepared["full"], queries, kind).cpu().numpy().astype(np.float64)
        else:
            neural = None
        scores = replay_fusion(recipe, neural, baselines)
        metrics = validation_metrics(scores, data, ids, known, side)
        for name, value in metrics.items():
            expected = selected["validation"][name]
            assert (value is None and expected is None) or abs(value - expected) < 1e-12
    output = dict(kind=kind, dataset=dataset, fold=fold, selected=best, baseline_validation=base_metrics,
                  split_sha256=digest(split), code_sha256=code_hashes(), teacher=prepared["teacher"],
                  teacher_checkpoint_sha256=prepared["hashes"]["checkpoint_sha256"],
                  masked_context_audit=prepared["audit"], test_labels_read=False, validation_replay_verified=True,
                  epochs=epochs, rank_weights=[0., .05, .2], seconds=time.monotonic() - started,
                  classification_selection="validation AUC", rna_ranking_selection="validation NDCG@10",
                  drug_primary_ranking_selection="validation AUC", drug_secondary_ranking_selection="validation NDCG@30")
    path = HERE / "validation" / f"{kind}_{dataset}_f{fold}_selection.json"
    write_json(path, output)
    write_json(path.with_name(path.stem + "_search.json"), records)
    print(json.dumps(output), flush=True)
    return output


def evaluate(kind, dataset, fold, device):
    path = HERE / "validation" / f"{kind}_{dataset}_f{fold}_selection.json"
    chosen = json.loads(path.read_text())
    lock = json.loads((HERE / "selection_lock.json").read_text())
    assert lock["code_sha256"] == chosen["code_sha256"] == code_hashes()
    assert lock["selections"][path.name] == digest(path)
    data, graph, groups, _, association, split = load_inputs(kind, dataset, fold, include_test=True)
    assert chosen["split_sha256"] == digest(split)
    side = 0 if kind == "rna" else 1
    ids = groups["test"]
    known = known_matrix(data, "test", ids, association.shape[1], side)
    experts = ("qemf", "coldmask") if kind == "drug" else ("qemf",)
    baselines = {expert: qemf_scores(kind, dataset, fold, "test", data, graph, ids, device, expert)
                 for expert in experts}
    prepared = tensor_contexts(kind, dataset, fold, data, graph, groups, device)
    assert chosen["teacher_checkpoint_sha256"] == prepared["hashes"]["checkpoint_sha256"]
    queries = torch.as_tensor(ids, dtype=torch.long, device=device)
    scores = {"baseline_qemf": baselines["qemf"]}
    if kind == "drug":
        scores["baseline_coldmask"] = baselines["coldmask"]
    for criterion, selected in chosen["selected"].items():
        recipe = selected["recipe"]
        if recipe["beta"]:
            checkpoint = HERE / recipe["checkpoint"]
            assert recipe["checkpoint_sha256"] == digest(checkpoint)
            model = InductiveDecoder(prepared).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device))
            model.eval()
            with torch.no_grad():
                neural = model(prepared["full"], queries, kind).cpu().numpy().astype(np.float64)
        else:
            neural = None
        scores["neural_" + criterion] = replay_fusion(recipe, neural, baselines)
    output = dict(kind=kind, dataset=dataset, fold=fold, selection_sha256=digest(path),
                  split_sha256=digest(split), code_sha256=code_hashes(), rows={}, ranking={})
    for name, matrix in scores.items():
        sample = sampled_scores(matrix, data["test_pairs"], ids, side)
        output["rows"][name] = dict(auc=float(roc_auc_score(data["test_y"], sample)),
                                   ap=float(average_precision_score(data["test_y"], sample)))
        output["ranking"][name] = dict(annotated=ranking_records(matrix, known, ids, 0),
                                       eligible=ranking_records(matrix, known, ids, 10 if kind == "rna" else 30))
    np.savez_compressed(HERE / "results" / f"{kind}_{dataset}_f{fold}_scores.npz",
                        entities=ids, known_positive=known, **scores)
    write_json(HERE / "results" / f"{kind}_{dataset}_f{fold}.json", output)
    print(json.dumps(dict(kind=kind, dataset=dataset, fold=fold, rows=output["rows"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "evaluate"))
    parser.add_argument("--kind", choices=("rna", "drug"), required=True)
    parser.add_argument("--dataset", choices=("MiDrug", "MDR", "MDS"), required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()
    for folder in ("cache", "validation", "results", "logs", "fits"):
        (HERE / folder).mkdir(exist_ok=True)
    torch.set_num_threads(2)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    with threadpool_limits(limits=2):
        if args.phase == "select":
            select(args.kind, args.dataset, args.fold, args.device, args.epochs)
        else:
            evaluate(args.kind, args.dataset, args.fold, args.device)


if __name__ == "__main__":
    main()
