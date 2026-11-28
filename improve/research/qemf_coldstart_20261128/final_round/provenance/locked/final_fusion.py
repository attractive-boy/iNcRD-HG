"""Validation-fixed fusion of the profile and entity-masked neural branches."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "neural_round"))
import profile_transfer as profile
import neural_cold as neural
from entity_masking import entity_masked_features


def hashes():
    return dict(final_fusion=profile.digest(__file__), profile=profile.implementation_hashes(),
                neural=neural.code_hashes())


def all_jobs():
    return [(kind, dataset, fold) for kind in ("rna", "drug")
            for dataset in ("MiDrug", "MDR", "MDS") for fold in range(5)]


def source_scores(kind, dataset, fold, part):
    data, graph, groups, attributes, association, split = profile.load_inputs(kind, dataset, fold, include_test=part == "test")
    ids = groups["val" if part == "val" else "test"]
    profile_path = profile.HERE / "validation" / f"{kind}_{dataset}_f{fold}_selection.json"
    neural_path = neural.HERE / "validation" / f"{kind}_{dataset}_f{fold}_selection.json"
    p = json.loads(profile_path.read_text())
    n = json.loads(neural_path.read_text())
    assert p["implementation_sha256"] == profile.implementation_hashes()
    assert n["code_sha256"] == neural.code_hashes()
    assert p["split_sha256"] == n["split_sha256"] == profile.digest(split)
    source_hashes = dict(profile_selection=profile.digest(profile_path), neural_selection=profile.digest(neural_path),
                         split=profile.digest(split), code=hashes())
    experts = ("qemf", "coldmask") if kind == "drug" else ("qemf",)
    baselines = {expert: profile.qemf_scores(kind, dataset, fold, part, data, graph, ids, "cpu", expert)
                 for expert in experts}
    sources = {expert: matrix.copy() for expert, matrix in baselines.items()}
    entity, _ = entity_masked_features(kind, dataset, fold, graph, groups["train"], "cpu")
    features = profile.feature_sources(attributes, entity)
    if kind == "drug":
        masked, _ = entity_masked_features(kind, dataset, fold, graph, groups["train"], "cpu", "coldmask")
        features.update(coldmask_gnn=masked,
                        combined_coldmask=profile.feature_sources(attributes, masked)["combined"])
    operators = profile.candidate_operators(graph, kind, association)
    for criterion in ("auc", "ndcg10"):
        sources["profile_" + criterion] = profile.predict_selected(p["selected"][criterion], baselines,
                                                                  features, groups["train"], association, ids, operators)
    prepared = neural.tensor_contexts(kind, dataset, fold, data, graph, groups, "cpu")
    queries = torch.as_tensor(ids, dtype=torch.long)
    for criterion in ("auc", "ndcg10", "ndcg30"):
        recipe = n["selected"][criterion]["recipe"]
        if recipe["beta"]:
            checkpoint = neural.HERE / recipe["checkpoint"]
            assert recipe["checkpoint_sha256"] == profile.digest(checkpoint)
            model = neural.InductiveDecoder(prepared)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
            model.eval()
            with torch.no_grad():
                score = model(prepared["full"], queries, kind).numpy().astype(np.float64)
        else:
            score = None
        sources["neural_" + criterion] = neural.replay_fusion(recipe, score, baselines)
    return data, ids, sources, source_hashes


def simplex(names):
    choices = [counts for counts in itertools.product(range(5), repeat=len(names)) if sum(counts) == 4]
    choices.sort(key=lambda counts: (sum(count > 0 for count in counts), tuple(-count for count in counts)))
    for counts in choices:
        yield {name: count / 4 for name, count in zip(names, counts) if count}


def transformed(sources, mode, stats=None):
    if mode == "row":
        return {name: (matrix - matrix.mean(1, keepdims=True)) /
                np.maximum(matrix.std(1, keepdims=True), 1e-6) for name, matrix in sources.items()}, None
    if stats is None:
        stats = {name: dict(mean=float(matrix.mean()), scale=max(float(matrix.std()), 1e-6))
                 for name, matrix in sources.items()}
    values = {name: (matrix - stats[name]["mean"]) / stats[name]["scale"] for name, matrix in sources.items()}
    return values, stats


def predict(recipe, sources):
    subset = {name: sources[name] for name in recipe["weights"]}
    values, _ = transformed(subset, recipe["normalization"], recipe.get("statistics"))
    return sum(weight * values[name] for name, weight in recipe["weights"].items())


def select(kind, dataset, fold):
    assert not (HERE / "selection_lock.json").exists()
    data, ids, sources, source_hashes = source_scores(kind, dataset, fold, "val")
    side = 0 if kind == "rna" else 1
    known = profile.known_matrix(data, "val", ids, sources["qemf"].shape[1], side)
    best, records = {}, []
    classification = ["qemf"] + (["coldmask"] if kind == "drug" else []) + ["profile_auc", "neural_auc"]
    ranking = ["qemf"] + (["coldmask"] if kind == "drug" else []) + ["profile_ndcg10", "neural_ndcg10" if kind == "rna" else "neural_ndcg30"]
    rank_criterion = "ndcg10" if kind == "rna" else "ndcg30"
    probe = profile.validation_metrics(sources["qemf"], data, ids, known, side)
    if probe[rank_criterion] is None:
        rank_criterion = "ndcg10" if probe["ndcg10"] is not None else "auc"
    for task, names, criterion, modes in (("classification", classification, "auc", ("global",)),
                                          ("ranking", ranking, rank_criterion, ("global", "row"))):
        subset = {name: sources[name] for name in names}
        for mode in modes:
            values, stats = transformed(subset, mode)
            for weights in simplex(names):
                score = sum(weight * values[name] for name, weight in weights.items())
                metrics = profile.validation_metrics(score, data, ids, known, side)
                recipe = dict(weights=weights, normalization=mode, criterion=criterion,
                              statistics=stats if mode == "global" else None)
                records.append(dict(task=task, recipe=recipe, validation=metrics))
                if task not in best or metrics[criterion] > best[task]["validation"][criterion] + 1e-12:
                    best[task] = dict(recipe=recipe, validation=metrics)
        replay = profile.validation_metrics(predict(best[task]["recipe"], sources), data, ids, known, side)
        assert replay == best[task]["validation"]
    output = dict(kind=kind, dataset=dataset, fold=fold, selected=best, source_sha256=source_hashes,
                  code_sha256=hashes(), test_labels_read=False, validation_replay_verified=True,
                  classification_selection="validation AUC", ranking_selection=rank_criterion,
                  drug_primary_comparison="Use the AUC-selected classification recipe for manuscript-matched drug ranking.")
    path = HERE / "validation" / f"{kind}_{dataset}_f{fold}_selection.json"
    profile.write_json(path, output)
    profile.write_json(path.with_name(path.stem + "_search.json"), records)
    print(json.dumps(dict(kind=kind, dataset=dataset, fold=fold,
                         selected={task: value["validation"] for task, value in best.items()})), flush=True)


def evaluate(kind, dataset, fold):
    path = HERE / "validation" / f"{kind}_{dataset}_f{fold}_selection.json"
    selected = json.loads(path.read_text())
    lock = json.loads((HERE / "selection_lock.json").read_text())
    assert lock["code_sha256"] == selected["code_sha256"] == hashes()
    assert lock["selections"][path.name] == profile.digest(path)
    data, ids, sources, source_hashes = source_scores(kind, dataset, fold, "test")
    assert selected["source_sha256"] == source_hashes
    side = 0 if kind == "rna" else 1
    known = profile.known_matrix(data, "test", ids, sources["qemf"].shape[1], side)
    values = dict(baseline_qemf=sources["qemf"], fusion_auc=predict(selected["selected"]["classification"]["recipe"], sources),
                  fusion_ranking=predict(selected["selected"]["ranking"]["recipe"], sources))
    if kind == "drug":
        values["baseline_coldmask"] = sources["coldmask"]
    output = dict(kind=kind, dataset=dataset, fold=fold, selection_sha256=profile.digest(path),
                  code_sha256=hashes(), source_sha256=source_hashes, rows={}, ranking={})
    for name, matrix in values.items():
        sample = profile.sampled_scores(matrix, data["test_pairs"], ids, side)
        output["rows"][name] = dict(auc=float(roc_auc_score(data["test_y"], sample)),
                                   ap=float(average_precision_score(data["test_y"], sample)))
        output["ranking"][name] = dict(annotated=profile.ranking_records(matrix, known, ids, 0),
                                       eligible=profile.ranking_records(matrix, known, ids, 10 if kind == "rna" else 30))
    np.savez_compressed(HERE / "results" / f"{kind}_{dataset}_f{fold}_scores.npz", entities=ids, known_positive=known, **values)
    profile.write_json(HERE / "results" / f"{kind}_{dataset}_f{fold}.json", output)
    print(json.dumps(dict(kind=kind, dataset=dataset, fold=fold, rows=output["rows"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "evaluate"))
    parser.add_argument("--kind", choices=("rna", "drug"), required=True)
    parser.add_argument("--dataset", choices=("MiDrug", "MDR", "MDS"), required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    args = parser.parse_args()
    for folder in ("validation", "results", "logs"):
        (HERE / folder).mkdir(exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.phase == "select":
            select(args.kind, args.dataset, args.fold)
        else:
            evaluate(args.kind, args.dataset, args.fold)


if __name__ == "__main__":
    main()
