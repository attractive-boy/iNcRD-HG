"""Train-only inductive profile transfer added to frozen QEMF-MDA scores.

The pilot reads only training/validation labels. Final evaluation is a
separate command, after selection files have been written and hashed.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
REFERENCE = PROJECT / "outputs/m123_experiments_20261007"
sys.path.insert(0, str(REFERENCE))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def implementation_hashes():
    return {name: digest(HERE / name)
            for name in ("profile_transfer.py", "entity_masking.py")}


def expert_stem(kind, dataset, fold, expert):
    if expert == "qemf":
        return REFERENCE / "results" / f"cold_{kind}_111_{dataset}_f{fold}_s42"
    assert expert == "coldmask" and kind == "drug"
    return REFERENCE.parent / "m123_strengthening_20261007/results" / f"coldmask_{dataset}_f{fold}_s42"


def checkpoint_hashes(kind, dataset, fold):
    experts = ("qemf", "coldmask") if kind == "drug" else ("qemf",)
    return {expert: digest(expert_stem(kind, dataset, fold, expert).with_suffix(".pt")) for expert in experts}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_inputs(kind, dataset, fold, include_test=False):
    import torch
    from incrd_hg_m123.data import build_graph

    split = REFERENCE / "splits" / f"cold_{kind}_{dataset}_f{fold}.npz"
    with np.load(split) as saved:
        parts = ("train", "val", "test") if include_test else ("train", "val")
        data = {f"{p}_{suffix}": saved[f"{p}_{suffix}"]
                for p in parts for suffix in ("pairs", "y")}
    side = 0 if kind == "rna" else 1
    groups = {p: np.unique(data[p + "_pairs"][:, side]) for p in parts}
    for i, left in enumerate(parts):
        for right in parts[i + 1:]:
            assert not np.intersect1d(groups[left], groups[right]).size
    # The reference Adapter expects both held-out pair arrays, but never uses
    # their labels. During the pilot the test placeholder is the validation
    # array, so actual test labels are not even read by this process.
    graph = build_graph(data, dataset)
    pos = data["train_pairs"][data["train_y"] == 1]
    target = graph["miRNA", "MiDrug", "drug"].edge_index.numpy().T
    assert np.array_equal(pos, target)
    assert not np.isin(target[:, side], groups["val"]).any()
    if include_test:
        assert not np.isin(target[:, side], groups["test"]).any()
    features = graph["miRNA" if kind == "rna" else "drug"].x.numpy().astype(np.float64)
    n_candidates = graph["drug" if kind == "rna" else "miRNA"].num_nodes
    association = np.zeros((len(features), n_candidates), dtype=np.float64)
    association[pos[:, side], pos[:, 1 - side]] = 1
    assert not association[groups["val"]].any()
    if include_test:
        assert not association[groups["test"]].any()
    return data, graph, groups, features, association, split


def known_matrix(data, part, entities, n_candidates, side):
    known = np.zeros((len(entities), n_candidates), dtype=bool)
    positive = data[part + "_pairs"][data[part + "_y"] == 1]
    known[np.searchsorted(entities, positive[:, side]), positive[:, 1 - side]] = True
    return known


def sampled_scores(scores, pairs, entities, side):
    positions = np.searchsorted(entities, pairs[:, side])
    assert np.array_equal(entities[positions], pairs[:, side])
    return scores[positions, pairs[:, 1 - side]]


def ndcg(known, scores, k, min_positive):
    eligible = known.sum(1) > min_positive
    if not eligible.any():
        return None
    y, z = known[eligible], scores[eligible]
    order = np.argsort(-z, axis=1, kind="stable")[:, :k]
    hits = np.take_along_axis(y, order, axis=1)
    discount = 1 / np.log2(np.arange(k) + 2)
    ideal = np.array([discount[:min(k, int(n))].sum() for n in y.sum(1)])
    return float(((hits * discount).sum(1) / ideal).mean())


def validation_metrics(scores, data, entities, known, side):
    sample = sampled_scores(scores, data["val_pairs"], entities, side)
    return dict(auc=float(roc_auc_score(data["val_y"], sample)),
                ap=float(average_precision_score(data["val_y"], sample)),
                ndcg10=ndcg(known, scores, 10, 10),
                ndcg30=ndcg(known, scores, 30, 30))


def qemf_scores(kind, dataset, fold, part, data, graph, entities, device, expert="qemf"):
    import torch
    from incrd_hg_m123.adapter import Adapter
    from incrd_hg_m123.config import ModelConfig
    from incrd_hg_m123.engine import seed_all

    stem = expert_stem(kind, dataset, fold, expert)
    checkpoint = stem.with_suffix(".pt")
    config = json.loads(stem.with_suffix(".json").read_text())
    split = REFERENCE / "splits" / f"cold_{kind}_{dataset}_f{fold}.npz"
    source_hashes = dict(checkpoint_sha256=digest(checkpoint), split_sha256=digest(split))
    assert config["checkpoint_sha256"] == source_hashes["checkpoint_sha256"]
    assert config["split_sha256"] == source_hashes["split_sha256"]
    cache = HERE / "cache" / f"{expert}_{kind}_{dataset}_f{fold}_{part}.npz"
    if cache.exists():
        with np.load(cache) as saved:
            assert all(str(saved[key]) == value for key, value in source_hashes.items())
            assert np.array_equal(saved["entities"], entities)
            return saved["scores"].copy()
    side = 0 if kind == "rna" else 1
    n_candidates = graph["drug" if side == 0 else "miRNA"].num_nodes
    candidates = np.arange(n_candidates)
    pairs = (np.column_stack((np.repeat(entities, n_candidates), np.tile(candidates, len(entities))))
             if side == 0 else
             np.column_stack((np.tile(candidates, len(entities)), np.repeat(entities, n_candidates))))
    adapter_data = dict(data)
    if "test_pairs" not in adapter_data:
        adapter_data["test_pairs"] = data["val_pairs"]
    mc = dict(config["config"].get("model_config", asdict(ModelConfig())))
    mc["ncn_rels"] = tuple(mc["ncn_rels"])
    mc["ease_lambdas"] = tuple(mc["ease_lambdas"])
    seed_all(42)
    adapter = Adapter(adapter_data, graph.clone(), device, ModelConfig(**mc))
    adapter.model.load_state_dict(torch.load(checkpoint, map_location=device))
    adapter.model.eval()
    blocks = []
    with torch.no_grad():
        for start in range(0, len(pairs), 512):
            index = torch.tensor(pairs[start:start + 512].T.copy(), dtype=torch.long, device=device)
            raw = adapter.model(index, adapter.ps, (adapter.ps.qis(*index) - adapter.mu) / adapter.sd,
                                adapter.ps.ease(*index), adapter.dense)
            blocks.append(raw.cpu().numpy())
    scores = np.concatenate(blocks).reshape(len(entities), n_candidates).astype(np.float64)
    assert np.isfinite(scores).all()
    # Check that reconstructed scores match the archived sampled prediction.
    with np.load(stem.with_name(stem.name + "_predictions.npz")) as saved:
        sample = sampled_scores(scores, saved[part + "_pairs"], entities, side)
        probability = 1 / (1 + np.exp(-np.clip(sample, -700, 700)))
        assert np.max(np.abs(probability - saved[part + "_probability"])) < 2e-5
    np.savez_compressed(cache, scores=scores, entities=entities, **source_hashes)
    del adapter
    torch.cuda.empty_cache()
    return scores


def feature_view(features, train_ids, mode):
    x = features.copy()
    if mode != "raw":
        x -= features[train_ids].mean(0)
    if mode == "standardized":
        x /= np.maximum(features[train_ids].std(0), 1e-3)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def kernel(x, left, right, family, gamma=1):
    value = np.clip(x[left] @ x[right].T, -1, 1)
    if family == "rbf":
        value = np.exp(-gamma * (2 - 2 * value))
    elif family == "poly":
        value = ((value + 1) / 2) ** 2
    return value


def fit_profile(features, train_ids, association, config, query_ids):
    if config["family"] == "prior":
        return np.broadcast_to(association[train_ids].mean(0), (len(query_ids), association.shape[1])).copy()
    x = feature_view(features, train_ids, config["view"])
    cross = kernel(x, query_ids, train_ids, config["family"], config.get("gamma", 1))
    target = association[train_ids]
    intercept = target.mean(0) if config.get("intercept", False) else np.zeros(target.shape[1])
    target = target - intercept
    if config["family"] == "knn":
        order = np.argsort(-cross, axis=1, kind="stable")[:, :min(config["k"], len(train_ids))]
        weight = np.exp((np.take_along_axis(cross, order, axis=1) - cross.max(1, keepdims=True)) / .1)
        weight /= np.maximum(weight.sum(1, keepdims=True), 1e-12)
        result = np.einsum("ij,ijk->ik", weight, target[order])
    else:
        gram = kernel(x, train_ids, train_ids, config["family"], config.get("gamma", 1))
        eigenvalues, vectors = eigh(gram, check_finite=False)
        projected_cross = cross @ vectors
        result = projected_cross @ ((vectors.T @ target) / (np.maximum(eigenvalues, 0)[:, None] + config["ridge"]))
    return result + intercept


def profile_grid(features, train_ids, association, query_ids, compact=False):
    target = association[train_ids]
    views = ("centered", "standardized") if compact else ("raw", "centered", "standardized")
    for view in views:
        x = feature_view(features, train_ids, view)
        families = ([("cosine", 1), ("rbf", 2), ("rbf", 8)] if compact else
                    [("cosine", 1), ("rbf", .5), ("rbf", 2), ("rbf", 8), ("poly", 1)])
        for family, gamma in families:
            gram = kernel(x, train_ids, train_ids, family, gamma)
            values, vectors = eigh(gram, check_finite=False)
            cross = kernel(x, query_ids, train_ids, family, gamma) @ vectors
            for centered_target in (False, True):
                intercept = target.mean(0) if centered_target else np.zeros(target.shape[1])
                projected = vectors.T @ (target - intercept)
                for ridge in ((.1, 1, 10) if compact else (.01, .1, 1, 10)):
                    result = cross @ (projected / (np.maximum(values, 0)[:, None] + ridge)) + intercept
                    yield dict(view=view, family=family, gamma=gamma, ridge=ridge, intercept=centered_target), result
        cross = kernel(x, query_ids, train_ids, "cosine")
        for k in ((10,) if compact else (3, 10, 30)):
            order = np.argsort(-cross, axis=1, kind="stable")[:, :min(k, len(train_ids))]
            weight = np.exp((np.take_along_axis(cross, order, axis=1) - cross.max(1, keepdims=True)) / .1)
            weight /= np.maximum(weight.sum(1, keepdims=True), 1e-12)
            result = np.einsum("ij,ijk->ik", weight, target[order])
            yield dict(view=view, family="knn", k=k), result


def ease_coefficients(training_profiles, penalty):
    # Woodbury keeps the unseen-drug case from inverting an RNA-sized matrix.
    a = training_profiles
    if a.shape[0] < a.shape[1]:
        inverse = (np.eye(a.shape[1]) - a.T @ np.linalg.solve(a @ a.T + penalty * np.eye(a.shape[0]), a)) / penalty
    else:
        inverse = np.linalg.inv(a.T @ a + penalty * np.eye(a.shape[1]))
    coefficients = -inverse / np.diag(inverse)[None, :]
    np.fill_diagonal(coefficients, 0)
    return coefficients


def candidate_operators(graph, kind, association):
    node, relation = ("drug", "DrugDrug") if kind == "rna" else ("miRNA", "MiMi")
    count = association.shape[1]
    edge = graph[node, relation, node].edge_index.numpy()
    adjacency = np.zeros((count, count), dtype=np.float64)
    np.add.at(adjacency, (edge[0], edge[1]), 1)
    np.fill_diagonal(adjacency, 0)
    transition = adjacency / np.maximum(adjacency.sum(1, keepdims=True), 1)
    features = graph[node].x.numpy().astype(np.float64)
    seen = np.flatnonzero(association.sum(0))
    x = feature_view(features, seen, "centered")
    if x.shape[1] < x.shape[0]:
        smoothing = x @ np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T)
    else:
        values, vectors = eigh(x @ x.T, check_finite=False)
        values = np.maximum(values, 0)
        smoothing = (vectors * (values / (values + 1))[None, :]) @ vectors.T
    return dict(neighbor=transition.T, attributes=smoothing)


def transform_profile(scores, association, config, operators=None):
    value = scores.copy()
    smoothing = config.get("candidate_smoothing", "none")
    if smoothing != "none":
        weight = config["candidate_weight"]
        value = (1 - weight) * value + weight * value @ operators[smoothing]
    if config.get("ease_weight", 0):
        coefficients = ease_coefficients(association, config["ease_penalty"])
        value += config["ease_weight"] * value @ coefficients
    return value / np.power(association.sum(0) + 1, config.get("popularity_power", 0))[None, :]


def feature_sources(attributes, entity_features):
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return dict(attributes=attributes, entity_gnn=entity_features,
                combined=np.concatenate((unit(attributes), unit(entity_features)), axis=1))


def predict_selected(selected, baselines, feature_groups, train_ids, association, query_ids, operators):
    config = selected["config"]
    baseline = baselines[config["expert"]]
    if not config["beta"]:
        return baseline.copy()
    raw = fit_profile(feature_groups[config["source"]], train_ids, association, config, query_ids)
    profile = transform_profile(raw, association, config, operators)
    return ((1 - config["beta"]) * (baseline - selected["baseline_mean"]) / selected["baseline_scale"]
            + config["beta"] * (profile - selected["profile_mean"]) / selected["profile_scale"])


def select(kind, dataset, fold, device):
    started = time.monotonic()
    data, graph, groups, features, association, split = load_inputs(kind, dataset, fold)
    side = 0 if kind == "rna" else 1
    ids, train_ids = groups["val"], groups["train"]
    known = known_matrix(data, "val", ids, association.shape[1], side)
    experts = ("qemf", "coldmask") if kind == "drug" else ("qemf",)
    baselines = {expert: qemf_scores(kind, dataset, fold, "val", data, graph, ids, device, expert)
                 for expert in experts}
    baseline_stats = {expert: (float(value.mean()), max(float(value.std()), 1e-6))
                      for expert, value in baselines.items()}
    baseline_z = {expert: (value - baseline_stats[expert][0]) / baseline_stats[expert][1]
                  for expert, value in baselines.items()}
    base_metrics = {expert: validation_metrics(value, data, ids, known, side)
                    for expert, value in baselines.items()}
    from entity_masking import entity_masked_features
    entity_features, entity_audit = entity_masked_features(kind, dataset, fold, graph, train_ids, device)
    feature_groups = feature_sources(features, entity_features)
    entity_audits = dict(qemf=entity_audit)
    if kind == "drug":
        masked, audit = entity_masked_features(kind, dataset, fold, graph, train_ids, device, "coldmask")
        masked_groups = feature_sources(features, masked)
        feature_groups.update(coldmask_gnn=masked, combined_coldmask=masked_groups["combined"])
        entity_audits["coldmask"] = audit
    operators = candidate_operators(graph, kind, association)
    branches, records = [], []
    for source, input_features in feature_groups.items():
        for config, raw in profile_grid(input_features, train_ids, association, ids, compact=source != "attributes"):
            for power in (0, .5):
                cfg = dict(config, source=source, popularity_power=power, ease_weight=0)
                scores = transform_profile(raw, association, cfg)
                metrics = validation_metrics(scores, data, ids, known, side)
                branches.append((cfg, raw, metrics))
                records.append(dict(stage="profile", config=cfg, validation=metrics))
    for power in (0, .5):
        cfg = dict(family="prior", source="attributes", popularity_power=power, ease_weight=0)
        raw = np.broadcast_to(association[train_ids].mean(0), (len(ids), association.shape[1])).copy()
        metrics = validation_metrics(transform_profile(raw, association, cfg), data, ids, known, side)
        branches.append((cfg, raw, metrics))
        records.append(dict(stage="profile", config=cfg, validation=metrics))
    top_auc = sorted(range(len(branches)), key=lambda i: -branches[i][2]["auc"])[:4]
    top_ndcg = sorted(range(len(branches)), key=lambda i: -(branches[i][2]["ndcg10"] or -1))[:4]
    retained = set(top_auc + top_ndcg)
    for source in feature_groups:
        indices = [i for i, (config, _, _) in enumerate(branches) if config["source"] == source]
        retained.update(sorted(indices, key=lambda i: -branches[i][2]["auc"])[:2])
        retained.update(sorted(indices, key=lambda i: -(branches[i][2]["ndcg10"] or -1))[:2])
    retained = sorted(retained)
    best = {}
    for criterion in ("auc", "ndcg10"):
        expert = max(experts, key=lambda e: base_metrics[e][criterion] if base_metrics[e][criterion] is not None else -1)
        mean, scale = baseline_stats[expert]
        best[criterion] = dict(config={"beta": 0, "expert": expert}, validation=base_metrics[expert],
                               baseline_mean=mean, baseline_scale=scale)
    for i in retained:
        config, raw, _ = branches[i]
        for smoothing, candidate_weight in (("none", 0), ("neighbor", .5), ("neighbor", 1), ("attributes", .5), ("attributes", 1)):
            for penalty, weight in ((10, 0), (10, .5), (10, 1), (50, 1)):
                cfg = dict(config, ease_penalty=penalty, ease_weight=weight,
                           candidate_smoothing=smoothing, candidate_weight=candidate_weight)
                scores = transform_profile(raw, association, cfg, operators)
                mean, scale = float(scores.mean()), max(float(scores.std()), 1e-6)
                normalized = (scores - mean) / scale
                for expert in experts:
                    base_mean, base_scale = baseline_stats[expert]
                    for beta in (.1, .25, .5, .75, .9, 1):
                        fused = (1 - beta) * baseline_z[expert] + beta * normalized
                        metrics = validation_metrics(fused, data, ids, known, side)
                        full = dict(cfg, beta=beta, expert=expert)
                        records.append(dict(stage="fusion", config=full, validation=metrics))
                        for criterion in best:
                            value, previous = metrics[criterion], best[criterion]["validation"][criterion]
                            if value is not None and (previous is None or value > previous + 1e-12):
                                best[criterion] = dict(config=full, validation=metrics, baseline_mean=base_mean,
                                                       baseline_scale=base_scale, profile_mean=mean, profile_scale=scale)
    for criterion, selected in best.items():
        replay = predict_selected(selected, baselines, feature_groups, train_ids, association, ids, operators)
        metrics = validation_metrics(replay, data, ids, known, side)
        for name, value in metrics.items():
            expected = selected["validation"][name]
            assert (value is None and expected is None) or abs(value - expected) < 1e-10, (criterion, name, value, expected)
    chosen = dict(kind=kind, dataset=dataset, fold=fold, split_sha256=digest(split),
                  baseline_validation=base_metrics["qemf"], expert_validation=base_metrics,
                  selected=best, configurations_evaluated=len(records),
                  seconds=time.monotonic() - started, test_labels_read=False,
                  entity_masking_audit=entity_audits, source_sha256=digest(__file__),
                  implementation_sha256=implementation_hashes(), expert_checkpoint_sha256=checkpoint_hashes(kind, dataset, fold),
                  selected_validation_replay_verified=True)
    path = HERE / "validation" / f"{kind}_{dataset}_f{fold}_selection.json"
    write_json(path, chosen)
    write_json(path.with_name(path.stem + "_search.json"), records)
    print(json.dumps(chosen), flush=True)
    return chosen


def ranking_records(scores, known, entities, min_positive):
    records = []
    for entity, y, z in zip(entities, known, scores):
        positives = int(y.sum())
        if positives <= min_positive:
            continue
        order = np.argsort(-z, kind="stable")
        row = dict(entity=int(entity), positives=positives, ap=float(average_precision_score(y, z)))
        for k in (10, 30):
            hits = int(y[order[:k]].sum())
            discount = 1 / np.log2(np.arange(k) + 2)
            row.update({f"precision{k}": hits / k, f"recall{k}": hits / positives,
                        f"ndcg{k}": float(y[order[:k]] @ discount / discount[:min(k, positives)].sum())})
        records.append(row)
    return records


def evaluate(kind, dataset, fold, device):
    selection = HERE / "validation" / f"{kind}_{dataset}_f{fold}_selection.json"
    chosen = json.loads(selection.read_text())
    assert (chosen["kind"], chosen["dataset"], chosen["fold"]) == (kind, dataset, fold)
    assert chosen["implementation_sha256"] == implementation_hashes(), "Selection was produced by a different implementation; re-run validation first."
    assert chosen["expert_checkpoint_sha256"] == checkpoint_hashes(kind, dataset, fold)
    selection_hash = digest(selection)
    lock = json.loads((HERE / "selection_lock.json").read_text())
    assert lock["implementation_sha256"] == implementation_hashes()
    assert lock["protocol_sha256"] == digest(HERE / "protocol.json")
    assert lock["selections"][selection.name] == selection_hash
    data, graph, groups, features, association, split = load_inputs(kind, dataset, fold, include_test=True)
    assert digest(split) == chosen["split_sha256"]
    side = 0 if kind == "rna" else 1
    ids = groups["test"]
    known = known_matrix(data, "test", ids, association.shape[1], side)
    experts = ("qemf", "coldmask") if kind == "drug" else ("qemf",)
    baselines = {expert: qemf_scores(kind, dataset, fold, "test", data, graph, ids, device, expert)
                 for expert in experts}
    from entity_masking import entity_masked_features
    entity_features, entity_audit = entity_masked_features(kind, dataset, fold, graph, groups["train"], device)
    feature_groups = feature_sources(features, entity_features)
    if kind == "drug":
        masked, audit = entity_masked_features(kind, dataset, fold, graph, groups["train"], device, "coldmask")
        masked_groups = feature_sources(features, masked)
        feature_groups.update(coldmask_gnn=masked, combined_coldmask=masked_groups["combined"])
    operators = candidate_operators(graph, kind, association)
    values = {"baseline_auc": baselines["qemf"]}
    if kind == "drug":
        values["baseline_coldmask"] = baselines["coldmask"]
    for criterion in ("auc", "ndcg10"):
        selected = chosen["selected"][criterion]
        values["profile_" + criterion] = predict_selected(selected, baselines, feature_groups, groups["train"], association, ids, operators)
    output = dict(kind=kind, dataset=dataset, fold=fold, selection_sha256=selection_hash,
                  split_sha256=digest(split), implementation_sha256=implementation_hashes(), rows={}, ranking={})
    for name, scores in values.items():
        sample = sampled_scores(scores, data["test_pairs"], ids, side)
        output["rows"][name] = dict(auc=float(roc_auc_score(data["test_y"], sample)),
                                   ap=float(average_precision_score(data["test_y"], sample)))
        output["ranking"][name] = {"annotated": ranking_records(scores, known, ids, 0),
                                    "eligible": ranking_records(scores, known, ids, 10 if kind == "rna" else 30)}
    np.savez_compressed(HERE / "results" / f"{kind}_{dataset}_f{fold}_scores.npz",
                        entities=ids, known_positive=known, **values)
    write_json(HERE / "results" / f"{kind}_{dataset}_f{fold}.json", output)
    print(json.dumps(dict(kind=kind, dataset=dataset, fold=fold, rows=output["rows"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("rna", "drug"), required=True)
    parser.add_argument("--dataset", choices=("MiDrug", "MDR", "MDS"), required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(2)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    with threadpool_limits(limits=2):
        for fold in args.folds:
            if args.evaluate:
                evaluate(args.kind, args.dataset, fold, args.device)
            else:
                select(args.kind, args.dataset, fold, args.device)


if __name__ == "__main__":
    main()
