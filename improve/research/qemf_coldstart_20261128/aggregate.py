"""Audit locked test outputs and compare with the frozen benchmark archives."""
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from profile_transfer import HERE, PROJECT, REFERENCE, digest, known_matrix, ranking_records, sampled_scores, write_json
from run_experiments import all_jobs, selection_path, verify_lock

ARCHIVES = PROJECT / "overleaf/MIRVET-latex/source_data"
DISPLAY = ["MIRVET", "PLMF-MDA", "DLMVF", "iNcRD-HG", "DLST-MDA", "SubKNet", "JMSSMMA",
           "SubMDTA", "GCNNMMA", "AMMGC"]
LABELS = {"baseline_auc": "QEMF-MDA original", "baseline_coldmask": "QEMF-MDA drug-coldmask",
          "profile_auc": "QEMF-MDA profile (validation AUC)",
          "profile_ndcg10": "QEMF-MDA profile (validation NDCG10)"}


def read_csv_member(archive, suffix):
    name = next(n for n in archive.namelist() if n.endswith("/" + suffix) or n == suffix)
    return pd.read_csv(io.BytesIO(archive.read(name)))


def input_split(kind, dataset, fold):
    with np.load(REFERENCE / "splits" / f"cold_{kind}_{dataset}_f{fold}.npz") as saved:
        return {name: saved[name] for name in ("test_pairs", "test_y")}


def audit_pool(saved, data, kind):
    side = 0 if kind == "rna" else 1
    entities = saved["rnas" if kind == "rna" else "drugs"]
    candidates = saved["drug_ids" if kind == "rna" else "mirna_indices"]
    scores = saved["ranking_logit"]
    known = saved["known_positive"]
    assert np.array_equal(candidates, np.arange(scores.shape[1]))
    assert np.array_equal(entities, np.sort(entities))
    assert scores.shape == known.shape == (len(entities), len(candidates))
    positive = data["test_pairs"][data["test_y"] == 1]
    # Ranking-specific QEMF archives contain only eligible miRNAs; native
    # comparator archives contain every test entity. Verify both conventions.
    retained = positive[np.isin(positive[:, side], entities)]
    expected = np.zeros_like(known)
    expected[np.searchsorted(entities, retained[:, side]), retained[:, 1 - side]] = True
    assert np.array_equal(expected, known)
    threshold = 10 if kind == "rna" else 30
    unique, counts = np.unique(positive[:, side], return_counts=True)
    assert np.array_equal(entities[known.sum(1) > threshold], unique[counts > threshold])
    return entities, scores, known


def new_results():
    classification, rankings, selection_rows, audits = [], [], [], []
    for kind, dataset, fold in all_jobs():
        path = HERE / "results" / f"{kind}_{dataset}_f{fold}.json"
        result = json.loads(path.read_text())
        selection = selection_path((kind, dataset, fold))
        chosen = json.loads(selection.read_text())
        assert result["selection_sha256"] == digest(selection)
        assert result["implementation_sha256"] == chosen["implementation_sha256"]
        data = input_split(kind, dataset, fold)
        side = 0 if kind == "rna" else 1
        score_path = HERE / "results" / f"{kind}_{dataset}_f{fold}_scores.npz"
        with np.load(score_path) as saved:
            entities, known = saved["entities"], saved["known_positive"]
            assert np.array_equal(entities, np.unique(data["test_pairs"][:, side]))
            assert np.array_equal(known, known_matrix(data, "test", entities, known.shape[1], side))
            for name, row in result["rows"].items():
                score = saved[name]
                sample = sampled_scores(score, data["test_pairs"], entities, side)
                independent = dict(auc=float(roc_auc_score(data["test_y"], sample)),
                                   ap=float(average_precision_score(data["test_y"], sample)))
                for metric in independent:
                    assert abs(independent[metric] - row[metric]) < 1e-12
                criterion = "ndcg10" if name == "profile_ndcg10" else "auc"
                classification.append(dict(kind=kind, dataset=dataset, fold=fold, model=LABELS[name],
                                           selection=criterion, origin="new_locked_round", scoring="raw_logit", **row))
                for cohort, threshold in (("annotated", 0), ("eligible", 10 if kind == "rna" else 30)):
                    checked = ranking_records(score, known, entities, threshold)
                    original = result["ranking"][name][cohort]
                    assert len(original) == len(checked)
                    for left, right in zip(original, checked):
                        assert left == right
                        rankings.append(dict(kind=kind, dataset=dataset, fold=fold, model=LABELS[name],
                                             selection=criterion, cohort=cohort, origin="new_locked_round", **right))
        for criterion, selected in chosen["selected"].items():
            selection_rows.append(dict(kind=kind, dataset=dataset, fold=fold, criterion=criterion,
                                       config=json.dumps(selected["config"], sort_keys=True),
                                       validation_auc=selected["validation"]["auc"],
                                       validation_ap=selected["validation"]["ap"],
                                       validation_ndcg10=selected["validation"]["ndcg10"]))
        audits.append(dict(kind=kind, dataset=dataset, fold=fold, result_sha256=digest(path),
                           score_sha256=digest(score_path), selection_sha256=digest(selection),
                           entity_masking=chosen["entity_masking_audit"]))
    return classification, rankings, selection_rows, audits


def native_archives():
    classification, rankings, audits = [], [], []
    manifest = json.loads((ARCHIVES / "ranking_score_manifest.json").read_text())
    for record in manifest["archives"]:
        assert digest(ARCHIVES / record["file"]) == record["sha256"]
        membership = {entry["member"]: entry for entry in record["files"]}
        kind = "drug" if record["file"] == "DrugRankingScores.zip" else "rna"
        with zipfile.ZipFile(ARCHIVES / record["file"]) as archive:
            for name, entry in membership.items():
                if not name.endswith(".npz"):
                    continue
                raw = archive.read(name)
                assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
                dataset, fold, model = entry["dataset"], entry["fold"], entry["model"]
                criterion = "ndcg10" if kind == "rna" and "ndcg10" in name else "auc"
                data = input_split(kind, dataset, fold)
                with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
                    assert str(saved["split_sha256"]) == digest(REFERENCE / "splits" / f"cold_{kind}_{dataset}_f{fold}.npz")
                    entities, scores, known = audit_pool(saved, data, kind)
                    complete = np.array_equal(entities, np.unique(data["test_pairs"][:, 0 if kind == "rna" else 1]))
                    if "test_probability" in saved:
                        assert np.array_equal(saved["test_pairs"], data["test_pairs"])
                        assert np.array_equal(saved["test_y"], data["test_y"])
                    if complete:
                        sample = sampled_scores(scores, data["test_pairs"], entities, 0 if kind == "rna" else 1)
                        scoring = "raw_logit"
                    elif "test_probability" in saved:
                        sample = saved["test_probability"]
                        scoring = "archived_probability"
                    else:
                        sample = None
                    if sample is not None:
                        classification.append(dict(kind=kind, dataset=dataset, fold=fold, model=model,
                                                   selection=criterion, origin="native_benchmark_archive",
                                                   scoring=scoring,
                                                   auc=float(roc_auc_score(data["test_y"], sample)),
                                                   ap=float(average_precision_score(data["test_y"], sample))))
                    for row in ranking_records(scores, known, entities, 10 if kind == "rna" else 30):
                        rankings.append(dict(kind=kind, dataset=dataset, fold=fold, model=model,
                                             selection=criterion, cohort="eligible", origin="native_benchmark_archive", **row))
                audits.append(dict(archive=record["file"], member=name, sha256=entry["sha256"],
                                   complete_candidate_ids_verified=True, eligible_entities_verified=True))
    return classification, rankings, audits


def historical_controls():
    classification, rankings = [], []
    mappings = {"rna": {"cold_rna_000": "Legacy iNcRD-HG", "cold_rna_sage": "GraphSAGE",
                         "cold_rna_feature": "FeatureMLP"},
                "drug": {"base": "Legacy iNcRD-HG", "GraphSAGE": "GraphSAGE", "FeatureMLP": "FeatureMLP",
                          "coldmask_feature": "QEMF-MDA coldmask + attributes", "val_selected": "Legacy QEMF validation fusion"}}
    with zipfile.ZipFile(ARCHIVES / "SourceData.zip") as archive:
        for kind in ("rna", "drug"):
            table = read_csv_member(archive, f"cold_{kind}_per_fold.csv")
            for row in table.to_dict("records"):
                if row["model"] not in mappings[kind]:
                    continue
                if kind == "rna" and row["dataset"] == "MiDrug":
                    continue
                classification.append(dict(kind=kind, dataset=row["dataset"], fold=int(row["fold"]),
                                           model=mappings[kind][row["model"]], selection="auc",
                                           origin="published_control_table", scoring="archived_probability", auc=row["auc"], ap=row["ap"]))
        for model in ("base", "GraphSAGE", "FeatureMLP"):
            for fold in range(5):
                name = f"source_data/cold_rna_full_pool_predictions/{model}_MiDrug_f{fold}.npz"
                data = input_split("rna", "MiDrug", fold)
                with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as saved:
                    assert str(saved["split_sha256"]) == digest(REFERENCE / "splits" / f"cold_rna_MiDrug_f{fold}.npz")
                    entities, scores, known = audit_pool(saved, data, "rna")
                    sample = sampled_scores(scores, data["test_pairs"], entities, 0)
                    classification.append(dict(kind="rna", dataset="MiDrug", fold=fold,
                                               model="Legacy iNcRD-HG" if model == "base" else model,
                                               selection="auc", origin="published_control_pool", scoring="raw_logit",
                                               auc=float(roc_auc_score(data["test_y"], sample)),
                                               ap=float(average_precision_score(data["test_y"], sample))))
                    for row in ranking_records(scores, known, entities, 10):
                        rankings.append(dict(kind="rna", dataset="MiDrug", fold=fold,
                                             model="Legacy iNcRD-HG" if model == "base" else model,
                                             selection="auc", cohort="eligible", origin="published_control_pool", **row))
    return classification, rankings


def midrug_native_ranking(new_rankings):
    path = PROJECT / "outputs/MIRVET_fig7_table3_20261013/source_data/figure6_all_datasets_all_eligible.csv"
    original = pd.read_csv(path)
    source = original[original.dataset == "MiDrug"].copy()
    expected = {row["entity"]: (row["positives"], row["fold"]) for row in new_rankings
                if row["kind"] == "drug" and row["dataset"] == "MiDrug" and row["cohort"] == "eligible"}
    assert len(expected) == 33
    assert set(source.model) == set(DISPLAY)
    with zipfile.ZipFile(ARCHIVES / "SourceData.zip") as archive:
        canonical = read_csv_member(archive, "figure6_all_datasets_summary.csv")
    metrics = ["precision_at_30", "ndcg_at_30", "recall_at_30", "ap"]
    summary = source.groupby("model")[metrics].mean()
    canonical = canonical[canonical.dataset == "MiDrug"].set_index("model")[metrics]
    np.testing.assert_allclose(summary.sort_index(), canonical.sort_index(), atol=2e-14, rtol=0)
    rows = []
    for model, group in source.groupby("model"):
        assert set(group.drug) == set(expected)
        for record in group.to_dict("records"):
            entity = int(record["drug"])
            count, fold = expected[entity]
            assert count == int(record["n_known_positive"])
            assert int(record["n_candidates"]) == 605
            rows.append(dict(kind="drug", dataset="MiDrug", fold=fold, model=model, selection="auc",
                             cohort="eligible", origin="native_benchmark_per_entity_source", entity=entity,
                             positives=count, precision30=record["precision_at_30"],
                             ndcg30=record["ndcg_at_30"], recall30=record["recall_at_30"], ap=record["ap"]))
    return rows, dict(path=str(path), sha256=digest(path), canonical_summary_verified=True,
                      identical_candidate_count_and_all_33_entities_verified=True,
                      limitation="MiDrug native ranking metrics are audited per-entity source records; candidate score matrices are not bundled in the canonical archive.")


def mean_tables(classification, rankings):
    c = pd.DataFrame(classification)
    c_summary = c.groupby(["kind", "dataset", "model", "selection", "origin", "scoring"]).agg(
        folds=("fold", "nunique"), auc=("auc", "mean"), auc_sd=("auc", "std"),
        ap=("ap", "mean"), ap_sd=("ap", "std")).reset_index()
    assert c_summary.folds.eq(5).all()
    r = pd.DataFrame(rankings)
    fields = ["ap", "precision10", "ndcg10", "recall10", "precision30", "ndcg30", "recall30"]
    r_summary = r.groupby(["kind", "dataset", "model", "selection", "cohort", "origin"]).agg(
        entities=("entity", "size"), folds=("fold", "nunique"),
        **{name: (name, "mean") for name in fields},
        **{name + "_sd": (name, "std") for name in fields}).reset_index()
    return c, c_summary, r, r_summary


def comparisons(c_summary, r_summary):
    rows = []
    for kind in ("rna", "drug"):
        for dataset in ("MiDrug", "MDR", "MDS"):
            pool = c_summary[(c_summary.kind == kind) & (c_summary.dataset == dataset) &
                             (c_summary.selection == "auc") & (c_summary.scoring == "raw_logit")]
            target = pool[pool.model == LABELS["profile_auc"]].iloc[0]
            others = pool[pool.model != LABELS["profile_auc"]]
            for metric in ("auc", "ap"):
                winner = others.sort_values(metric, ascending=False).iloc[0]
                rows.append(dict(kind=kind, dataset=dataset, task="sampled_classification", metric=metric,
                                 improved_model=target.model, value=target[metric], best_comparator=winner.model,
                                 comparator_value=winner[metric], delta=target[metric] - winner[metric],
                                 comparator_models=len(others), coverage="available AUC-selected comparators with raw scores"))
            criterion = "ndcg10" if kind == "rna" else "auc"
            model = LABELS["profile_ndcg10"] if kind == "rna" else LABELS["profile_auc"]
            matched = (r_summary.selection == criterion)
            matched |= r_summary.model.isin([LABELS["baseline_auc"], LABELS["baseline_coldmask"]])
            if kind == "rna" and dataset == "MiDrug":
                matched |= r_summary.origin == "published_control_pool"
            pool = r_summary[(r_summary.kind == kind) & (r_summary.dataset == dataset) &
                             matched & (r_summary.cohort == "eligible")]
            target = pool[pool.model == model].iloc[0]
            others = pool[pool.model != model]
            for metric in (("precision10", "ndcg10", "recall10", "ap") if kind == "rna" else
                           ("precision30", "ndcg30", "recall30", "ap")):
                valid = others[others[metric].notna()]
                winner = valid.sort_values(metric, ascending=False).iloc[0] if len(valid) else None
                rows.append(dict(kind=kind, dataset=dataset, task="eligible_full_candidate_ranking", metric=metric,
                                 improved_model=model, value=target[metric],
                                 best_comparator=winner.model if winner is not None else None,
                                 comparator_value=winner[metric] if winner is not None else None,
                                 delta=target[metric] - winner[metric] if winner is not None else None,
                                 comparator_models=len(valid), entities=int(target.entities),
                                 coverage="ten native methods" if len(valid[valid.model.isin(DISPLAY)]) == 10 else "available matched comparators"))
    return pd.DataFrame(rows)


def main():
    verify_lock()
    archive_record = json.loads((ARCHIVES / "archive_manifest.json").read_text())["archive"]
    assert digest(ARCHIVES / archive_record["file"]) == archive_record["sha256"]
    classification, rankings, selections, audits = new_results()
    native_c, native_r, native_audit = native_archives()
    controls_c, controls_r = historical_controls()
    midrug_r, midrug_audit = midrug_native_ranking(rankings)
    c, cs, r, rs = mean_tables(classification + native_c + controls_c, rankings + native_r + controls_r + midrug_r)
    comparison = comparisons(cs, rs)
    output = HERE / "reports"
    output.mkdir(exist_ok=True)
    for name, table in (("classification_per_fold", c), ("classification_summary", cs),
                        ("ranking_per_entity", r), ("ranking_summary", rs),
                        ("comparison_with_best_available", comparison), ("selected_recipes", pd.DataFrame(selections))):
        table.to_csv(output / (name + ".csv"), index=False, float_format="%.15g")
    mask_errors = [row["absolute_error"] for audit in audits for expert in audit["entity_masking"].values()
                   for row in expert["physical_deletion_comparisons"]]
    write_json(output / "audit.json", dict(locked_tests=30, all_selected_sources_unchanged=True,
                                            independent_metric_recomputation=True,
                                            classification_scoring="Raw scores/logits for complete archived pools; probability-only controls excluded from primary best-comparator comparisons.",
                                            aggregator_sha256=digest(__file__),
                                            entity_deletion_comparisons=len(mask_errors),
                                            maximum_physical_deletion_error=max(mask_errors),
                                            native_archived_pools=len(native_audit),
                                            archive_sha256={name: digest(ARCHIVES / name) for name in
                                                           ("SourceData.zip", "DrugRankingScores.zip", "MiRNARankingScores.zip")},
                                            tests=audits, native_pools=native_audit, midrug_native=midrug_audit))
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
