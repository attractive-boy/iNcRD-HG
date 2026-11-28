"""Audit neural-round scores, retain primary and ranking-focused recipes."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from neural_cold import HERE, code_hashes, digest, ranking_records, sampled_scores, write_json

# The frozen encoder loader prepends its historical archive to sys.path.
# Load this round's launcher explicitly to avoid importing the archived launch.py.
launcher_spec = importlib.util.spec_from_file_location("qemf_cold_neural_launcher", HERE / "launch.py")
launcher = importlib.util.module_from_spec(launcher_spec)
launcher_spec.loader.exec_module(launcher)
jobs, selected, verify_lock = launcher.jobs, launcher.selected, launcher.verify_lock

sys.path.insert(0, str(HERE.parent))
import aggregate as reference

LABELS = {"baseline_qemf": "QEMF-MDA original", "baseline_coldmask": "QEMF-MDA drug-coldmask",
          "neural_auc": "QEMF-MDA neural (validation AUC)",
          "neural_ndcg10": "QEMF-MDA neural (validation NDCG10)",
          "neural_ndcg30": "QEMF-MDA neural (validation NDCG30)"}


def results():
    classification, rankings, recipes, audits = [], [], [], []
    for job in jobs(range(5)):
        kind, dataset, fold = job
        path = HERE / "results" / f"{kind}_{dataset}_f{fold}.json"
        result = json.loads(path.read_text())
        selection = selected(job)
        chosen = json.loads(selection.read_text())
        assert result["selection_sha256"] == digest(selection)
        assert result["code_sha256"] == chosen["code_sha256"] == code_hashes()
        data = reference.input_split(kind, dataset, fold)
        side = 0 if kind == "rna" else 1
        score_path = HERE / "results" / f"{kind}_{dataset}_f{fold}_scores.npz"
        with np.load(score_path) as saved:
            entities, known = saved["entities"], saved["known_positive"]
            assert np.array_equal(entities, np.unique(data["test_pairs"][:, side]))
            assert np.array_equal(known, reference.known_matrix(data, "test", entities, known.shape[1], side))
            for name, row in result["rows"].items():
                matrix = saved[name]
                sample = sampled_scores(matrix, data["test_pairs"], entities, side)
                assert abs(roc_auc_score(data["test_y"], sample) - row["auc"]) < 1e-12
                assert abs(average_precision_score(data["test_y"], sample) - row["ap"]) < 1e-12
                criterion = name.split("_", 1)[1] if name.startswith("neural_") else "auc"
                origin = "neural_locked_round" if name.startswith("neural_") else "frozen_reference"
                classification.append(dict(kind=kind, dataset=dataset, fold=fold, model=LABELS[name],
                                           selection=criterion, origin=origin, scoring="raw_logit", **row))
                for cohort, threshold in (("annotated", 0), ("eligible", 10 if kind == "rna" else 30)):
                    checked = ranking_records(matrix, known, entities, threshold)
                    assert checked == result["ranking"][name][cohort]
                    for row in checked:
                        rankings.append(dict(kind=kind, dataset=dataset, fold=fold, model=LABELS[name],
                                             selection=criterion, cohort=cohort, origin=origin, **row))
        for criterion, value in chosen["selected"].items():
            recipes.append(dict(kind=kind, dataset=dataset, fold=fold, criterion=criterion,
                                recipe=json.dumps(value["recipe"], sort_keys=True),
                                validation_auc=value["validation"]["auc"],
                                validation_ap=value["validation"]["ap"],
                                validation_ndcg10=value["validation"]["ndcg10"],
                                validation_ndcg30=value["validation"]["ndcg30"]))
        audits.append(dict(kind=kind, dataset=dataset, fold=fold,
                           selection_sha256=digest(selection), result_sha256=digest(path),
                           score_sha256=digest(score_path), masked_contexts=chosen["masked_context_audit"]))
    return classification, rankings, recipes, audits


def compare(c_summary, r_summary):
    output = []
    for kind in ("rna", "drug"):
        for dataset in ("MiDrug", "MDR", "MDS"):
            c = c_summary[(c_summary.kind == kind) & (c_summary.dataset == dataset) &
                          (c_summary.selection == "auc") & (c_summary.scoring == "raw_logit")]
            target = c[c.model == LABELS["neural_auc"]].iloc[0]
            others = c[c.origin != "neural_locked_round"]
            for metric in ("auc", "ap"):
                best = others.sort_values(metric, ascending=False).iloc[0]
                output.append(dict(kind=kind, dataset=dataset, task="classification", metric=metric,
                                   recipe="validation AUC", value=target[metric],
                                   best_comparator=best.model, comparator_value=best[metric],
                                   delta=target[metric] - best[metric], comparator_models=len(others),
                                   coverage="raw-score AUC-selected comparators"))
            criteria = ("ndcg10",) if kind == "rna" else ("auc", "ndcg30")
            for criterion in criteria:
                r = r_summary[(r_summary.kind == kind) & (r_summary.dataset == dataset) &
                              (r_summary.cohort == "eligible")]
                target = r[r.model == LABELS["neural_" + criterion]].iloc[0]
                others = r[r.origin != "neural_locked_round"]
                matched = (others.selection == ("ndcg10" if kind == "rna" else "auc"))
                matched |= others.origin == "frozen_reference"
                if kind == "rna" and dataset == "MiDrug":
                    matched |= others.origin == "published_control_pool"
                others = others[matched]
                metrics = (("precision10", "ndcg10", "recall10", "ap") if kind == "rna" else
                           ("precision30", "ndcg30", "recall30", "ap"))
                for metric in metrics:
                    valid = others[others[metric].notna()]
                    best = valid.sort_values(metric, ascending=False).iloc[0]
                    native_count = len(valid[valid.model.isin(reference.DISPLAY)])
                    coverage = "ten native methods" if native_count == 10 else "four available reference methods"
                    if criterion == "ndcg30":
                        coverage += "; proposed ranking selection differs from the AUC-selected native comparators"
                    output.append(dict(kind=kind, dataset=dataset, task="eligible_full_ranking", metric=metric,
                                       recipe="validation " + criterion, value=target[metric],
                                       best_comparator=best.model, comparator_value=best[metric],
                                       delta=target[metric] - best[metric], comparator_models=len(valid),
                                       entities=int(target.entities), coverage=coverage))
    return pd.DataFrame(output)


def main():
    verify_lock()
    classification, rankings, recipes, audits = results()
    native_c, native_r, native_audits = reference.native_archives()
    control_c, control_r = reference.historical_controls()
    midrug_r, midrug_audit = reference.midrug_native_ranking(rankings)
    c, cs, r, rs = reference.mean_tables(classification + native_c + control_c,
                                        rankings + native_r + control_r + midrug_r)
    comparison = compare(cs, rs)
    destination = HERE / "reports"
    destination.mkdir(exist_ok=True)
    for name, table in (("classification_per_fold", c), ("classification_summary", cs),
                        ("ranking_per_entity", r), ("ranking_summary", rs),
                        ("comparison_with_best_available", comparison), ("selected_recipes", pd.DataFrame(recipes))):
        table.to_csv(destination / (name + ".csv"), index=False, float_format="%.15g")
    write_json(destination / "audit.json", dict(tested_folds=30, sources_and_selections_locked=True,
                                                saved_scores_and_annotations_recomputed=True,
                                                training_masked_contexts=150, native_pools=len(native_audits),
                                                test_results=audits, native_pool_audits=native_audits,
                                                midrug_native_ranking=midrug_audit,
                                                aggregator_sha256=digest(__file__)))
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
