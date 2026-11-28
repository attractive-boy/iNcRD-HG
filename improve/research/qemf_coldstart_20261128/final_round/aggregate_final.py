"""Recompute final results and compare with matched frozen benchmark sources."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from final_fusion import HERE, all_jobs, hashes, profile
from run_final import verified, verify_lock

sys.path.insert(0, str(HERE.parent))
import aggregate as reference

LABELS = {"baseline_qemf": "QEMF-MDA original", "baseline_coldmask": "QEMF-MDA drug-coldmask",
          "fusion_auc": "QEMF-MDA-CS (validation AUC)", "fusion_ranking": "QEMF-MDA-CS (ranking selection)"}


def results():
    classification, ranking, recipes, audits = [], [], [], []
    for job in all_jobs():
        kind, dataset, fold = job
        path = HERE / "results" / f"{kind}_{dataset}_f{fold}.json"
        result = json.loads(path.read_text())
        selection = verified(job)
        chosen = json.loads(selection.read_text())
        assert result["selection_sha256"] == profile.digest(selection)
        assert result["code_sha256"] == hashes()
        data = reference.input_split(kind, dataset, fold)
        side = 0 if kind == "rna" else 1
        score_path = HERE / "results" / f"{kind}_{dataset}_f{fold}_scores.npz"
        with np.load(score_path) as saved:
            entities, known = saved["entities"], saved["known_positive"]
            assert np.array_equal(entities, np.unique(data["test_pairs"][:, side]))
            assert np.array_equal(known, profile.known_matrix(data, "test", entities, known.shape[1], side))
            for name, row in result["rows"].items():
                matrix = saved[name]
                sampled = profile.sampled_scores(matrix, data["test_pairs"], entities, side)
                assert abs(roc_auc_score(data["test_y"], sampled) - row["auc"]) < 1e-12
                assert abs(average_precision_score(data["test_y"], sampled) - row["ap"]) < 1e-12
                criterion = "ranking" if name == "fusion_ranking" else "auc"
                origin = "final_locked_fusion" if name.startswith("fusion_") else "frozen_reference"
                classification.append(dict(kind=kind, dataset=dataset, fold=fold, model=LABELS[name],
                                           selection=criterion, origin=origin, scoring="raw_logit", **row))
                for cohort, threshold in (("annotated", 0), ("eligible", 10 if kind == "rna" else 30)):
                    checked = profile.ranking_records(matrix, known, entities, threshold)
                    assert checked == result["ranking"][name][cohort]
                    ranking += [dict(kind=kind, dataset=dataset, fold=fold, model=LABELS[name], selection=criterion,
                                     origin=origin, cohort=cohort, **entity) for entity in checked]
        for task, value in chosen["selected"].items():
            recipes.append(dict(kind=kind, dataset=dataset, fold=fold, task=task,
                                criterion=value["recipe"]["criterion"],
                                weights=json.dumps(value["recipe"]["weights"], sort_keys=True),
                                normalization=value["recipe"]["normalization"],
                                validation_auc=value["validation"]["auc"], validation_ap=value["validation"]["ap"],
                                validation_ndcg10=value["validation"]["ndcg10"], validation_ndcg30=value["validation"]["ndcg30"]))
        audits.append(dict(kind=kind, dataset=dataset, fold=fold, selection_sha256=profile.digest(selection),
                           result_sha256=profile.digest(path), score_sha256=profile.digest(score_path)))
    return classification, ranking, recipes, audits


def compare(c_summary, r_summary):
    output = []
    for kind in ("rna", "drug"):
        for dataset in ("MiDrug", "MDR", "MDS"):
            c = c_summary[(c_summary.kind == kind) & (c_summary.dataset == dataset) &
                          (c_summary.selection == "auc") & (c_summary.scoring == "raw_logit")]
            target = c[c.model == LABELS["fusion_auc"]].iloc[0]
            others = c[c.origin != "final_locked_fusion"]
            for metric in ("auc", "ap"):
                winner = others.sort_values(metric, ascending=False).iloc[0]
                output.append(dict(kind=kind, dataset=dataset, task="classification", metric=metric,
                                   recipe="validation AUC", value=target[metric], best_comparator=winner.model,
                                   comparator_value=winner[metric], delta=target[metric] - winner[metric],
                                   comparators=len(others), coverage="available AUC-selected raw-score sources"))
            tasks = ("fusion_ranking",) if kind == "rna" else ("fusion_auc", "fusion_ranking")
            for task in tasks:
                r = r_summary[(r_summary.kind == kind) & (r_summary.dataset == dataset) & (r_summary.cohort == "eligible")]
                target = r[r.model == LABELS[task]].iloc[0]
                others = r[r.origin != "final_locked_fusion"]
                matched = others.selection == ("ndcg10" if kind == "rna" else "auc")
                matched |= others.origin == "frozen_reference"
                if kind == "rna" and dataset == "MiDrug":
                    matched |= others.origin == "published_control_pool"
                others = others[matched]
                metrics = (("precision10", "ndcg10", "recall10", "ap") if kind == "rna" else
                           ("precision30", "ndcg30", "recall30", "ap"))
                for metric in metrics:
                    winner = others.sort_values(metric, ascending=False).iloc[0]
                    native = len(others[others.model.isin(reference.DISPLAY)])
                    coverage = "ten native methods" if native == 10 else "four available reference methods"
                    if kind == "drug" and task == "fusion_ranking":
                        coverage += "; proposed ranking-selected recipe versus AUC-selected native comparators"
                    output.append(dict(kind=kind, dataset=dataset, task="eligible_full_ranking", metric=metric,
                                       recipe="ranking selection" if task == "fusion_ranking" else "validation AUC",
                                       value=target[metric], best_comparator=winner.model, comparator_value=winner[metric],
                                       delta=target[metric] - winner[metric], comparators=len(others),
                                       entities=int(target.entities), coverage=coverage))
    return pd.DataFrame(output)


def main():
    verify_lock()
    c, r, recipes, audits = results()
    native_c, native_r, native_audits = reference.native_archives()
    controls_c, controls_r = reference.historical_controls()
    midrug_r, midrug_audit = reference.midrug_native_ranking(r)
    c, cs, r, rs = reference.mean_tables(c + native_c + controls_c, r + native_r + controls_r + midrug_r)
    comparison = compare(cs, rs)
    out = HERE / "reports"
    out.mkdir(exist_ok=True)
    for name, table in (("classification_per_fold", c), ("classification_summary", cs),
                        ("ranking_per_entity", r), ("ranking_summary", rs),
                        ("comparison_with_best_available", comparison), ("selected_recipes", pd.DataFrame(recipes))):
        table.to_csv(out / (name + ".csv"), index=False, float_format="%.15g")
    profile.write_json(out / "audit.json", dict(tested_folds=30, frozen_source_selections_verified=True,
                                                saved_scores_and_original_labels_recomputed=True,
                                                native_pools=len(native_audits), native_audits=native_audits,
                                                midrug_ranking=midrug_audit, results=audits,
                                                aggregator_sha256=profile.digest(__file__)))
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
