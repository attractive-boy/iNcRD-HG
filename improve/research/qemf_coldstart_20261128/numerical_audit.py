"""Quantify loss of ranking precision in archived float32 probabilities."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from profile_transfer import HERE, REFERENCE, digest, expert_stem, sampled_scores


def main():
    rows = []
    for kind in ("rna", "drug"):
        for dataset in ("MiDrug", "MDR", "MDS"):
            for fold in range(5):
                split = REFERENCE / "splits" / f"cold_{kind}_{dataset}_f{fold}.npz"
                with np.load(split) as saved:
                    pairs, y = saved["test_pairs"], saved["test_y"]
                for expert in (("qemf", "coldmask") if kind == "drug" else ("qemf",)):
                    stem = expert_stem(kind, dataset, fold, expert)
                    checkpoint = stem.with_suffix(".pt")
                    cache = HERE / "cache" / f"{expert}_{kind}_{dataset}_f{fold}_test.npz"
                    with np.load(cache) as saved:
                        assert str(saved["checkpoint_sha256"]) == digest(checkpoint)
                        assert str(saved["split_sha256"]) == digest(split)
                        score = sampled_scores(saved["scores"], pairs, saved["entities"], 0 if kind == "rna" else 1)
                    archive = stem.with_name(stem.name + "_predictions.npz")
                    with np.load(archive) as saved:
                        assert np.array_equal(saved["test_pairs"], pairs) and np.array_equal(saved["test_y"], y)
                        probability = saved["test_probability"]
                    reconstructed = 1 / (1 + np.exp(-np.clip(score, -700, 700)))
                    error = float(np.max(np.abs(reconstructed - probability)))
                    assert error < 2e-5
                    rows.append(dict(kind=kind, dataset=dataset, fold=fold, expert=expert,
                                     raw_auc=roc_auc_score(y, score), raw_ap=average_precision_score(y, score),
                                     published_probability_auc=roc_auc_score(y, probability),
                                     published_probability_ap=average_precision_score(y, probability),
                                     probability_zero=int((probability == 0).sum()),
                                     probability_one=int((probability == 1).sum()),
                                     unique_raw_scores=len(np.unique(score)), unique_probabilities=len(np.unique(probability)),
                                     maximum_probability_replay_error=error,
                                     minimum_logit=float(score.min()), maximum_logit=float(score.max()),
                                     checkpoint_sha256=digest(checkpoint), archived_predictions_sha256=digest(archive)))
    table = pd.DataFrame(rows)
    output = HERE / "reports"
    output.mkdir(exist_ok=True)
    table.to_csv(output / "probability_saturation_per_fold.csv", index=False, float_format="%.15g")
    mean = table.groupby(["kind", "dataset", "expert"])[
        ["raw_auc", "raw_ap", "published_probability_auc", "published_probability_ap"]].mean().reset_index()
    mean.to_csv(output / "probability_saturation_summary.csv", index=False, float_format="%.15g")
    print(mean.to_string(index=False))


if __name__ == "__main__":
    main()
