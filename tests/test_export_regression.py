from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

from src.feature_ablation import paired_deltas
from src.model_evaluation import METRICS
from src.ranking_comparison import load_importance


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "result/tables"


def table(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def verify_metrics(predictions, exported, keys):
    observed = []
    for indexed, block in predictions.groupby(keys):
        y, p = block.y_true.astype(bool), block.y_pred.astype(bool)
        tn, fp, fn, tp = ((~y & ~p).sum(), (~y & p).sum(), (y & ~p).sum(), (y & p).sum())
        observed.append({
            **dict(zip(keys, indexed, strict=True)), "n": len(block),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp, "accuracy": (tn + tp) / len(block),
            "precision": tp / (tp + fp), "recall": tp / (tp + fn),
            "specificity": tn / (tn + fp), "f1": 2 * tp / (2 * tp + fp + fn),
            "roc_auc": roc_auc_score(y, block.score),
        })
    columns = [*keys, "n", "tn", "fp", "fn", "tp", *METRICS]
    pd.testing.assert_frame_equal(
        pd.DataFrame(observed)[columns].sort_values(keys, ignore_index=True),
        exported[columns].sort_values(keys, ignore_index=True),
        check_dtype=False, rtol=1e-12, atol=1e-14,
    )


class ExportRegressionTests(unittest.TestCase):
    def test_training_oof_metrics_and_fold_means(self):
        p = table("training_oof_predictions")
        self.assertFalse(p.duplicated(["approach", "record_id"]).any())
        for suffix, fields in (("metrics_pooled", []), ("metrics_by_fold", ["fold"]),
                               ("age_metrics_pooled", ["age_group"]),
                               ("age_metrics_by_fold", ["age_group", "fold"])):
            verify_metrics(p, table(f"training_{suffix}"), ["approach", *fields])
        by_fold = table("training_metrics_by_fold")
        audit = table("audit_age_baseline_by_fold").assign(approach="age_threshold")
        cv = table("final_cv_vs_test").set_index("approach").sort_index()
        reference = pd.concat([by_fold, audit]).groupby("approach")
        for metric in METRICS:
            np.testing.assert_allclose(reference[metric].mean().loc[cv.index], cv[f"{metric}_cv_mean"])
            np.testing.assert_allclose(reference[metric].std(ddof=1).loc[cv.index], cv[f"{metric}_cv_std"])

    def test_final_metrics_and_confusion_matrices_from_existing_predictions(self):
        p = table("final_test_predictions")
        self.assertEqual(len(p), 6 * 814)
        self.assertFalse(p.duplicated(["approach", "record_id"]).any())
        global_metrics, age_metrics = table("final_test_metrics"), table("final_test_metrics_by_age")
        verify_metrics(p, global_metrics, ["approach"])
        verify_metrics(p, age_metrics, ["approach", "age_group"])
        counts = ["approach", "age_group", "n", "tn", "fp", "fn", "tp"]
        expected = pd.concat([global_metrics.assign(age_group="all"), age_metrics])[counts]
        keys = ["approach", "age_group"]
        pd.testing.assert_frame_equal(expected.sort_values(keys, ignore_index=True),
                                      table("final_confusion_matrices")[counts].sort_values(keys, ignore_index=True))

    def test_final_roc_and_overlap(self):
        p = table("final_test_predictions")
        roc = table("final_roc_points")
        for key, block in p.groupby("approach"):
            actual = roc.loc[roc.approach.eq(key), ["fpr", "tpr", "score_cutoff"]]
            np.testing.assert_allclose(np.column_stack(roc_curve(block.y_true, block.score)),
                                       actual, rtol=0, atol=1e-14)
        columns = ["fpr", "tpr", "score_cutoff"]
        pd.testing.assert_frame_equal(roc.loc[roc.approach.eq("score_fixed"), columns].reset_index(drop=True),
                                      roc.loc[roc.approach.eq("score_tuned"), columns].reset_index(drop=True))

    def test_final_error_counts_by_age_and_sum(self):
        p = table("final_test_predictions")
        p = p.loc[p.approach.eq("forest_optimized")].copy()
        p["outcome"] = np.array(["TN", "FP", "FN", "TP"])[2*p.y_true+p.y_pred]
        for name, keys in (
            ("age", ["age_group"]), ("sum", ["question_sum"]),
            ("age_and_sum", ["age_group", "question_sum"]),
        ):
            columns = ["TN", "FP", "FN", "TP"]
            count = p.groupby([*keys, "outcome"]).size().unstack(fill_value=0)
            count = count.reindex(columns=columns, fill_value=0).sort_index()
            reference = table("final_model_errors_by_" + name).set_index(keys).sort_index()
            pd.testing.assert_frame_equal(count.rename_axis(columns=None), reference[columns])
            np.testing.assert_allclose((count.FP + count.FN) / count.sum(axis=1), reference.error_rate)

    def test_exported_rankings_and_all_spearman_correlations(self):
        aggregate, folds = load_importance(TABLES)
        for name, column in (("global_correlations", "rho_aggregated"),
                             ("age_correlations", "rho_aggregated"), ("fold_correlations", "rho")):
            for row in table("ranking_comparison_" + name).to_dict("records"):
                vectors = []
                for side in ("left", "right"):
                    key = tuple(row[f"{k}_{side}"] for k in ("model", "technique", "scope"))
                    vectors.append(folds.loc[(row["fold"], *key)] if "fold" in row else aggregate.loc[key])
                self.assertAlmostEqual(spearmanr(*vectors).statistic, row[column])

    def test_ablation_metrics_and_paired_deltas(self):
        p = table("ablation_oof_predictions")
        self.assertFalse(p.duplicated(["approach", "scenario", "record_id"]).any())
        base = ["approach", "scenario"]
        for kind, fields in (("metrics_pooled", []), ("metrics_by_fold", ["fold"]),
                             ("age_metrics_pooled", ["age_group"]),
                             ("age_metrics_by_fold", ["age_group", "fold"])):
            verify_metrics(p, table("ablation_" + kind), base + fields)
        for prefix, bands in (("", []), ("age_", ["age_group"])):
            keys = ["approach", *bands, "fold"]
            actual = paired_deltas(table(f"ablation_{prefix}metrics_by_fold"), keys)
            expected = table(f"ablation_{prefix}paired_deltas")
            sort = [*keys, "scenario"]
            pd.testing.assert_frame_equal(actual.sort_values(sort, ignore_index=True),
                                          expected.sort_values(sort, ignore_index=True),
                                          atol=1e-14)

    def test_incomplete_or_inconsistent_ranking_exports_fail(self):
        names = ["feature_importance_by_fold.csv", "feature_importance_rankings.csv",
                 "feature_importance_by_age.csv"]
        with TemporaryDirectory(dir=ROOT / "tests") as scratch:
            destination = Path(scratch)
            for name in names[:2]:
                shutil.copyfile(TABLES / name, destination / name)
            with self.assertRaises(FileNotFoundError):
                load_importance(destination)
            shutil.copyfile(TABLES / names[2], destination / names[2])
            bad = pd.read_csv(destination / names[0])
            bad.iloc[1:].to_csv(destination / names[0], index=False)
            with self.assertRaises(ValueError):
                load_importance(destination)

    def test_ranking_exports_reject_duplicate_aggregate_keys(self):
        names = ["feature_importance_by_fold.csv", "feature_importance_rankings.csv",
                 "feature_importance_by_age.csv"]
        with TemporaryDirectory(dir=ROOT / "tests") as scratch:
            destination = Path(scratch)
            for name in names[1:]:
                for source in names:
                    shutil.copyfile(TABLES / source, destination / source)
                path = destination / name
                rows = pd.read_csv(path)
                pd.concat([rows, rows.iloc[[0]]]).to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, "chaves duplicadas"):
                    load_importance(destination)
