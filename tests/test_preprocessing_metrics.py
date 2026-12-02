import unittest

import numpy as np
import pandas as pd

from src.model_audit import compare_reference
from src.model_evaluation import classification_metrics, threshold_for_training
from src.preprocessing import PREDICTOR_COLUMNS, QUESTION_COLUMNS, build_preprocessor
from test_integrity import feature_rows


class PreprocessorTests(unittest.TestCase):
    def setUp(self):
        self.train = feature_rows(4)
        self.train["Age"] = [10, 20, 10, 20]
        self.train["gender"] = ["f", "m", "m", "f"]
        self.train["ethnicity"] = ["asian", "?", "asian", None]
        self.train["jaundice"] = ["no", "yes", "no", "yes"]

    def test_predictor_order_domain_and_extraneous_fields(self):
        source = self.train.assign(ASD_label=[0, 1, 1, 0], record_id=12, group_id=10)
        result = build_preprocessor(scale_age=False).fit_transform(source)
        self.assertEqual(tuple(source.columns[:14]), PREDICTOR_COLUMNS)
        self.assertEqual(result.columns[:10].tolist(), [f"questions__{q}" for q in QUESTION_COLUMNS])
        self.assertFalse(any(k in c for c in result for k in ("ASD_label", "record_id", "group_id")))
        pd.testing.assert_frame_equal(
            result.iloc[:, :10].set_axis(list(QUESTION_COLUMNS), axis=1), self.train[list(QUESTION_COLUMNS)],
        )
        self.assertEqual(result["jaundice__jaundice"].dtype, np.dtype("int8"))
        self.assertEqual(result["jaundice__jaundice"].tolist(), [0, 1, 0, 1])

    def test_scaling_uses_only_training_and_forest_preserves_age(self):
        val = self.train.iloc[[0]].assign(Age=100)
        lr = build_preprocessor(scale_age=True).fit(self.train)
        rf = build_preprocessor(scale_age=False).fit(self.train)
        self.assertEqual(lr.transform(val)["age__Age"].item(), 17)
        self.assertEqual(lr.named_steps["preprocessing"].named_transformers_["age"].mean_.item(), 15)
        self.assertEqual(rf.transform(val)["age__Age"].item(), 100)

    def test_unknown_categories_and_missing_ethnicity(self):
        pipe = build_preprocessor(scale_age=False).fit(self.train)
        val = self.train.assign(gender=["f", "u", "f", "m"], ethnicity=["asian", "new", None, "?"])
        result = pipe.transform(val)
        self.assertEqual(result["gender__gender_f"].tolist(), [1, 0, 1, 0])
        self.assertEqual(result.filter(like="gender__").iloc[1].sum(), 0)
        self.assertEqual(result.filter(like="ethnicity__").iloc[1].sum(), 0)
        self.assertEqual(result["ethnicity__ethnicity_unknown"].tolist(), [0, 0, 1, 1])
        self.assertFalse(any("new" in col for col in result))

    def test_invalid_jaundice_is_rejected(self):
        pipe = build_preprocessor(scale_age=False).fit(self.train)
        with self.assertRaisesRegex(ValueError, "jaundice"):
            pipe.transform(self.train.assign(jaundice="invalid"))


class MetricsTests(unittest.TestCase):
    def test_binary_metrics_and_score_ties(self):
        result = classification_metrics([0, 0, 1, 1, 1], [0, 1, 0, 1, 1], [.1, .8, .3, .8, .9])
        self.assertEqual([result[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 1, 2])
        for k, value in {"accuracy": 3/5, "precision": 2/3, "recall": 2/3,
                         "specificity": 1/2, "f1": 2/3, "roc_auc": 4.5/6}.items():
            self.assertAlmostEqual(result[k], value, msg=k)

    def test_missing_positive_class_and_null_denominators(self):
        result = classification_metrics([0, 0], [0, 0], [.1, .2])
        for k in ("f1", "precision", "recall", "roc_auc"):
            self.assertTrue(np.isnan(result[k]), k)
        self.assertEqual(result["specificity"], 1)

    def test_missing_negative_class(self):
        result = classification_metrics([1, 1], [0, 1], [.3, .8])
        self.assertTrue(np.isnan(result["specificity"]))
        self.assertTrue(np.isnan(result["roc_auc"]))
        self.assertEqual(result["recall"], .5)

    def test_threshold_maximizes_f1_and_breaks_ties_by_smallest(self):
        scores = np.array([0, 1, 4, 4])
        self.assertEqual(threshold_for_training(scores, np.array([0, 0, 1, 1])), 2)

    def test_reference_alignment_is_by_id_and_rejects_wrong_labels(self):
        original = pd.DataFrame({
            "approach": ["model"] * 4, "record_id": [42, 99, 12, 15],
            "fold": [1, 1, 2, 2], "age_group": ["child"] * 4,
            "y_true": [0, 1, 0, 1], "y_pred": [0, 1, 0, 1], "score": [.2, .8, .3, .9],
        })
        pairs, _ = compare_reference(original, original.iloc[::-1])
        self.assertTrue(pairs["label_equal"].all())
        self.assertTrue(pairs["score_within_tolerance"].all())
        other = original.assign(y_true=1-original["y_true"])
        with self.assertRaisesRegex(ValueError, "y_true"):
            compare_reference(original, other)
