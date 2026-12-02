from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.feature_ablation import feature_sets, run_ablation
from src.feature_importance import (
    AGE_GROUPS, MODEL_NAMES, aggregate_shap, fitted_attribute_values,
    shap_positive_output, summarize_importance,
)
from src.final_evaluation import FROZEN_PARAMETERS
from src.preprocessing import PREDICTOR_COLUMNS
from src.ranking_comparison import correlation_matrix, rho
from test_integrity import feature_rows


class ImportanceTests(unittest.TestCase):
    def test_l2_and_gini_aggregate_transformed_categories(self):
        mapping = pd.DataFrame({
            "transformed_feature": ["eth_a", "eth_b", "age"],
            "attribute": ["ethnicity", "ethnicity", "Age"],
        })
        lr = SimpleNamespace(classes_=[0, 1], coef_=np.array([[3., -4., -2.]]))
        rf = SimpleNamespace(classes_=[0, 1], criterion="gini",
                             feature_importances_=np.array([.2, .3, .5]))
        _, _, l2 = fitted_attribute_values(lr, mapping, is_logistic=True)
        _, _, gini = fitted_attribute_values(rf, mapping, is_logistic=False)
        ethnicity, age = (PREDICTOR_COLUMNS.index(a) for a in ("ethnicity", "Age"))
        self.assertEqual((l2[ethnicity], l2[age]), (5, 2))
        self.assertEqual((gini[ethnicity], gini[age]), (.5, .5))

    def test_shap_additivity_on_a_fitted_synthetic_logistic_model(self):
        train = pd.DataFrame({"x": [0., 1., 2., 3.], "z": [1., 0., 1., 0.]})
        model = LogisticRegression(random_state=42).fit(train, [0, 0, 1, 1])
        values, base, output, scale, error = shap_positive_output(
            model, train, train.iloc[[0, 3]], is_logistic=True,
        )
        np.testing.assert_allclose(values.sum(axis=1) + base, output, atol=1e-10)
        self.assertEqual(scale, "yes_log_odds")
        self.assertLess(error, 1e-10)

    def test_shap_preserves_signed_sums_before_absolute_value(self):
        mapping = pd.DataFrame({"attribute": [*PREDICTOR_COLUMNS, "ethnicity"]})
        values = np.zeros((2, len(mapping)))
        values[:, -1] = [2, -1]
        values[:, PREDICTOR_COLUMNS.index("ethnicity")] = [-3, 5]
        aggregate = aggregate_shap(values, mapping, [19, 21])
        self.assertEqual(aggregate["ethnicity"].tolist(), [-1, 4])
        np.testing.assert_array_equal(aggregate.sum(axis=1), values.sum(axis=1))

    def test_ranking_orders_means_and_breaks_ties_by_name(self):
        sets = [(m, t, g) for m in MODEL_NAMES for t in ("permutation", "shap")
                for g in ("all", *AGE_GROUPS)]
        sets += [(MODEL_NAMES[0], "logistic_coefficients", "all"),
                 (MODEL_NAMES[1], "gini_impurity", "all")]
        rows = [
            dict(model=m, technique=t, scope=g, attribute=a, fold=f,
                 importance=5 if a in ("A1", "A2") else 2, n_records=4)
            for m, t, g in sets for f in range(1, 6) for a in reversed(PREDICTOR_COLUMNS)
        ]
        result = summarize_importance(pd.DataFrame(rows))
        for _, block in result.groupby(["model", "technique", "scope"]):
            self.assertEqual(block.attribute.iloc[:3].tolist(), ["A1", "A2", "A10"])
            self.assertEqual(block["rank"].tolist(), list(range(1, 15)))
        with self.assertRaises(ValueError):
            summarize_importance(pd.DataFrame(rows[:-1]))

    def test_spearman_averages_ties_and_preserves_undefined(self):
        x = pd.Series([1, 1, 3, 4])
        y = pd.Series([1, 2, 2, 4])
        constant = pd.Series([1, 1, 1, 1])
        self.assertAlmostEqual(rho(x, y), 5/6)
        self.assertTrue(np.isnan(rho(x, constant)))
        result = correlation_matrix([x, y, constant])
        np.testing.assert_allclose(result, [[1, 5/6, np.nan], [5/6, 1, np.nan],
                                            [np.nan, np.nan, np.nan]])

    def test_top_k_is_nested_and_ablation_drops_exactly_one(self):
        ranking = pd.DataFrame({"attribute": list(reversed(PREDICTOR_COLUMNS))})
        cases = feature_sets(ranking)
        for k in (4, 6, 8):
            self.assertEqual(cases[f"top_{k}"], tuple(ranking.attribute.iloc[:k]))
        for attribute in PREDICTOR_COLUMNS:
            self.assertEqual(set(cases[f"drop_{attribute}"]), set(PREDICTOR_COLUMNS) - {attribute})

    def test_external_validation_changes_do_not_change_selection(self):
        X = feature_rows(60)
        y = pd.Series(np.arange(60) % 2)
        age = pd.Series(np.where(np.arange(60) % 4 < 2, "child", "adult"))
        groups = pd.Series(np.arange(60))
        cv = [(np.arange(50), np.arange(50, 60))]
        model = "logistic_optimized"
        options = {model: FROZEN_PARAMETERS[model]}
        original = run_ablation(X, y, age, groups, cv, options, [])
        changed = X.copy()
        changed.loc[50:, "A1"] = 1 - changed.loc[50:, "A1"]
        changed.loc[50:, "Age"] = 999
        changed_y = y.copy()
        changed_y.loc[50:] = 1 - changed_y.loc[50:]
        alternative = run_ablation(changed, changed_y, age, groups, cv, options, [])
        pd.testing.assert_frame_equal(original["internal_rankings"], alternative["internal_rankings"])
        pd.testing.assert_frame_equal(original["scenario_features"], alternative["scenario_features"])
        inner = original["internal_assignments"]
        self.assertEqual(set(inner.record_id), set(range(50)))
        self.assertTrue(inner.groupby("group_id").side.nunique().eq(1).all())
        self.assertEqual(set(original["oof_predictions"].record_id), set(range(50, 60)))
