"""Verificações do SHAP com o pipeline e as partições experimentais locais."""

import math
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import application as app, application_explainability as exp
from src.model_evaluation import SOURCES, load_development
from src.questionnaire import questionnaire_for_age, score_responses
from test_application import INPUT_COLUMNS, MODEL_HASHES, ROOT, SYNTHETIC_PROFILES, require_local_files, synthetic_values
from test_questionnaire import reference_responses


MANIFEST = ROOT / "data/processed/experimental_partitions.csv"
BACKGROUND_FILES = (
    MANIFEST,
    ROOT / "data/processed/experimental_partitions_metadata.json",
    *(ROOT / "data/raw" / filename for filename, _, _ in SOURCES),
)


class LocalBackgroundTests(unittest.TestCase):
    def test_deterministic_sample_from_development_without_reserved_rows(self):
        require_local_files(BACKGROUND_FILES)
        manifest = pd.read_csv(MANIFEST)
        development_ids = set(manifest.loc[manifest["partition"].eq("development"), "record_id"])
        test_ids = set(manifest.loc[manifest["partition"].eq("test"), "record_id"])
        development, _, _, _ = load_development(ROOT)
        reference = development.sample(n=100, replace=False, random_state=42)
        sampled_indices = []
        original_sample = pd.DataFrame.sample

        def capture_sample(frame, *args, **kwargs):
            self.assertEqual(kwargs, {"n": 100, "replace": False, "random_state": 42})
            sample = original_sample(frame, *args, **kwargs)
            sampled_indices.append(sample.index)
            return sample

        with patch.object(pd.DataFrame, "sample", new=capture_sample):
            first = exp._select_background()
            second = exp._select_background()

        self.assertEqual(len(sampled_indices), 2)
        for index in sampled_indices:
            self.assertEqual(len(index), 100)
            self.assertTrue(index.is_unique)
            self.assertTrue(set(index) <= development_ids)
            self.assertTrue(set(index).isdisjoint(test_ids))
            self.assertTrue(index.equals(reference.index))
        self.assertTrue(first.equals(second))
        self.assertTrue(first.equals(reference.reset_index(drop=True)))


class LocalApplicationExplainabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_local_files((*BACKGROUND_FILES, *(ROOT / "models" / name for name in MODEL_HASHES)))
        cls.model = app.load_model()
        cls.explainer = exp.ScreeningExplainer(cls.model)

    def test_interventional_explanations_reconstruct_pipeline_probability_before_and_after_aggregation(self):
        tree = self.explainer._explainer
        self.assertEqual(tree.feature_perturbation, "interventional")
        self.assertEqual(tree.model.model_output, "probability")
        self.assertEqual(tree.data.shape, (100, 27))
        preprocessor = self.model.pipeline.named_steps["columntransformer"]
        yes_index = list(self.model.pipeline.classes_).index(1)
        mapping = self.explainer._mapping

        for name, profile in SYNTHETIC_PROFILES.items():
            with self.subTest(profile=name):
                payload = synthetic_values(profile)
                explanation = self.explainer.explain(payload)
                contributions = explanation.contributions
                self.assertCountEqual([item.attribute for item in contributions], INPUT_COLUMNS)
                magnitudes = [abs(item.value) for item in contributions]
                self.assertEqual(magnitudes, sorted(magnitudes, reverse=True))

                frame = app.validate_input(payload, self.model)
                transformed = preprocessor.transform(frame)
                raw = tree.shap_values(transformed)
                self.assertEqual(raw.shape, (1, 27, 2))
                self.assertEqual(mapping["transformed_feature"].tolist(), list(transformed.columns))
                signed = raw[0, :, yes_index]
                for item in contributions:
                    mask = mapping["attribute"].eq(item.attribute).to_numpy()
                    self.assertAlmostEqual(item.value, math.fsum(signed[mask]), places=12)

                before = math.fsum(signed)
                after = math.fsum(item.value for item in contributions)
                self.assertAlmostEqual(before, after, places=10)
                native_probability = self.model.pipeline.predict_proba(frame)[0, yes_index]
                self.assertEqual(explanation.probability_yes, native_probability)
                self.assertEqual(explanation.base_value, tree.expected_value[yes_index])
                np.testing.assert_allclose(
                    [explanation.base_value + before, explanation.base_value + after],
                    native_probability, rtol=1e-5, atol=1e-6,
                )

    def test_exact_repeatability_and_agreement_between_modes(self):
        originals = {
            name: self.explainer.explain(synthetic_values(profile))
            for name, profile in SYNTHETIC_PROFILES.items()
        }
        for name, profile in reversed(SYNTHETIC_PROFILES.items()):
            with self.subTest(profile=name):
                payload = synthetic_values(profile)
                age = payload["Age"]
                responses = reference_responses(name, profile[4])
                scored = score_responses(age, questionnaire_for_age(age), responses)
                self.assertEqual(self.explainer.explain(payload | scored), originals[name])

    def test_invalid_inputs_stop_before_shap(self):
        valid = synthetic_values(SYNTHETIC_PROFILES["Criança"])
        invalid = (
            {key: value for key, value in valid.items() if key != "A1"},
            dict(valid, A1=None), dict(valid, Age=7.5), dict(valid, ethnicity="?"),
        )
        with patch.object(self.explainer._explainer, "shap_values") as calculate:
            for payload in invalid:
                with self.subTest(payload=payload), self.assertRaises(ValueError):
                    self.explainer.explain(payload)
            calculate.assert_not_called()
