"""Testes da inferência da aplicação e dos artefatos locais aprovados."""

from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src import application as app


ROOT = Path(__file__).resolve().parents[1]
ITEM_CODES = tuple(f"A{index}" for index in range(1, 11))
INPUT_COLUMNS = (*ITEM_CODES, "Age", "gender", "ethnicity", "jaundice")
MODEL_HASHES = {
    "random_forest_pipeline.joblib": "a4c2794e526959e830ec8bfe437830d713ddfb9f72d72c6f9cb50e54fd4277fc",
    "model_metadata.json": "74af5facbadf828085cc1cc90a69957476da9c4c5c469bace0758df0d23a95dc",
}
SYNTHETIC_PROFILES = {
    "Criança": (7, "f", "asian", "no", (1, 0, 1, 0, 1, 0, 1, 0, 1, 0), "YES", 0.395, 0.605),
    "Adolescente": (14, "m", "unknown", "yes", (0, 0, 1, 0, 0, 1, 0, 0, 1, 0), "NO", 0.670, 0.330),
    "Adulto": (32, "m", "white european", "no", (1, 1, 0, 1, 1, 0, 1, 1, 0, 1), "YES", 0.450, 0.550),
}


def synthetic_values(profile):
    """Monte a entrada experimental de um dos perfis sintéticos."""
    age, gender, ethnicity, jaundice, scores, *_ = profile
    return dict(zip(INPUT_COLUMNS, (*scores, age, gender, ethnicity, jaundice), strict=True))


def require_local_files(paths):
    """Ignore apenas testes que dependem de arquivos locais indisponíveis."""
    for path in paths:
        try:
            with path.open("rb") as source:
                source.read(1)
        except (FileNotFoundError, PermissionError) as exc:
            raise unittest.SkipTest(f"Artefato local indisponível para leitura: {path.name}.") from exc


class SimulatedArtifactLoadingTests(unittest.TestCase):
    def setUp(self):
        self.data = {"random_forest_pipeline.joblib": b"pipeline simulado", "model_metadata.json": b"{}"}
        digests = {name: sha256(data).hexdigest() for name, data in self.data.items()}
        self.enterContext(patch.object(app, "_APPROVED_HASHES", digests))

    def test_hashes_for_both_artifacts_are_checked_before_loading_the_same_bytes(self):
        order = []

        def digest(data):
            order.append(data)
            return sha256(data).hexdigest()

        def deserialize(stream):
            self.assertCountEqual(order, self.data.values())
            self.assertEqual(stream.read(), self.data["random_forest_pipeline.joblib"])
            return pipeline

        pipeline = object()
        with (
            patch.object(Path, "read_bytes", autospec=True, side_effect=lambda path: self.data[path.name]) as read,
            patch.object(app, "sha256_digest", side_effect=digest),
            patch.object(app.joblib, "load", side_effect=deserialize) as load,
            patch.object(app, "_validate_compatibility") as validate,
        ):
            self.assertIs(app.load_model(), validate.return_value)
        self.assertEqual(read.call_count, 2)
        load.assert_called_once()
        validate.assert_called_once_with(pipeline, {})

    def test_missing_or_corrupt_artifacts_are_never_deserialized(self):
        for name in self.data:
            for missing in (True, False):
                with self.subTest(artifact=name, missing=missing):
                    def read(path):
                        if path.name != name:
                            return self.data[path.name]
                        if missing:
                            raise FileNotFoundError(path)
                        return self.data[name] + b" alterado"

                    with (
                        patch.object(Path, "read_bytes", autospec=True, side_effect=read),
                        patch.object(app.joblib, "load") as load,
                        self.assertRaisesRegex(app.ArtifactError, "ausente" if missing else "SHA-256"),
                    ):
                        app.load_model()
                    load.assert_not_called()


class SimulatedApplicationTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = Mock(classes_=np.array([0, 1]))
        self.model = app.ScreeningModel(self.pipeline, ("f", "m"), ("asian", "unknown", "white european"))
        self.values = synthetic_values(SYNTHETIC_PROFILES["Criança"])

    def test_frame_order_types_and_accepted_age_endpoints(self):
        for age in (1, 64):
            with self.subTest(age=age):
                values = dict(self.values, Age=age, ethnicity="unknown")
                frame = app.validate_input(dict(reversed(values.items())), self.model)
                self.assertEqual(frame.shape, (1, 14))
                self.assertEqual(tuple(frame.columns), INPUT_COLUMNS)
                self.assertEqual(tuple(map(str, frame.dtypes)), ("int64",) * 10 + ("float64",) + ("str",) * 3)
                self.assertEqual(frame.iloc[0].to_dict(), dict(values, Age=float(age)))

    def test_missing_extra_and_invalid_values_stop_before_inference(self):
        cases = [dict(self.values, extra=0)]
        cases.extend({k: v for k, v in self.values.items() if k != column} for column in INPUT_COLUMNS)
        for field, invalid in {
            "A1": (-1, 2, "1", 1.0, True, np.bool_(False)),
            "Age": (0, 65, 7.5, "7", False),
            "gender": ("unknown",), "ethnicity": ("?", "unrecognized"), "jaundice": ("maybe",),
        }.items():
            cases.extend(dict(self.values, **{field: value}) for value in invalid)
        for field in INPUT_COLUMNS:
            cases.extend(dict(self.values, **{field: bad}) for bad in (None, np.nan, np.inf, -np.inf))

        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                app.predict(self.model, case)
        self.pipeline.predict.assert_not_called()
        self.pipeline.predict_proba.assert_not_called()

    def test_tie_uses_class_returned_by_predict(self):
        self.pipeline.predict_proba.return_value = [[0.5, 0.5]]
        for code, label in ((0, "NO"), (1, "YES")):
            with self.subTest(label=label):
                self.pipeline.predict.return_value = [code]
                self.assertEqual(app.predict(self.model, self.values), app.ScreeningPrediction(label, .5, .5))

    def test_invalid_prediction_probabilities_are_rejected(self):
        self.pipeline.predict.return_value = [0]
        for probabilities in (
            [.4, .6], [[.4, .6], [.4, .6]], [[np.nan, .5]], [[np.inf, 0]],
            [[-.1, 1.1]], [[.4, .5]], [["0.4", "0.6"]],
        ):
            with self.subTest(probabilities=probabilities), self.assertRaises(app.InferenceError):
                self.pipeline.predict_proba.return_value = probabilities
                app.predict(self.model, self.values)


class LocalApplicationArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_local_files(ROOT / "models" / name for name in MODEL_HASHES)
        cls.model = app.load_model()

    def test_approved_hashes_schema_and_class_order(self):
        for name, expected in MODEL_HASHES.items():
            with self.subTest(artifact=name):
                self.assertEqual(sha256((ROOT / "models" / name).read_bytes()).hexdigest(), expected)
        self.assertEqual(tuple(self.model.pipeline.feature_names_in_), INPUT_COLUMNS)
        self.assertEqual(list(self.model.pipeline.classes_), [0, 1])

    def test_three_synthetic_predictions(self):
        for name, profile in SYNTHETIC_PROFILES.items():
            with self.subTest(profile=name):
                self.assertEqual(
                    app.predict(self.model, synthetic_values(profile)), app.ScreeningPrediction(*profile[-3:]),
                )
