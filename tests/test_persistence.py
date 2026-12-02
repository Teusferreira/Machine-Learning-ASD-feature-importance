import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from src.final_evaluation import FINAL_MODEL, FROZEN_PARAMETERS
from src.model_audit import new_model
from src.model_persistence import METADATA_FILE, PIPELINE_FILE, persist_final_model, predict_yes
from src.preprocessing import PREDICTOR_COLUMNS
from test_integrity import feature_rows


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def checked_load(path, expected_hash):
    """Barreira do teste para abrir somente bytes com a identidade esperada."""
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
            raise ValueError("SHA-256 divergente")
        stream.seek(0)
        return joblib.load(stream)


class PersistedArtifactTests(unittest.TestCase):
    def test_normal_environment_can_read_model_and_metadata(self):
        with (MODELS / PIPELINE_FILE).open("rb") as stream:
            self.assertTrue(stream.read(1))
        self.assertTrue((MODELS / METADATA_FILE).read_bytes())

    def metadata(self):
        try:
            return json.loads((MODELS / METADATA_FILE).read_bytes())
        except PermissionError:
            self.skipTest("Artefatos indisponíveis para leitura neste ambiente.")

    def test_hash_schema_and_inference_from_other_working_directory(self):
        metadata = self.metadata()
        with TemporaryDirectory(dir=ROOT / "tests") as scratch:
            cwd = Path.cwd()
            try:
                os.chdir(scratch)
                pipeline = checked_load(MODELS / PIPELINE_FILE, metadata["sha256"])
                check_is_fitted(pipeline.steps[0][1])
                rf = pipeline.steps[-1][1]
                check_is_fitted(rf)
                self.assertEqual(len(rf.estimators_), 200)
                self.assertEqual(rf.get_params(), metadata["estimator_parameters"])
                self.assertEqual(tuple(pipeline.feature_names_in_), PREDICTOR_COLUMNS)
                self.assertEqual(pipeline.classes_.tolist(), [0, 1])
                X = feature_rows(2)
                native_labels = pipeline.predict(X)
                all_probabilities = pipeline.predict_proba(X)
                labels, yes = predict_yes(pipeline, X)
                np.testing.assert_array_equal(labels, native_labels)
                np.testing.assert_array_equal(yes, all_probabilities[:, 1])
                np.testing.assert_allclose(all_probabilities.sum(axis=1), 1)
                np.testing.assert_array_equal(labels, pipeline.classes_[all_probabilities.argmax(axis=1)])
            finally:
                os.chdir(cwd)

    def test_corrupt_or_missing_copy_is_never_deserialized(self):
        metadata = self.metadata()
        with TemporaryDirectory(dir=ROOT / "tests") as scratch:
            copy = Path(scratch) / PIPELINE_FILE
            with patch("joblib.load") as deserialize:
                with self.assertRaises(FileNotFoundError):
                    checked_load(copy, metadata["sha256"])
                copy.write_bytes((MODELS / PIPELINE_FILE).read_bytes() + b"x")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    checked_load(copy, metadata["sha256"])
                deserialize.assert_not_called()


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.models = self.root / "models"
        self.models.mkdir()

    def test_occupied_or_partial_destination_is_preserved(self):
        for occupied in (PIPELINE_FILE, METADATA_FILE):
            with self.subTest(occupied=occupied):
                path = self.models / occupied
                path.write_bytes(b"existing")
                with patch("src.model_persistence.load_final_partitions") as load:
                    with self.assertRaises(FileExistsError):
                        persist_final_model(self.root)
                    load.assert_not_called()
                self.assertEqual(path.read_bytes(), b"existing")
                self.assertEqual(list(self.models.iterdir()), [path])
                path.unlink()

    def test_half_published_pair_rolls_back_after_metadata_write_failure(self):
        train = feature_rows(12)
        y_train = pd.Series(np.arange(12) % 2)
        validation = feature_rows(814).set_axis(pd.RangeIndex(1000, 1814))
        y = pd.Series(np.arange(len(validation)) % 2, index=validation.index)
        age = pd.Series("adult", index=validation.index)
        tiny = {**FROZEN_PARAMETERS[FINAL_MODEL], "classifier__n_estimators": 2}

        def model_factory():
            return new_model(FINAL_MODEL, PREDICTOR_COLUMNS, tiny)

        model = model_factory().fit(train, y_train)
        labels, proba = predict_yes(model, validation)
        tables = self.root / "result/tables"
        tables.mkdir(parents=True)
        manifest = self.root / "data/processed"
        manifest.mkdir(parents=True)
        (manifest / "experimental_partitions.csv").write_bytes(b"synthetic")
        ref = pd.DataFrame({"record_id": validation.index, "age_group": age, "y_true": y,
                            "approach": FINAL_MODEL, "y_pred": labels, "score": proba})
        reference = tables / "final_test_predictions.csv"
        ref.to_csv(reference, index=False)
        before = reference.read_bytes()
        link = os.link

        def break_metadata(source, target):
            if target.name == METADATA_FILE:
                raise OSError("simulated publication failure")
            return link(source, target)

        with (
            patch("src.model_persistence.approved_parameters", return_value={FINAL_MODEL: tiny}),
            patch("src.model_persistence.load_final_partitions",
                  return_value=((train, y_train, None), (validation, y, age), None)),
            patch("src.model_persistence.new_model", side_effect=lambda *args: model_factory()),
            patch("src.model_persistence.os.link", side_effect=break_metadata) as publish,
        ):
            with self.assertRaisesRegex(OSError, "simulated publication failure"):
                persist_final_model(self.root)
            self.assertEqual(publish.call_count, 2)
        self.assertEqual(list(self.models.iterdir()), [])
        self.assertEqual(reference.read_bytes(), before)

    def test_native_tie_using_small_synthetic_model(self):
        X = feature_rows(2)
        X.iloc[1] = X.iloc[0].to_numpy()
        one_tree = {**FROZEN_PARAMETERS[FINAL_MODEL], "classifier__n_estimators": 1}
        pipe = new_model(FINAL_MODEL, PREDICTOR_COLUMNS, one_tree)
        pipe.steps[-1][1].set_params(bootstrap=False)
        pipe.fit(X, [0, 1])
        classes, scores = predict_yes(pipe, X.iloc[[0]])
        self.assertEqual(scores.item(), .5)
        self.assertEqual(classes.item(), pipe.predict(X.iloc[[0]]).item())
        self.assertEqual(classes.item(), 0)
