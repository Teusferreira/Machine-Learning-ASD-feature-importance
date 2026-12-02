import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from src.final_evaluation import load_final_partitions
from src.hashing import TEXT_HASH_CONVENTION, sha256_digest
from src.model_evaluation import SOURCES, evaluate_oof, load_development
from src.preprocessing import PREDICTOR_COLUMNS, QUESTION_COLUMNS


def feature_rows(n):
    numbers = np.arange(n)
    frame = pd.DataFrame({name: (numbers >> i) % 2 for i, name in enumerate(QUESTION_COLUMNS)})
    return frame.assign(Age=numbers + 10, gender="f", ethnicity="asian", jaundice="no")


def synthetic_repository(root):
    raw, processed, tables = root / "data/raw", root / "data/processed", root / "result/tables"
    for directory in (raw, processed, tables):
        directory.mkdir(parents=True)
    X = feature_rows(4068)
    X.iloc[1:3] = X.iloc[0].to_numpy()
    y = np.where(np.arange(len(X)) % 2, "YES", "NO")
    y[2] = "NO"
    rows = X.assign(ASD_label=y)
    sources = []
    start = 0
    for name, _, n in SOURCES:
        file = raw / name
        rows.iloc[start:start + n].to_csv(file, index=False)
        sources.append({"file": name, "sha256": sha256_digest(file.read_bytes(), text=True)})
        start += n
    manifest = pd.DataFrame({
        "record_id": X.index, "group_id": X.index,
        "partition": np.where(X.index < 3254, "development", "test"),
        "validation_fold": pd.Series(X.index % 5 + 1, dtype="Int8").where(X.index < 3254),
    })
    manifest.loc[1:2, ["group_id", "validation_fold"]] = [0, 1]
    manifest_path = processed / "experimental_partitions.csv"
    manifest.to_csv(manifest_path, index=False)
    meta_path = processed / "experimental_partitions_metadata.json"
    meta_path.write_text(json.dumps({
        "hash_convention": TEXT_HASH_CONVENTION,
        "sources": sources, "group_columns": list(PREDICTOR_COLUMNS),
        "splitter": "StratifiedGroupKFold", "n_splits": 5, "shuffle": True, "random_state": 42,
        "initial_stratification": {"mode": "class_age"},
        "cv_stratification": {"mode": "class_age"},
    }), encoding="utf-8")
    (tables / "feature_importance_metadata.json").write_text(json.dumps({
        "partitions_sha256": sha256_digest(manifest_path.read_bytes(), text=True),
        "partition_metadata_sha256": sha256_digest(meta_path.read_bytes(), text=True),
    }), encoding="utf-8")
    return manifest_path, meta_path, manifest


class HashTests(unittest.TestCase):
    def test_line_endings_and_real_change(self):
        lf = b"abc\ndef\n"
        crlf = b"abc\r\ndef\r\n"
        self.assertEqual(sha256_digest(lf, text=True), sha256_digest(crlf, text=True))
        self.assertNotEqual(sha256_digest(lf, text=True), sha256_digest(lf + b"x", text=True))
        self.assertEqual(sha256_digest(crlf), hashlib.sha256(crlf).hexdigest())
        self.assertNotEqual(sha256_digest(lf), sha256_digest(crlf))


class PartitionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path.cwd() / "tests")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path, self.meta, self.frame = synthetic_repository(self.root)
        # Fix the approved synthetic fingerprint before any test mutates the fixture.
        approved = json.loads(
            (self.root / "result/tables/feature_importance_metadata.json").read_bytes()
        )["partitions_sha256"]
        override = patch("src.model_evaluation.APPROVED_MANIFEST_SHA256", approved)
        override.start()
        self.addCleanup(override.stop)

    def write_manifest(self):
        self.frame.to_csv(self.path, index=False)

    def swapped_folds(self):
        self.frame["validation_fold"] = self.frame["validation_fold"].replace({1: 2, 2: 1})
        self.write_manifest()

    def test_order_and_duplicate_labels(self):
        X, y, age, cv = load_development(self.root)
        self.assertEqual(tuple(X.columns), PREDICTOR_COLUMNS)
        self.assertEqual(X.index.tolist(), list(range(3254)))
        self.assertEqual((age.iloc[2513], age.iloc[2514]), ("child", "adolescent"))
        self.assertEqual(X.loc[2514, "Age"], 2524)
        self.assertEqual(y.iloc[:3].tolist(), [0, 1, 0])
        self.assertTrue(set(range(3)).issubset(cv[0][1]))
        self.assertTrue(X.iloc[0].equals(X.iloc[1]))

    def test_rejects_reversed_source_order(self):
        data = json.loads(self.meta.read_bytes())
        data["sources"].reverse()
        self.meta.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Ordem"):
            load_development(self.root)

    def test_rejects_modified_source_content(self):
        file = self.root / "data/raw" / SOURCES[0][0]
        with file.open("ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "Hash"):
            load_development(self.root)

    def test_missing_manifest(self):
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            load_development(self.root)

    def test_nonbinary_answer_is_rejected_even_with_matching_source_hash(self):
        file = self.root / "data/raw" / SOURCES[0][0]
        answers = pd.read_csv(file)
        answers.loc[0, "A1"] = 2
        answers.to_csv(file, index=False)
        metadata = json.loads(self.meta.read_bytes())
        metadata["sources"][0]["sha256"] = sha256_digest(file.read_bytes(), text=True)
        self.meta.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Dom"):
            load_development(self.root)

    def test_invalid_identifier(self):
        self.frame.loc[1, "record_id"] = 0
        self.write_manifest()
        with self.assertRaises(ValueError):
            load_development(self.root)

    def test_shared_groups_across_test(self):
        self.frame.loc[3254, "group_id"] = 0
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "grupos compartilhados"):
            load_development(self.root)

    def test_shared_groups_across_folds(self):
        self.frame.loc[1, "validation_fold"] = 2
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "grupos compartilhados"):
            load_development(self.root)

    def test_final_rejects_structurally_valid_manifest_with_other_folds(self):
        self.swapped_folds()
        with self.assertRaisesRegex(ValueError, "Hash"):
            load_final_partitions(self.root)

    def test_development_rejects_structurally_valid_manifest_with_other_folds(self):
        self.swapped_folds()
        with self.assertRaisesRegex(ValueError, "SHA-256 normalizado divergente"):
            load_development(self.root)

    def test_development_accepts_equivalent_manifest_line_endings(self):
        lf = self.path.read_bytes().replace(b"\r\n", b"\n")
        self.path.write_bytes(lf)
        first = load_development(self.root)
        self.path.write_bytes(lf.replace(b"\n", b"\r\n"))
        second = load_development(self.root)
        pd.testing.assert_frame_equal(first[0], second[0])
        pd.testing.assert_series_equal(first[1], second[1])
        pd.testing.assert_series_equal(first[2], second[2])
        for (a_train, a_valid), (b_train, b_valid) in zip(first[3], second[3], strict=True):
            np.testing.assert_array_equal(a_train, b_train)
            np.testing.assert_array_equal(a_valid, b_valid)

    def test_final_accepts_approved_manifest_and_preserves_partition_identity(self):
        development, reserved, _ = load_final_partitions(self.root)
        self.assertEqual(development[0].index.tolist(), list(range(3254)))
        self.assertEqual(reserved[0].index.tolist(), list(range(3254, 4068)))

    def test_oof_coverage_and_alignment(self):
        X = feature_rows(12)
        X.index = pd.Index([91, 20, 13, 47, 53, 64, 48, 16, 21, 77, 32, 1])
        y = pd.Series([0, 1] * 6, index=X.index)
        age = pd.Series(["child", "adult"] * 6, index=X.index)
        cv = [(np.arange(6, 12), np.arange(6)), (np.arange(6), np.arange(6, 12))]
        oof, _ = evaluate_oof({"dummy": DummyClassifier(strategy="most_frequent")}, X, y, age, cv)
        for _, block in oof.groupby("approach"):
            self.assertEqual(block["record_id"].tolist(), X.index.tolist())
            self.assertEqual(block["y_true"].tolist(), y.tolist())
            self.assertEqual(block["age_group"].tolist(), age.tolist())
            self.assertEqual(block["fold"].tolist(), [1] * 6 + [2] * 6)

    def test_oof_rejects_repeated_validation(self):
        X = feature_rows(8)
        y = pd.Series([0, 1] * 4)
        age = pd.Series(["child"] * len(X))
        split = np.arange(4, 8), np.arange(4)
        with self.assertRaises(ValueError):
            evaluate_oof({}, X, y, age, [split, split])


class OfficialPartitionTests(unittest.TestCase):
    def test_development_accepts_official_manifest(self):
        root = Path(__file__).resolve().parents[1]
        X, y, age, cv = load_development(root)
        self.assertEqual(X.shape, (3254, 14))
        self.assertTrue(X.index.equals(y.index) and X.index.equals(age.index))
        np.testing.assert_array_equal(
            np.sort(np.concatenate([validation for _, validation in cv])), np.arange(len(X)),
        )
