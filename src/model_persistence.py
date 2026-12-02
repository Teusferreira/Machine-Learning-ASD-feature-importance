"""Persistência e conferência do pipeline definitivo da etapa 15."""

import json
import os
import platform
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from .final_evaluation import FINAL_MODEL, approved_parameters, load_final_partitions
from .hashing import TEXT_HASH_CONVENTION, sha256_digest
from .model_audit import PROB_ATOL, PROB_RTOL, new_model
from .model_evaluation import RANDOM_STATE
from .preprocessing import PREDICTOR_COLUMNS, QUESTION_COLUMNS


PIPELINE_FILE = "random_forest_pipeline.joblib"
METADATA_FILE = "model_metadata.json"
CLASS_MAPPING = {"NO": 0, "YES": 1}


def input_schema(pipeline, X):
    preprocessor = pipeline.steps[0][1].named_transformers_
    ethnicity = preprocessor["ethnicity"].steps[-1][1]
    categories = {
        "gender": preprocessor["gender"].categories_[0].tolist(),
        "ethnicity": ethnicity.categories_[0].tolist(),
        "jaundice": ["no", "yes"],
    }
    schema = []
    for name in PREDICTOR_COLUMNS:
        logical_type = "binary_integer" if name in QUESTION_COLUMNS else (
            "numeric" if name == "Age" else "categorical"
        )
        schema.append({
            "name": name, "type": logical_type, "training_dtype": str(X[name].dtype),
            "recognized_values": [0, 1] if name in QUESTION_COLUMNS else categories.get(name),
        })
    return schema


def predict_yes(pipeline, X):
    if not np.array_equal(pipeline.classes_, list(CLASS_MAPPING.values())):
        raise ValueError("Mapeamento de classes incompatível com a avaliação final.")
    yes = np.flatnonzero(pipeline.classes_ == CLASS_MAPPING["YES"]).item()
    return pipeline.predict(X), pipeline.predict_proba(X)[:, yes]


def difference(actual, expected, *, atol=0, rtol=0):
    labels, scores = actual
    expected_labels, expected_scores = expected
    if labels.shape != expected_labels.shape or scores.shape != expected_scores.shape:
        raise ValueError("Dimensões de predições incompatíveis.")
    if not np.isfinite(scores).all() or not np.isfinite(expected_scores).all():
        raise ValueError("Probabilidades não finitas.")
    delta = np.abs(scores - expected_scores)
    return {
        "n": len(labels),
        "class_mismatches": int(np.count_nonzero(labels != expected_labels)),
        "probability_differences_exact": int(np.count_nonzero(delta)),
        "probabilities_outside_tolerance": int(
            np.count_nonzero(~np.isclose(scores, expected_scores, atol=atol, rtol=rtol)),
        ),
        "max_abs_probability_difference": float(delta.max()),
        "mean_abs_probability_difference": float(delta.mean()),
        "atol": atol, "rtol": rtol,
    }


def persist_final_model(root):
    model_dir = root / "models"
    pipeline_path = model_dir / PIPELINE_FILE
    metadata_path = model_dir / METADATA_FILE
    if pipeline_path.exists() or metadata_path.exists():
        raise FileExistsError("Já existe um artefato de persistência no destino.")
    parameters = approved_parameters(root)[FINAL_MODEL]
    development, reserved, _ = load_final_partitions(root)
    X_dev, y_dev, _ = development
    X_test, y_test, age_test = reserved
    reference_path = root / "result/tables/final_test_predictions.csv"
    reference_bytes = reference_path.read_bytes()
    reference = pd.read_csv(BytesIO(reference_bytes))
    reference = reference.loc[reference["approach"].eq(FINAL_MODEL)].set_index("record_id")
    if not reference.index.is_unique:
        raise ValueError("Identificadores duplicados nas previsões de referência do RF.")
    if len(reference) != 814 or set(reference.index) != set(X_test.index):
        raise ValueError("A referência do RF deve cobrir os 814 registros oficiais de teste.")
    reference = reference.loc[X_test.index]
    if (not np.array_equal(reference["y_true"], y_test)
            or not np.array_equal(reference["age_group"], age_test)
            or not reference["y_pred"].isin(CLASS_MAPPING.values()).all()
            or not reference["score"].between(0, 1).all()):
        raise ValueError("Rótulos, faixas ou predições de referência incompatíveis.")

    pipeline = new_model(FINAL_MODEL, PREDICTOR_COLUMNS, parameters)
    pipeline.fit(X_dev, y_dev)
    before = predict_yes(pipeline, X_test)
    model_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=model_dir) as temporary:
        staged_pipeline = Path(temporary) / PIPELINE_FILE
        staged_metadata = staged_pipeline.with_name(METADATA_FILE)
        joblib.dump(pipeline, staged_pipeline, compress=3)
        restored = joblib.load(staged_pipeline)
        if tuple(restored.feature_names_in_) != PREDICTOR_COLUMNS:
            raise ValueError("A ordem das entradas mudou após a persistência.")
        fitted_parameters = pipeline.steps[-1][1].get_params()
        if restored.steps[-1][1].get_params() != fitted_parameters:
            raise ValueError("Os parâmetros do classificador mudaram após a persistência.")
        schema = input_schema(restored, X_dev)
        if schema != input_schema(pipeline, X_dev):
            raise ValueError("O esquema de entrada mudou após a persistência.")
        for X in (X_dev, X_test):
            pd.testing.assert_frame_equal(
                pipeline[:-1].transform(X), restored[:-1].transform(X), check_exact=True,
            )
        after = predict_yes(restored, X_test)
        single = X_dev.iloc[[0]]
        validations = {
            "serialization_round_trip": difference(after, before),
            "stage_15_reference": difference(
                after, (reference["y_pred"].to_numpy(), reference["score"].to_numpy()),
                atol=PROB_ATOL, rtol=PROB_RTOL,
            ),
            "single_row": difference(predict_yes(restored, single), predict_yes(pipeline, single)),
        }
        tie = reference["score"].eq(0.5).to_numpy()
        validations["reference_score_ties"] = {
            "n": int(tie.sum()), "class_mismatches": int(
                np.count_nonzero(after[0][tie] != reference["y_pred"].to_numpy()[tie]),
            ),
        }
        if any(row["class_mismatches"] or row.get("probabilities_outside_tolerance", 0)
               for row in validations.values()):
            raise ValueError(f"Divergência na verificação do pipeline: {validations}")
        manifest = root / "data/processed/experimental_partitions.csv"
        metadata = {
            "model_id": FINAL_MODEL, "estimator": "RandomForestClassifier",
            "pipeline_file": PIPELINE_FILE, "attributes": list(PREDICTOR_COLUMNS),
            "input_schema": schema, "class_mapping": CLASS_MAPPING,
            "prediction_rule": "Pipeline.predict; classe YES extraída de classes_ em predict_proba.",
            "category_handling": {
                "gender": "OneHotEncoder com handle_unknown=ignore.",
                "ethnicity": "Ausências e '?' são convertidos em 'unknown'; categorias não vistas são ignoradas.",
                "jaundice": "Mapeamento no=0 e yes=1; demais valores são rejeitados.",
            },
            "approved_hyperparameters": parameters, "estimator_parameters": fitted_parameters,
            "random_state": RANDOM_STATE,
            "training_partition": {
                "name": "development", "n": len(X_dev),
                "manifest": manifest.relative_to(root).as_posix(),
                "manifest_sha256": sha256_digest(manifest.read_bytes(), text=True),
                "hash_convention": TEXT_HASH_CONVENTION,
            },
            "verification_reference": {
                "file": reference_path.relative_to(root).as_posix(), "n": len(reference),
                "sha256": sha256_digest(reference_bytes, text=True),
                "hash_convention": TEXT_HASH_CONVENTION,
            },
            "versions": {
                "python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
            },
            "sha256": sha256_digest(staged_pipeline.read_bytes()),
            "size_bytes": staged_pipeline.stat().st_size,
            "validation": validations,
            "limitations": [
                "Uso acadêmico para classificação do rótulo de triagem do dataset.",
                "Ausência de validação diagnóstica clínica e de avaliação externa.",
                "Possível circularidade dos rótulos, atalhos demográficos e generalização limitada.",
                "A equivalência das perguntas entre faixas etárias permanece por verificar.",
            ],
        }
        staged_metadata.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        # Crie os destinos exclusivamente após verificar ambos os artefatos.
        published = []
        try:
            for source, target in ((staged_pipeline, pipeline_path), (staged_metadata, metadata_path)):
                os.link(source, target)
                published.append(target)
        except OSError:
            for target in published:
                target.unlink()
            raise
    return metadata
