"""Carregamento, validação e inferência do modelo acadêmico de triagem."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from numbers import Integral
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .hashing import sha256_digest
from .preprocessing import PREDICTOR_COLUMNS, QUESTION_COLUMNS


_MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
_PIPELINE_FILE = "random_forest_pipeline.joblib"
_METADATA_FILE = "model_metadata.json"
_APPROVED_HASHES = {
    _PIPELINE_FILE: "a4c2794e526959e830ec8bfe437830d713ddfb9f72d72c6f9cb50e54fd4277fc",
    _METADATA_FILE: "74af5facbadf828085cc1cc90a69957476da9c4c5c469bace0758df0d23a95dc",
}
_CLASS_MAPPING = {"NO": 0, "YES": 1}
_DTYPES = {
    **dict.fromkeys(QUESTION_COLUMNS, "int64"),
    "Age": "float64",
    "gender": "str",
    "ethnicity": "str",
    "jaundice": "str",
}
_JAUNDICE_VALUES = ("no", "yes")


class ArtifactError(RuntimeError):
    """Indica falha na leitura, integridade ou compatibilidade dos artefatos."""


class InferenceError(RuntimeError):
    """Indica falha de execução ou retorno inválido do pipeline."""


@dataclass(frozen=True)
class ScreeningModel:
    """Agrupa o pipeline verificado e os domínios categóricos da entrada."""

    pipeline: Pipeline
    gender_values: tuple[str, ...]
    ethnicity_values: tuple[str, ...]


@dataclass(frozen=True)
class ScreeningPrediction:
    """Representa a classe prevista e as probabilidades dos rótulos de triagem."""

    predicted_class: str
    probability_no: float
    probability_yes: float


def _read_verified(filename: str) -> bytes:
    """Leia um artefato local e confira seu hash sobre os bytes originais."""
    try:
        data = (_MODEL_DIR / filename).read_bytes()
    except FileNotFoundError as exc:
        raise ArtifactError(f"Artefato ausente em models/: {filename}.") from exc
    except OSError as exc:
        raise ArtifactError(f"Não foi possível ler {filename}. Verifique as permissões.") from exc
    if sha256_digest(data) != _APPROVED_HASHES[filename]:
        raise ArtifactError(f"SHA-256 divergente para {filename}. Use o artefato aprovado.")
    return data


def _validate_compatibility(pipeline: object, metadata: dict) -> ScreeningModel:
    """Confira o contrato de entrada e saída e os domínios dos encoders ajustados."""
    if (metadata["pipeline_file"] != _PIPELINE_FILE
            or metadata["sha256"] != _APPROVED_HASHES[_PIPELINE_FILE]
            or metadata["attributes"] != list(PREDICTOR_COLUMNS)
            or metadata["class_mapping"] != _CLASS_MAPPING):
        raise ArtifactError("Os metadados não correspondem ao modelo aprovado.")

    schema = metadata["input_schema"]
    if ([entry["name"] for entry in schema] != list(PREDICTOR_COLUMNS)
            or {entry["name"]: entry["training_dtype"] for entry in schema} != _DTYPES):
        raise ArtifactError("O esquema de entrada dos metadados é incompatível.")
    domains = {entry["name"]: entry["recognized_values"] for entry in schema}
    if (any(domains[name] != [0, 1] for name in QUESTION_COLUMNS)
            or domains["Age"] is not None
            or domains["jaundice"] != list(_JAUNDICE_VALUES)):
        raise ArtifactError("Os domínios de entrada dos metadados são incompatíveis.")

    if not isinstance(pipeline, Pipeline) or len(pipeline.steps) != 2:
        raise ArtifactError("O artefato deve conter um pipeline de duas etapas.")
    preprocessor, classifier = (step for _, step in pipeline.steps)
    if (not isinstance(preprocessor, ColumnTransformer)
            or not isinstance(classifier, RandomForestClassifier)
            or type(classifier).__name__ != metadata["estimator"]):
        raise ArtifactError("O pré-processador ou o classificador é incompatível.")
    if tuple(pipeline.feature_names_in_) != PREDICTOR_COLUMNS:
        raise ArtifactError("A ordem dos atributos do pipeline é incompatível.")
    if (list(pipeline.classes_) != list(_CLASS_MAPPING.values())
            or list(classifier.classes_) != list(pipeline.classes_)):
        raise ArtifactError("As classes do pipeline são incompatíveis com os metadados.")
    if classifier.get_params() != metadata["estimator_parameters"]:
        raise ArtifactError("Os parâmetros do classificador divergem dos metadados.")

    gender_encoder = preprocessor.named_transformers_["gender"]
    ethnicity_encoder = preprocessor.named_transformers_["ethnicity"].steps[-1][1]
    for name, encoder in (("gender", gender_encoder), ("ethnicity", ethnicity_encoder)):
        if (not isinstance(encoder, OneHotEncoder) or len(encoder.categories_) != 1
                or encoder.categories_[0].tolist() != domains[name]):
            raise ArtifactError(f"As categorias aprendidas de {name} divergem dos metadados.")
    if "unknown" not in domains["ethnicity"]:
        raise ArtifactError("O domínio de ethnicity deve incluir a categoria unknown.")
    return ScreeningModel(pipeline, tuple(domains["gender"]), tuple(domains["ethnicity"]))


def load_model() -> ScreeningModel:
    """Carregue o pipeline aprovado a partir da raiz do projeto."""
    metadata_bytes = _read_verified(_METADATA_FILE)
    pipeline_bytes = _read_verified(_PIPELINE_FILE)
    try:
        metadata = json.loads(metadata_bytes)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ArtifactError("Não foi possível interpretar model_metadata.json.") from exc
    try:
        pipeline = joblib.load(BytesIO(pipeline_bytes))
    except Exception as exc:
        raise ArtifactError(
            "Não foi possível carregar o pipeline. Verifique as versões do ambiente."
        ) from exc
    try:
        return _validate_compatibility(pipeline, metadata)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ArtifactError("O pipeline ou os metadados têm uma estrutura incompatível.") from exc


def validate_input(values: Mapping[str, object], model: ScreeningModel) -> pd.DataFrame:
    """Valide os 14 atributos e monte uma linha com a ordem e tipos do treino."""
    if not isinstance(values, Mapping):
        raise ValueError("Informe os atributos como pares de nome e valor.")
    expected = set(PREDICTOR_COLUMNS)
    missing = [name for name in PREDICTOR_COLUMNS if name not in values]
    if missing:
        raise ValueError(f"Atributos obrigatórios ausentes: {', '.join(missing)}.")
    if set(values) - expected:
        raise ValueError("Informe apenas os 14 atributos originais do modelo.")

    for name in QUESTION_COLUMNS:
        value = values[name]
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                or value not in (0, 1)):
            raise ValueError(f"{name} deve ser um escore inteiro 0 ou 1.")

    age = values["Age"]
    if isinstance(age, (bool, np.bool_)) or not isinstance(age, Integral) or not 1 <= age <= 64:
        raise ValueError("Age deve ser uma idade inteira entre 1 e 64 anos.")

    domains = {
        "gender": model.gender_values,
        "ethnicity": model.ethnicity_values,
        "jaundice": _JAUNDICE_VALUES,
    }
    for name, allowed in domains.items():
        value = values[name]
        if not isinstance(value, str) or value not in allowed:
            raise ValueError(f"{name} deve ser uma das categorias reconhecidas: {', '.join(allowed)}.")

    return pd.DataFrame([dict(values)], columns=PREDICTOR_COLUMNS).astype(_DTYPES)


def predict(model: ScreeningModel, values: Mapping[str, object]) -> ScreeningPrediction:
    """Valide uma entrada e retorne a classe e as probabilidades do pipeline."""
    frame = validate_input(values, model)
    try:
        classes = list(model.pipeline.classes_)
        predicted = np.asarray(model.pipeline.predict(frame))
        probabilities = np.asarray(model.pipeline.predict_proba(frame))
    except Exception:
        raise InferenceError("O pipeline não conseguiu processar a entrada validada.") from None

    if classes != list(_CLASS_MAPPING.values()):
        raise InferenceError("O pipeline retornou uma ordem de classes incompatível.")
    if (predicted.shape != (1,) or predicted.dtype.kind not in "iu"
            or predicted[0] not in classes):
        raise InferenceError("O pipeline retornou uma classe prevista inválida.")
    if (probabilities.shape != (1, len(classes)) or probabilities.dtype.kind not in "fiu"
            or not np.isfinite(probabilities).all()
            or not ((0 <= probabilities) & (probabilities <= 1)).all()
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise InferenceError("O pipeline retornou probabilidades inválidas.")

    labels = {code: label for label, code in _CLASS_MAPPING.items()}
    return ScreeningPrediction(
        predicted_class=labels[predicted[0]],
        probability_no=float(probabilities[0, classes.index(_CLASS_MAPPING["NO"])]),
        probability_yes=float(probabilities[0, classes.index(_CLASS_MAPPING["YES"])]),
    )
