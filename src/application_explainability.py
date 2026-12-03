"""Explicações individuais de P(YES) para o modelo acadêmico de triagem."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from .application import ScreeningModel, validate_input
from .feature_importance import aggregate_shap, original_column_mapping
from .model_evaluation import RANDOM_STATE, load_development


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_BACKGROUND_SIZE = 100
_TRANSFORMED_FEATURE_COUNT = 27
_YES_CLASS = 1
_RTOL = 1e-5
_ATOL = 1e-6


class ExplainabilityError(RuntimeError):
    """Indica falha na preparação ou na verificação de uma explicação SHAP."""


@dataclass(frozen=True)
class ShapContribution:
    """Contribuição assinada de um atributo original, em unidades de P(YES)."""

    attribute: str
    value: float


@dataclass(frozen=True)
class IndividualExplanation:
    """Valor de referência, P(YES) do pipeline e contribuições para visualização."""

    base_value: float
    probability_yes: float
    contributions: tuple[ShapContribution, ...]


def _select_background() -> pd.DataFrame:
    """Amostre 100 preditores de desenvolvimento, sem reposição e com semente 42.

    O carregador experimental confere o manifesto aprovado, a procedência dos
    CSVs e a separação dos grupos. Apenas a partição de desenvolvimento que ele
    retorna pode fornecer linhas para a amostra. Os identificadores são removidos.
    """
    try:
        development, _, _, _ = load_development(_PROJECT_ROOT)
        return development.sample(
            n=_BACKGROUND_SIZE, replace=False, random_state=RANDOM_STATE,
        ).reset_index(drop=True)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ExplainabilityError(
            "Não foi possível preparar a amostra de referência. "
            "Confira os arquivos da partição oficial de desenvolvimento."
        ) from exc


class ScreeningExplainer:
    """Prepare uma vez o TreeExplainer de um modelo carregado por load_model()."""

    def __init__(self, model: ScreeningModel) -> None:
        """Use o pré-processador ajustado para preparar a referência do SHAP."""
        self._model = model
        try:
            self._preprocessor = model.pipeline.named_steps["columntransformer"]
            classifier = model.pipeline.named_steps["randomforestclassifier"]
            classes = list(model.pipeline.classes_)
            classifier_classes = list(classifier.classes_)
        except (AttributeError, KeyError, TypeError) as exc:
            raise ExplainabilityError("O pipeline carregado tem estrutura incompatível com o SHAP.") from exc
        if len(classes) != 2 or classes != classifier_classes or classes.count(_YES_CLASS) != 1:
            raise ExplainabilityError("Não foi possível identificar a classe YES no modelo.")
        self._yes_index = classes.index(_YES_CLASS)
        self._class_count = len(classes)

        background = _select_background()
        try:
            transformed = self._preprocessor.transform(background)
            if transformed.shape != (_BACKGROUND_SIZE, _TRANSFORMED_FEATURE_COUNT):
                raise ExplainabilityError("A referência SHAP deve ter 100 linhas e 27 colunas.")

            # O mapeador experimental espera o ColumnTransformer na etapa preprocessing.
            adapter = Pipeline([("preprocessing", self._preprocessor)])
            self._mapping = original_column_mapping(adapter, transformed)
            masker = shap.maskers.Independent(transformed, max_samples=_BACKGROUND_SIZE)
            self._explainer = shap.TreeExplainer(
                classifier, data=masker, feature_perturbation="interventional",
                model_output="probability",
            )
            base_values = np.asarray(self._explainer.expected_value, dtype=float)
        except ExplainabilityError:
            raise
        except Exception as exc:
            raise ExplainabilityError("Não foi possível preparar o explicador SHAP do modelo.") from exc

        if base_values.shape != (self._class_count,) or not np.isfinite(base_values).all():
            raise ExplainabilityError("O SHAP retornou valores de referência incompatíveis.")
        self._base_value = float(base_values[self._yes_index])

    def explain(self, values: Mapping[str, object]) -> IndividualExplanation:
        """Explique uma entrada validada e retorne os atributos por magnitude absoluta.

        A validação da entrada usa as mesmas regras de application.predict. O
        DataFrame validado alimenta tanto o pipeline quanto a transformação usada
        pelo SHAP. A entrada permanece local a esta chamada.
        """
        frame = validate_input(values, self._model)
        try:
            transformed = self._preprocessor.transform(frame)
            if list(transformed.columns) != self._mapping["transformed_feature"].tolist():
                raise ExplainabilityError("As colunas transformadas divergem da referência SHAP.")
            probabilities = np.asarray(self._model.pipeline.predict_proba(frame), dtype=float)
            shap_values = np.asarray(self._explainer.shap_values(transformed), dtype=float)
        except ExplainabilityError:
            raise
        except Exception:
            raise ExplainabilityError("Não foi possível calcular a explicação para esta entrada.") from None

        if (probabilities.shape != (1, self._class_count)
                or not np.isfinite(probabilities).all()
                or not ((0 <= probabilities) & (probabilities <= 1)).all()):
            raise ExplainabilityError("O pipeline retornou probabilidades incompatíveis com a explicação.")
        if (shap_values.shape != (1, _TRANSFORMED_FEATURE_COUNT, self._class_count)
                or not np.isfinite(shap_values).all()):
            raise ExplainabilityError("O SHAP retornou contribuições com formato ou valores inválidos.")

        probability_yes = float(probabilities[0, self._yes_index])
        positive_values = shap_values[:, :, self._yes_index]
        try:
            aggregated = aggregate_shap(positive_values, self._mapping, frame.index).iloc[0]
        except AssertionError:
            raise ExplainabilityError("A agregação SHAP não preservou a soma das contribuições.") from None

        reconstructed = self._base_value + np.array([positive_values.sum(), aggregated.sum()])
        if not np.allclose(reconstructed, probability_yes, rtol=_RTOL, atol=_ATOL):
            raise ExplainabilityError("As contribuições SHAP não reconstituíram a probabilidade de YES.")

        ordered = aggregated.sort_values(key=lambda values: values.abs(), ascending=False, kind="stable")
        return IndividualExplanation(
            base_value=self._base_value,
            probability_yes=probability_yes,
            contributions=tuple(ShapContribution(name, float(value)) for name, value in ordered.items()),
        )
