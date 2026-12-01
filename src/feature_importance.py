"""Importância dos atributos nos modelos globais das cinco dobras aprovadas."""

from contextlib import contextmanager
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from .model_evaluation import F1_YES, RANDOM_STATE, warning_rows
from .preprocessing import PREDICTOR_COLUMNS

ALL = "all"
AGE_GROUPS = ("child", "adolescent", "adult")
MODEL_NAMES = ("logistic_optimized", "forest_optimized")
N_REPEATS = 30


@contextmanager
def measure(times, diagnostics, *, model, fold, phase, scope=ALL):
    """Registra duração, avisos e erros, inclusive quando a etapa falha."""
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
        except Exception as error:
            diagnostics.append({
                "approach": model, "fold": fold, "phase": phase, "scope": scope,
                "category": type(error).__name__, "message": str(error), "count": 1,
            })
            raise
        finally:
            times.append({
                "model": model, "fold": fold, "phase": phase, "scope": scope,
                "elapsed_seconds": perf_counter() - start,
            })
            diagnostics.extend(
                {**row, "scope": scope} for row in warning_rows(caught, model, phase, fold)
            )


def original_column_mapping(preprocessor, transformed):
    """Mapeia blocos pelo ColumnTransformer, sem interpretar nomes de categorias."""
    columns = preprocessor.named_steps["preprocessing"]
    feature_names = list(preprocessor.get_feature_names_out())
    if feature_names != list(transformed.columns) or len(set(feature_names)) != len(feature_names):
        raise ValueError("Colunas transformadas inconsistentes com o pipeline.")
    original = [None] * len(feature_names)
    for name, _, inputs in columns.transformers_:
        positions = range(*columns.output_indices_[name].indices(len(feature_names)))
        if not positions:
            continue
        if len(inputs) == 1:
            attributes = [inputs[0]] * len(positions)
        elif len(inputs) == len(positions):
            attributes = list(inputs)
        else:
            raise ValueError(f"Não foi possível identificar as colunas originais do bloco {name}.")
        for position, attribute in zip(positions, attributes):
            original[position] = attribute
    if set(original) != set(PREDICTOR_COLUMNS):
        raise ValueError("O mapeamento deve cobrir os 14 atributos originais.")
    return pd.DataFrame({"transformed_feature": feature_names, "attribute": original})


def attribute_rows(values, *, model, fold, technique, scope, n, repeat_std=None):
    values = np.asarray(values, dtype=float)
    if values.shape != (len(PREDICTOR_COLUMNS),) or not np.isfinite(values).all():
        raise ValueError(f"Importâncias inválidas para {model}, dobra {fold}, {technique}.")
    table = pd.DataFrame({
        "model": model, "fold": fold, "technique": technique, "scope": scope,
        "attribute": PREDICTOR_COLUMNS, "n_records": n, "importance": values,
    })
    if repeat_std is not None:
        if not np.isfinite(repeat_std).all():
            raise ValueError("Desvios das permutações inválidos.")
        table["repeat_std"] = repeat_std
    return table


def permute_validation(pipeline, X, y):
    """Calcula a queda de F1 permutando colunas brutas no pipeline completo."""
    if set(y) != {0, 1}:
        raise ValueError("O recorte de validação deve conter as duas classes.")
    output = permutation_importance(
        pipeline, X, y, scoring=F1_YES, n_repeats=N_REPEATS,
        random_state=RANDOM_STATE, n_jobs=1,
    )
    if not np.isfinite(output.importances).all():
        raise ValueError("Uma repetição da permutação produziu valor não finito.")
    return output.importances_mean, output.importances_std


def fitted_attribute_values(classifier, mapping, *, is_logistic):
    """Preserva os valores das colunas e agrega conforme a técnica."""
    if list(classifier.classes_) != [0, 1]:
        raise ValueError("A orientação esperada da classe positiva é YES = 1.")
    if is_logistic:
        coefficients = np.asarray(classifier.coef_)
        if coefficients.shape != (1, len(mapping)):
            raise ValueError("Dimensão inesperada dos coeficientes binários.")
        values = coefficients[0]
        aggregate = np.linalg.norm
        technique = "logistic_coefficients"
    else:
        if classifier.criterion != "gini":
            raise ValueError("A importância por impureza requer critério Gini.")
        values = np.asarray(classifier.feature_importances_)
        aggregate = np.sum
        technique = "gini_impurity"

    if values.shape != (len(mapping),) or not np.isfinite(values).all():
        raise ValueError("Valores inválidos nas colunas transformadas.")
    detail = mapping.assign(value=values)
    totals = detail.groupby("attribute")["value"].agg(aggregate).reindex(PREDICTOR_COLUMNS)
    if not is_logistic:
        np.testing.assert_allclose(totals.sum(), 1.0, rtol=1e-8, atol=1e-10)
    return technique, detail, totals.to_numpy()


def shap_positive_output(classifier, background, validation, *, is_logistic):
    """Retorna contribuições, base, saída prevista, escala e erro aditivo máximo."""
    n_rows, n_features = validation.shape
    if list(classifier.classes_) != [0, 1]:
        raise ValueError("Ordem de classes incompatível com a orientação SHAP de YES.")
    positive = 1
    masker = shap.maskers.Independent(background, max_samples=len(background))
    if is_logistic:
        explainer = shap.LinearExplainer(classifier, masker)
        values = np.asarray(explainer.shap_values(validation))
        base = np.asarray(explainer.expected_value).reshape(-1)
        if base.size != 1:
            raise ValueError(f"Base SHAP linear inesperada: {base.shape}.")
        output = classifier.decision_function(validation)
        scale = "yes_log_odds"
    else:
        explainer = shap.TreeExplainer(
            classifier, data=masker, feature_perturbation="interventional", model_output="raw"
        )
        raw = explainer.shap_values(validation, check_additivity=True)
        base = np.asarray(explainer.expected_value).reshape(-1)
        if base.size != 2:
            raise ValueError(f"Base SHAP do Random Forest inesperada: {base.shape}.")
        if isinstance(raw, list) and len(raw) == 2:
            values = np.asarray(raw[positive])
        elif np.shape(raw) == (n_rows, n_features, 2):
            values = np.asarray(raw)[:, :, positive]
        else:
            raise ValueError(f"Formato SHAP do Random Forest inesperado: {np.shape(raw)}.")
        base = base[[positive]]
        output = classifier.predict_proba(validation)[:, positive]
        scale = "yes_probability"

    if values.shape != (n_rows, n_features) or np.shape(output) != (n_rows,):
        raise ValueError(f"Dimensões SHAP incompatíveis: {values.shape}, {np.shape(output)}.")
    if not all(np.isfinite(item).all() for item in (values, base, output)):
        raise ValueError("SHAP produziu valores não finitos.")
    reconstruction = base[0] + values.sum(axis=1)
    np.testing.assert_allclose(reconstruction, output, rtol=1e-5, atol=1e-6)
    error = float(np.max(np.abs(reconstruction - output)))
    return values, float(base[0]), output, scale, error


def aggregate_shap(values, mapping, index):
    """Soma as contribuições com sinal dentro de cada atributo e registro."""
    original = mapping["attribute"].to_numpy()
    aggregated = pd.DataFrame({
        attribute: values[:, original == attribute].sum(axis=1)
        for attribute in PREDICTOR_COLUMNS
    }, index=index)
    np.testing.assert_allclose(aggregated.sum(axis=1), values.sum(axis=1), atol=1e-10)
    return aggregated


def summarize_importance(by_fold):
    """Calcula média e desvio amostral das importâncias das cinco dobras."""
    keys = ["model", "technique", "scope"]
    combinations = {
        (model, technique, scope)
        for model in MODEL_NAMES
        for technique in ("permutation", "shap")
        for scope in (ALL, *AGE_GROUPS)
    } | {
        (MODEL_NAMES[0], "logistic_coefficients", ALL),
        (MODEL_NAMES[1], "gini_impurity", ALL),
    }
    if set(by_fold[keys].itertuples(index=False, name=None)) != combinations:
        raise ValueError("Faltam técnicas, modelos ou recortes esperados.")
    for _, block in by_fold.groupby(keys):
        actual = set(block[["fold", "attribute"]].itertuples(index=False, name=None))
        expected = {(fold, attr) for fold in range(1, 6) for attr in PREDICTOR_COLUMNS}
        if actual != expected or len(block) != len(expected):
            raise ValueError("Importâncias por dobra incompletas ou duplicadas.")

    summary = (by_fold.groupby(keys + ["attribute"], as_index=False)
               .agg(mean_importance=("importance", "mean"),
                    std_importance=("importance", "std"),
                    n_folds=("importance", "size"),
                    min_records_per_fold=("n_records", "min"),
                    max_records_per_fold=("n_records", "max")))
    summary = summary.sort_values(
        keys + ["mean_importance", "attribute"], ascending=[True, True, True, False, True]
    )
    summary["rank"] = summary.groupby(keys).cumcount() + 1
    if not np.isfinite(summary[["mean_importance", "std_importance"]].to_numpy()).all():
        raise ValueError("Resumo de importância contém valores não finitos.")
    return summary
