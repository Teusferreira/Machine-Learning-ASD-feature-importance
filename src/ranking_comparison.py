"""Comparações descritivas dos rankings de importância já salvos."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .feature_importance import AGE_GROUPS, ALL, MODEL_NAMES, summarize_importance
from .preprocessing import PREDICTOR_COLUMNS


LOGISTIC, FOREST = MODEL_NAMES
TECHNIQUES = {
    LOGISTIC: ("permutation", "logistic_coefficients", "shap"),
    FOREST: ("permutation", "gini_impurity", "shap"),
}
AGE_TECHNIQUES = ("permutation", "shap")
FOLDS = range(1, 6)
KEYS = ["model", "technique", "scope", "attribute"]


def load_importance(tables):
    """Confira cobertura e coerência entre resultados agregados e por dobra."""
    by_fold = pd.read_csv(tables / "feature_importance_by_fold.csv")
    rankings = pd.read_csv(tables / "feature_importance_rankings.csv")
    by_age = pd.read_csv(tables / "feature_importance_by_age.csv")
    if not np.isfinite(by_fold[["importance", "n_records"]]).all().all():
        raise ValueError("Importâncias ou contagens por dobra não finitas.")
    if not by_fold["n_records"].gt(0).all():
        raise ValueError("Contagens por dobra devem ser positivas.")

    expected = summarize_importance(by_fold).set_index(KEYS).sort_index()
    actual = rankings.set_index(KEYS).sort_index()
    age_summary = by_age.set_index(KEYS).sort_index()
    if not actual.index.is_unique or not age_summary.index.is_unique:
        raise ValueError("As tabelas agregadas de importância contêm chaves duplicadas.")
    pd.testing.assert_frame_equal(
        actual, expected, check_exact=False, rtol=1e-12, atol=1e-15,
    )
    pd.testing.assert_frame_equal(
        age_summary,
        actual.loc[actual.index.get_level_values("scope") != ALL],
    )
    return (
        actual["mean_importance"].unstack("attribute").loc[:, list(PREDICTOR_COLUMNS)],
        by_fold.set_index(["fold", *KEYS])["importance"]
        .unstack("attribute").loc[:, list(PREDICTOR_COLUMNS)],
    )


def ranks(values):
    return values.rank(method="average", ascending=False)


def rho(left, right):
    if not left.index.equals(right.index):
        raise ValueError("Os atributos comparados devem ter a mesma ordem.")
    if left.nunique() < 2 or right.nunique() < 2:
        return np.nan
    value = float(spearmanr(ranks(left), ranks(right)).statistic)
    if not np.isfinite(value) or not -1.000000000001 <= value <= 1.000000000001:
        raise ValueError("Spearman fora do intervalo esperado.")
    return float(np.clip(value, -1, 1))


def agreement(value):
    if pd.isna(value):
        return "undefined"
    if value < 0:
        return "inverse"
    if value < 0.30:
        return "weak"
    if value < 0.70:
        return "moderate"
    return "strong"


def comparison_pairs():
    for model, techniques in TECHNIQUES.items():
        for left, right in combinations(techniques, 2):
            yield "within_model", (model, left, ALL), (model, right, ALL)
    for technique in AGE_TECHNIQUES:
        yield "between_models", (LOGISTIC, technique, ALL), (FOREST, technique, ALL)
    for model in TECHNIQUES:
        for technique in AGE_TECHNIQUES:
            for left, right in combinations(AGE_GROUPS, 2):
                yield "between_ages", (model, technique, left), (model, technique, right)


def compare(aggregated, by_fold):
    summaries, fold_rows, differences = [], [], []
    for comparison, left, right in comparison_pairs():
        keys = dict(zip(
            ("model_left", "technique_left", "scope_left",
             "model_right", "technique_right", "scope_right"),
            (*left, *right),
        ))
        keys["comparison"] = comparison
        values = []
        for fold in FOLDS:
            value = rho(by_fold.loc[(fold, *left)], by_fold.loc[(fold, *right)])
            values.append(value)
            fold_rows.append({**keys, "fold": fold, "rho": value,
                              "agreement": agreement(value)})
        series = pd.Series(values)
        value = rho(aggregated.loc[left], aggregated.loc[right])
        summaries.append({
            **keys, "rho_aggregated": value, "agreement": agreement(value),
            "rho_fold_mean": series.mean(), "rho_fold_std": series.std(ddof=1),
            "n_defined_folds": series.count(), "n_undefined_folds": series.isna().sum(),
        })

        if comparison == "between_ages":
            left_fold = by_fold.xs(left, level=["model", "technique", "scope"])
            right_fold = by_fold.xs(right, level=["model", "technique", "scope"])
            delta = left_fold - right_fold
            left_values = aggregated.loc[left]
            right_values = aggregated.loc[right]
            left_rank, right_rank = ranks(left_values), ranks(right_values)
            differences.append(pd.DataFrame({
                **keys, "attribute": list(PREDICTOR_COLUMNS),
                "rank_left": left_rank, "rank_right": right_rank,
                "rank_delta": left_rank - right_rank,
                "importance_left": left_values, "importance_right": right_values,
                "importance_delta": left_values - right_values,
                "importance_left_fold_std": left_fold.std(ddof=1),
                "importance_right_fold_std": right_fold.std(ddof=1),
                "importance_delta_fold_mean": delta.mean(),
                "importance_delta_fold_std": delta.std(ddof=1),
                "n_folds": len(delta),
            }))
    return pd.DataFrame(summaries), pd.DataFrame(fold_rows), pd.concat(
        differences, ignore_index=True,
    )


def correlation_matrix(vectors):
    """Confira a matriz, incluindo diagonais indefinidas de rankings constantes."""
    matrix = np.array([[rho(left, right) for right in vectors] for left in vectors])
    diagonal = [np.nan if vector.nunique() < 2 else 1 for vector in vectors]
    np.testing.assert_allclose(matrix, matrix.T, equal_nan=True)
    np.testing.assert_allclose(np.diag(matrix), diagonal, equal_nan=True)
    finite = matrix[np.isfinite(matrix)]
    if ((finite < -1) | (finite > 1)).any():
        raise ValueError("Matriz de Spearman fora do intervalo [-1, 1].")
    return matrix
