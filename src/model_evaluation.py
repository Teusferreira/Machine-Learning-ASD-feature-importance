"""Carregamento das divisões aprovadas e avaliação no desenvolvimento."""

from io import BytesIO
import json
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score, make_scorer, roc_auc_score
from sklearn.model_selection import GridSearchCV

from .hashing import sha256_digest
from .preprocessing import PREDICTOR_COLUMNS, QUESTION_COLUMNS, normalize_ethnicity


RANDOM_STATE = 42
F1_YES = make_scorer(f1_score, pos_label=1, zero_division=0)
METRICS = ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc")
# SHA-256 normalizado do manifesto aprovado, registrado nas etapas 12 e 16.
APPROVED_MANIFEST_SHA256 = "fac2ea8f5e06c89d0f162883716e95ab9eac92624d8f07886eb5839f175db3f3"
SOURCES = (
    ("Child_ASD_Combined.csv", "child", 2514),
    ("Adolescent_ASD_Combined.csv", "adolescent", 818),
    ("Adult_ASD_Combined.csv", "adult", 736),
)


def load_development(project_root):
    """Verifica os arquivos da etapa 5 e retorna apenas os dados de desenvolvimento."""
    processed = project_root / "data" / "processed"
    metadata = json.loads(
        (processed / "experimental_partitions_metadata.json").read_text(encoding="utf-8")
    )
    expected_settings = {
        "group_columns": list(PREDICTOR_COLUMNS),
        "splitter": "StratifiedGroupKFold",
        "n_splits": 5,
        "shuffle": True,
        "random_state": RANDOM_STATE,
    }
    if any(metadata.get(key) != value for key, value in expected_settings.items()):
        raise ValueError("Metadados incompatíveis com o protocolo experimental.")
    for phase in ("initial_stratification", "cv_stratification"):
        if metadata[phase]["mode"] not in {"class_age", "class_only"}:
            raise ValueError(f"Modo de estratificação inválido: {phase}.")

    manifest_path = processed / "experimental_partitions.csv"
    manifest_bytes = manifest_path.read_bytes()
    manifest = pd.read_csv(
        BytesIO(manifest_bytes),
        dtype={"record_id": "int64", "group_id": "int64", "validation_fold": "Int8"},
    )
    expected_columns = ["record_id", "group_id", "partition", "validation_fold"]
    if (
        list(manifest.columns) != expected_columns
        or not np.array_equal(manifest["record_id"], np.arange(4068))
        or manifest["group_id"].lt(0).any()
        or not manifest["partition"].isin(["development", "test"]).all()
    ):
        raise ValueError("Estrutura, índices ou grupos inválidos no CSV de partições.")
    development = manifest.loc[manifest["partition"].eq("development")].set_index("record_id")
    test = manifest.loc[manifest["partition"].eq("test")]
    if (
        len(development) != 3254
        or len(test) != 814
        or test["validation_fold"].notna().any()
        or not development["validation_fold"].isin(range(1, 6)).all()
        or set(development["group_id"]).intersection(test["group_id"])
        or development.groupby("group_id")["validation_fold"].nunique().gt(1).any()
    ):
        raise ValueError("Partições com grupos compartilhados ou dobras incompatíveis.")

    actual_hash = sha256_digest(manifest_bytes, text=True)
    if actual_hash != APPROVED_MANIFEST_SHA256:
        raise ValueError(
            f"SHA-256 normalizado divergente no manifesto {manifest_path.name}. "
            f"Esperado: {APPROVED_MANIFEST_SHA256}. Encontrado: {actual_hash}."
        )

    source_files = metadata["sources"]
    if [source["file"] for source in source_files] != [name for name, _, _ in SOURCES]:
        raise ValueError("Ordem dos CSVs incompatível com a consolidação original.")

    frames = []
    offset = 0
    for (filename, age_group, expected_rows), source in zip(SOURCES, source_files):
        raw_bytes = (project_root / "data" / "raw" / filename).read_bytes()
        if sha256_digest(raw_bytes, text=True) != source["sha256"]:
            raise ValueError(f"Hash divergente no CSV original: {filename}.")
        frame = pd.read_csv(BytesIO(raw_bytes))
        if len(frame) != expected_rows or set(frame.columns) != {*PREDICTOR_COLUMNS, "ASD_label"}:
            raise ValueError(f"Dimensões ou esquema incompatíveis: {filename}.")
        frame.index = pd.RangeIndex(offset, offset + expected_rows, name="record_id")
        development_ids = frame.index.intersection(development.index)
        frames.append(frame.loc[development_ids].assign(age_group=age_group))
        offset += expected_rows

    data = pd.concat(frames).loc[development.index]
    X = data.loc[:, list(PREDICTOR_COLUMNS)].copy()
    y = data["ASD_label"].map({"NO": 0, "YES": 1})
    if y.isna().any() or set(y) != {0, 1} or not X[list(QUESTION_COLUMNS)].isin([0, 1]).all().all():
        raise ValueError("Domínios inválidos no alvo ou nas questões.")
    y = y.astype("int8")

    keys = X.copy()
    keys["ethnicity"] = normalize_ethnicity(keys[["ethnicity"]])["ethnicity"]
    profiles = keys.groupby(list(PREDICTOR_COLUMNS), sort=False, dropna=False).ngroup()
    pairs = pd.DataFrame({"profile": profiles, "group": development["group_id"]}).drop_duplicates()
    if not pairs["profile"].is_unique or not pairs["group"].is_unique:
        raise ValueError("Grupos persistidos incompatíveis com os perfis de desenvolvimento.")

    cv = []
    fold_numbers = development["validation_fold"].to_numpy(dtype=int)
    for fold in range(1, 6):
        train = np.flatnonzero(fold_numbers != fold)
        validation = np.flatnonzero(fold_numbers == fold)
        if set(y.iloc[train]) != {0, 1} or set(y.iloc[validation]) != {0, 1}:
            raise ValueError(f"A dobra {fold} precisa conter ambas as classes em cada partição.")
        cv.append((train, validation))
    return X, y, data["age_group"], cv


def classification_metrics(y_true, y_pred, score):
    """Calcula métricas binárias e usa NaN quando o denominador é zero."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    def divide(numerator, denominator):
        return numerator / denominator if denominator else np.nan

    auc = roc_auc_score(y_true, score) if np.unique(y_true).size == 2 else np.nan
    return {
        "accuracy": divide(tn + tp, tn + fp + fn + tp),
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "specificity": divide(tn, tn + fp),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "roc_auc": auc,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def warning_rows(caught, approach, phase, fold=None):
    counts = {}
    for warning in caught:
        key = (warning.category.__name__, str(warning.message))
        counts[key] = counts.get(key, 0) + 1
    return [
        {"approach": approach, "phase": phase, "fold": fold,
         "category": category, "message": message, "count": count}
        for (category, message), count in counts.items()
    ]


def run_grid(name, estimator, grid, X, y, cv):
    """Busca por F1 sem reajuste no desenvolvimento completo."""
    search = GridSearchCV(
        estimator, grid, scoring=F1_YES, cv=cv, refit=False,
        n_jobs=1, error_score=np.nan, return_train_score=False,
    )
    started = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            search.fit(X, y)
        except (ValueError, RuntimeError) as error:
            diagnostics = warning_rows(caught, name, "grid")
            diagnostics.append({
                "approach": name, "phase": "grid", "fold": None,
                "category": type(error).__name__, "message": str(error), "count": 1,
            })
            return None, {"approach": name, "elapsed_seconds": perf_counter() - started,
                          "error": str(error)}, diagnostics

    results = pd.DataFrame(search.cv_results_)
    results.insert(0, "candidate", np.arange(1, len(results) + 1))
    scores = results["mean_test_score"].to_numpy()
    valid = np.flatnonzero(np.isfinite(scores))
    summary = {
        "approach": name, "elapsed_seconds": perf_counter() - started,
        "candidates": len(results), "valid_candidates": len(valid),
    }
    if valid.size:
        best = valid[np.argmax(scores[valid])]
        summary.update(
            best_candidate=int(best) + 1,
            best_params=dict(results.at[best, "params"]),
            mean_f1=float(scores[best]),
            std_f1=float(results.at[best, "std_test_score"]),
        )
    else:
        summary["error"] = "Nenhuma configuração produziu F1 válido em todas as dobras."
    return results, summary, warning_rows(caught, name, "grid")


def threshold_for_training(train_scores, y_train):
    """Empates favorecem o menor limiar, pois max mantém o primeiro máximo."""
    return max(
        range(12),
        key=lambda threshold: f1_score(
            y_train, train_scores >= threshold, pos_label=1, zero_division=0
        ),
    )


def evaluate_oof(estimators, X, y, age_group, cv):
    """Prediz cada registro na dobra em que ele pertence à validação."""
    question_scores = X.loc[:, list(QUESTION_COLUMNS)].sum(axis=1).to_numpy()
    predictions = []
    diagnostics = []
    for fold, (train, validation) in enumerate(cv, start=1):
        y_train = y.iloc[train]
        X_validation = X.iloc[validation]
        score = question_scores[validation]
        thresholds = {
            "score_fixed": 7,
            "score_tuned": threshold_for_training(question_scores[train], y_train),
        }

        def record(name, labels, scores, threshold=None):
            predictions.append(pd.DataFrame({
                "record_id": X_validation.index,
                "approach": name,
                "fold": fold,
                "age_group": age_group.iloc[validation].to_numpy(),
                "y_true": y.iloc[validation].to_numpy(),
                "y_pred": labels,
                "score": scores,
                "score_threshold": threshold,
            }))

        for name, threshold in thresholds.items():
            record(name, (score >= threshold).astype(int), score, threshold)

        for name, estimator in estimators.items():
            model = clone(estimator)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(X.iloc[train], y_train)
                labels = model.predict(X_validation)
                positive = np.flatnonzero(model.classes_ == 1).item()
                scores = model.predict_proba(X_validation)[:, positive]
            diagnostics.extend(warning_rows(caught, name, "oof", fold))
            record(name, labels, scores)

    oof = pd.concat(predictions, ignore_index=True)
    expected = len(X) * (len(estimators) + 2)
    if (
        len(oof) != expected
        or oof.duplicated(["approach", "record_id"]).any()
        or not np.isfinite(oof["score"]).all()
        or not oof["y_pred"].isin([0, 1]).all()
    ):
        raise ValueError("Predições OOF incompletas, duplicadas ou inválidas.")
    return oof, diagnostics


def metrics_by(oof, group_columns):
    rows = []
    for keys, group in oof.groupby(group_columns, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rows.append({
            **dict(zip(group_columns, keys)),
            "n": len(group),
            **classification_metrics(group["y_true"], group["y_pred"], group["score"]),
        })
    return pd.DataFrame(rows)
