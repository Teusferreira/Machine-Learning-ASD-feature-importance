"""Rotinas da auditoria complementar no conjunto de desenvolvimento."""

import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .preprocessing import PREDICTOR_COLUMNS, QUESTION_COLUMNS, encode_jaundice, normalize_ethnicity


MODELS = ("logistic_optimized", "forest_optimized")
METRICS = ("f1", "accuracy", "recall", "specificity", "roc_auc")
SEEDS = tuple(range(42, 52))
DEMOGRAPHICS = ("Age", "gender", "ethnicity", "jaundice")
PROB_ATOL, PROB_RTOL = 1e-10, 1e-8
METRIC_ATOL = 1e-10


@contextmanager
def diagnostics(rows, **context):
    """Registre avisos e propague erros após registrar seu contexto."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
        except Exception as error:
            rows.append({**context, "level": "error", "category": type(error).__name__,
                         "message": str(error)})
            raise
        finally:
            rows.extend({**context, "level": "warning", "category": w.category.__name__,
                         "message": str(w.message)} for w in caught)


def new_model(name, columns, parameters):
    """Reconstrua o pipeline a partir da lista explícita de preditores."""
    classifier = (
        LogisticRegression(solver="lbfgs", max_iter=2000, random_state=42)
        if name == MODELS[0] else RandomForestClassifier(random_state=42)
    )
    names = {
        MODELS[0]: {"classifier__C", "classifier__class_weight"},
        MODELS[1]: {"classifier__class_weight", "classifier__max_depth",
                    "classifier__min_samples_leaf", "classifier__n_estimators"},
    }
    if set(parameters) != names[name]:
        raise ValueError(f"Hiperparâmetros incompatíveis com {name}.")
    classifier.set_params(**{key.split("__", 1)[1]: value for key, value in parameters.items()})
    score_columns = [c for c in (*QUESTION_COLUMNS, "question_sum") if c in columns]
    transformers = []
    if score_columns:
        transformers.append(("questions", "passthrough", score_columns))
    if "Age" in columns:
        transformers.extend([
            ("age", StandardScaler() if name == MODELS[0] else "passthrough", ["Age"]),
            ("gender", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["gender"]),
            ("ethnicity", make_pipeline(
                FunctionTransformer(normalize_ethnicity, feature_names_out="one-to-one"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ), ["ethnicity"]),
            ("jaundice", FunctionTransformer(encode_jaundice, feature_names_out="one-to-one"),
             ["jaundice"]),
        ])
    preprocessor = ColumnTransformer(transformers).set_output(transform="pandas")
    return make_pipeline(preprocessor, classifier)


def prediction_rows(X_valid, y, age, fold, labels, scores, **context):
    ids = X_valid.index
    return pd.DataFrame({
        **context, "record_id": ids, "fold": fold, "age_group": age.loc[ids].to_numpy(),
        "y_true": y.loc[ids].to_numpy(), "y_pred": labels, "score": scores,
    })


def run_oof(X, y, age, cv, parameters, log, *, scenario, seeds=(None,)):
    results = []
    for seed in seeds:
        for name in MODELS:
            for fold, (train, valid) in enumerate(cv, start=1):
                X_train, X_valid = X.iloc[train], X.iloc[valid]
                y_train = y.loc[X_train.index]
                if scenario == "deduplicated_training":
                    keep = ~X_train.assign(label=y_train).duplicated()
                    X_train, y_train = X_train.loc[keep], y_train.loc[keep]
                if seed is not None:
                    rng = np.random.default_rng([seed, fold])
                    y_train = pd.Series(rng.permutation(y_train.to_numpy()), index=y_train.index)
                context = {"scenario": scenario, "approach": name, "fold": fold, "seed": seed}
                with diagnostics(log, **context):
                    model = new_model(name, X.columns, parameters[name])
                    model.fit(X_train, y_train)
                    positive = np.flatnonzero(model.classes_ == 1).item()
                    proba = model.predict_proba(X_valid)[:, positive]
                    results.append(prediction_rows(
                        X_valid, y, age, fold, model.predict(X_valid), proba,
                        scenario=scenario, approach=name, seed=seed, n_train=len(X_train),
                    ))
    oof = pd.concat(results, ignore_index=True)
    for _, block in oof.groupby(["approach", "seed"], dropna=False):
        ids = pd.Index(block["record_id"])
        if not ids.is_unique or set(ids) != set(X.index):
            raise ValueError("Cobertura OOF inválida na auditoria.")
    if not oof["score"].between(0, 1).all() or not oof["y_pred"].isin([0, 1]).all():
        raise ValueError("Probabilidades ou classes OOF inválidas.")
    return oof


def score_metrics(block):
    y, pred, score = (block[c] for c in ("y_true", "y_pred", "score"))
    weight = block.get("weight")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1], sample_weight=weight).ravel()

    def ratio(a, b):
        return a / b if b else np.nan

    return {
        "n": len(block), "weight_sum": float(weight.sum()) if weight is not None else len(block),
        "f1": ratio(2 * tp, 2 * tp + fp + fn), "accuracy": ratio(tp + tn, tp + tn + fp + fn),
        "recall": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
        "roc_auc": roc_auc_score(y, score, sample_weight=weight) if y.nunique() == 2 else np.nan,
        "precision": ratio(tp, tp + fp), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def metric_table(oof, keys):
    return pd.DataFrame([
        {**dict(zip(keys, group, strict=True)), **score_metrics(block)}
        for group, block in oof.groupby(list(keys), dropna=False)
    ])


def compare_reference(oof, reference):
    keys = ["approach", "record_id"]
    pairs = oof.merge(reference, on=keys, suffixes=("_new", "_saved"),
                      how="outer", validate="one_to_one", indicator=True)
    for column in ("fold", "age_group", "y_true"):
        if not pairs[f"{column}_new"].eq(pairs[f"{column}_saved"]).all():
            raise ValueError(f"Referência OOF incompatível em {column}.")
    if not pairs["_merge"].eq("both").all():
        raise ValueError("Cobertura da referência OOF incompatível.")
    pairs["label_equal"] = pairs["y_pred_new"].eq(pairs["y_pred_saved"])
    pairs["abs_score_delta"] = (pairs["score_new"] - pairs["score_saved"]).abs()
    pairs["score_within_tolerance"] = np.isclose(
        pairs["score_new"], pairs["score_saved"], atol=PROB_ATOL, rtol=PROB_RTOL,
    )
    summaries = []
    for level in [("approach",), ("approach", "fold")]:
        saved = metric_table(reference, level)
        new = metric_table(oof, level)
        comparison = new.merge(saved, on=list(level), suffixes=("_new", "_saved"))
        comparison["scope"] = "fold" if "fold" in level else "pooled"
        for metric in (*METRICS, "precision", "tn", "fp", "fn", "tp"):
            delta = comparison[f"{metric}_new"] - comparison[f"{metric}_saved"]
            comparison[f"{metric}_delta"] = delta
            comparison[f"{metric}_within_tolerance"] = delta.abs().le(METRIC_ATOL)
        summaries.append(comparison)
    return pairs, pd.concat(summaries, ignore_index=True)


def age_baseline(X, y, age, cv):
    scores = X.loc[:, list(QUESTION_COLUMNS)].sum(axis=1)
    predictions, thresholds = [], []
    for fold, (train, valid) in enumerate(cv, start=1):
        train_ids, valid_ids = X.index[train], X.index[valid]
        for group in age.unique():
            train_group = train_ids[age.loc[train_ids].eq(group).to_numpy()]
            valid_group = valid_ids[age.loc[valid_ids].eq(group).to_numpy()]
            if len(train_group) == 0 or len(valid_group) == 0:
                raise ValueError(f"Faixa {group} ausente no treino ou na validação da dobra {fold}.")
            training_f1 = [
                f1_score(y.loc[train_group], scores.loc[train_group].ge(t), zero_division=0)
                for t in range(12)
            ]
            threshold = int(np.argmax(training_f1))
            margin = scores.loc[valid_group] - threshold
            predictions.append(prediction_rows(
                X.loc[valid_group], y, age, fold, margin.ge(0).astype(int).to_numpy(),
                margin.to_numpy(), approach="age_threshold", threshold=threshold,
            ))
            thresholds.append({"fold": fold, "age_group": group, "threshold": threshold,
                               "train_f1": training_f1[threshold], "n_train": len(train_group),
                               "n_validation": len(valid_group)})
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(thresholds)


def nearest_profiles(X, cv):
    """Conte diferenças por atributo original, com ausências no mesmo nível."""
    encoded = np.column_stack([pd.factorize(X[c])[0] for c in PREDICTOR_COLUMNS])
    rows = []
    for fold, (train, valid) in enumerate(cv, start=1):
        distance = cdist(encoded[valid], encoded[train], metric="hamming")
        nearest = np.rint(distance.min(axis=1) * len(PREDICTOR_COLUMNS)).astype(int)
        if (nearest == 0).any():
            raise ValueError(f"Perfil original idêntico no treino e na validação da dobra {fold}.")
        rows.append(pd.DataFrame({"record_id": X.index[valid], "fold": fold,
                                  "hamming_distance": nearest}))
    return pd.concat(rows, ignore_index=True)
