"""Seleção interna e avaliação de subconjuntos no desenvolvimento."""

import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold

from .model_audit import diagnostics, new_model, prediction_rows, score_metrics
from .model_evaluation import F1_YES, RANDOM_STATE
from .preprocessing import PREDICTOR_COLUMNS, QUESTION_COLUMNS


N_REPEATS = 30
F1_LIMIT = 0.02
TOP_K = (8, 6, 4)
METRICS = ("f1", "accuracy", "precision", "recall", "specificity", "roc_auc")


def subset_pipeline(model, attributes, parameters):
    pipeline = new_model(model, PREDICTOR_COLUMNS, parameters)
    preprocessor = pipeline.steps[0][1]
    transformers = []
    for name, transformer, columns in preprocessor.transformers:
        selected = [column for column in columns if column in attributes]
        if selected:
            transformers.append((name, transformer, selected))
    if {column for _, _, columns in transformers for column in columns} != set(attributes):
        raise ValueError("O pipeline não cobre todos os atributos do subconjunto.")
    preprocessor.set_params(transformers=transformers)
    return pipeline


def inner_split(X_train, y_train, age_train, groups_train, fold, log):
    """Selecione a primeira divisão usando apenas o treino externo."""
    joint = y_train.astype(str).str.cat(age_train.astype(str), sep="|")
    attempts = []
    for mode, strata in (("class_age", joint), ("class_only", y_train)):
        try:
            with diagnostics(log, phase="inner_split", fold=fold, mode=mode):
                splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
                train, valid = next(splitter.split(X_train, strata, groups_train))
        except ValueError as error:
            attempts.append(dict(fold=fold, mode=mode, selected=False, reason=str(error)))
            continue
        missing_train = sorted(set(strata) - set(strata.iloc[train]))
        missing_valid = sorted(set(strata) - set(strata.iloc[valid]))
        selected = not (missing_train or missing_valid)
        attempts.append(dict(
            fold=fold, mode=mode, selected=selected,
            reason="" if selected else f"Estratos ausentes no treino {missing_train} ou validação {missing_valid}.",
            n_train=len(train), n_validation=len(valid),
        ))
        if selected:
            if len(train) == 0 or len(valid) == 0:
                raise ValueError("Lado vazio na divisão interna.")
            if not np.array_equal(np.sort(np.r_[train, valid]), np.arange(len(X_train))):
                raise ValueError("Cobertura inválida na divisão interna.")
            if set(groups_train.iloc[train]) & set(groups_train.iloc[valid]):
                raise ValueError("Grupos compartilhados na divisão interna.")
            return train, valid, mode, attempts
    raise ValueError(f"Primeira divisão interna inviável na dobra {fold}: {attempts}")


def internal_ranking(model, parameters, X_train, y_train, train, valid):
    pipeline = subset_pipeline(model, PREDICTOR_COLUMNS, parameters)
    started = perf_counter()
    pipeline.fit(X_train.iloc[train], y_train.iloc[train])
    fit_seconds = perf_counter() - started
    started = perf_counter()
    importance = permutation_importance(
        pipeline, X_train.iloc[valid], y_train.iloc[valid], scoring=F1_YES,
        n_repeats=N_REPEATS, random_state=RANDOM_STATE, n_jobs=1,
    )
    permutation_seconds = perf_counter() - started
    ranking = pd.DataFrame({
        "attribute": X_train.columns, "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std,
    }).sort_values(["importance_mean", "attribute"], ascending=[False, True])
    if not np.isfinite(ranking[["importance_mean", "importance_std"]]).all().all():
        raise ValueError("Importâncias internas não finitas.")
    return ranking.assign(rank=np.arange(1, len(ranking) + 1)), fit_seconds, permutation_seconds


def feature_sets(ranking):
    scenarios = {
        "all_14": PREDICTOR_COLUMNS,
        "without_ethnicity": tuple(c for c in PREDICTOR_COLUMNS if c != "ethnicity"),
        "questions_only": QUESTION_COLUMNS,
        **{f"top_{k}": tuple(ranking["attribute"].head(k)) for k in TOP_K},
        **{f"drop_{a}": tuple(c for c in PREDICTOR_COLUMNS if c != a) for a in PREDICTOR_COLUMNS},
    }
    expected = [14, 13, 10, *TOP_K, *([13] * 14)]
    if [len(set(columns)) for columns in scenarios.values()] != expected:
        raise ValueError("Quantidade de atributos incompatível com os cenários.")
    return scenarios


def run_ablation(X, y, age, groups, cv, parameters, log):
    oof, rankings, selections, splits, assignments, timings = [], [], [], [], [], []
    for fold, (train, valid) in enumerate(cv, 1):
        if not np.array_equal(np.sort(np.r_[train, valid]), np.arange(len(X))):
            raise ValueError(f"Cobertura inválida na dobra externa {fold}.")
        if set(groups.iloc[train]) & set(groups.iloc[valid]):
            raise ValueError(f"Grupos compartilhados na dobra externa {fold}.")
        X_train, y_train = X.iloc[train], y.iloc[train]
        inner_train, inner_valid, mode, attempts = inner_split(
            X_train, y_train, age.iloc[train], groups.iloc[train], fold, log,
        )
        splits.extend(attempts)
        for side, indices in (("train", inner_train), ("validation", inner_valid)):
            ids = X_train.index[indices]
            assignments.append(pd.DataFrame({
                "fold": fold, "side": side, "record_id": ids, "group_id": groups.loc[ids],
                "age_group": age.loc[ids], "y_true": y.loc[ids],
            }))
        for model, params in parameters.items():
            with diagnostics(log, phase="internal_ranking", fold=fold, approach=model):
                ranking, fit_time, importance_time = internal_ranking(
                    model, params, X_train, y_train, inner_train, inner_valid,
                )
            rankings.append(ranking.assign(approach=model, fold=fold, stratification=mode))
            timings.append(dict(phase="internal_ranking", approach=model, fold=fold,
                                fit_seconds=fit_time, evaluation_seconds=importance_time))
            fitted_predictions = {}
            for scenario, columns in feature_sets(ranking).items():
                canonical = tuple(c for c in PREDICTOR_COLUMNS if c in columns)
                key = dict(approach=model, fold=fold, scenario=scenario)
                reused = canonical in fitted_predictions
                fit_time = evaluation_time = 0.0
                if not reused:
                    with diagnostics(log, phase="outer_evaluation", **key):
                        pipeline = subset_pipeline(model, canonical, params)
                        train_features = X_train.loc[:, list(canonical)]
                        valid_features = X.iloc[valid].loc[:, list(canonical)]
                        started = perf_counter()
                        pipeline.fit(train_features, y_train)
                        fit_time = perf_counter() - started
                        started = perf_counter()
                        positive = np.flatnonzero(pipeline.classes_ == 1).item()
                        predictions = prediction_rows(
                            valid_features, y, age, fold, pipeline.predict(valid_features),
                            pipeline.predict_proba(valid_features)[:, positive], approach=model,
                        )
                        evaluation_time = perf_counter() - started
                        fitted_predictions[canonical] = predictions, scenario
                predictions, source = fitted_predictions[canonical]
                oof.append(predictions.assign(scenario=scenario))
                selections.append({
                    **key, "attributes": json.dumps(columns), "n_features": len(canonical),
                    "n_removed": len(PREDICTOR_COLUMNS) - len(canonical),
                    "pct_removed": 100 * (1 - len(canonical) / len(PREDICTOR_COLUMNS)),
                })
                timings.append(dict(
                    **key, phase="outer_evaluation", fit_seconds=fit_time,
                    evaluation_seconds=evaluation_time, reused=reused, prediction_source=source,
                ))
    return {
        "oof_predictions": pd.concat(oof, ignore_index=True),
        "internal_rankings": pd.concat(rankings, ignore_index=True),
        "scenario_features": pd.DataFrame(selections),
        "internal_stratification": pd.DataFrame(splits),
        "internal_assignments": pd.concat(assignments, ignore_index=True),
        "timings": pd.DataFrame(timings),
    }


def metrics_by(oof, keys):
    return pd.DataFrame([
        {**dict(zip(keys, values, strict=True)), **score_metrics(block)}
        for values, block in oof.groupby(list(keys))
    ])


def summarize_folds(table, keys, metrics=METRICS):
    result = table.groupby(list(keys))[list(metrics)].agg(["mean", "std", "count"])
    result.columns = [f"{metric}_{stat}" for metric, stat in result.columns]
    return result.reset_index()


def paired_deltas(table, keys):
    columns = ["f1", "recall"]
    reference = table.loc[table["scenario"].eq("all_14"), [*keys, *columns]]
    subset = table.loc[table["scenario"].ne("all_14")]
    result = subset.merge(reference, on=list(keys), suffixes=("_subset", "_full"),
                          how="left", validate="many_to_one")
    for metric in columns:
        result[f"{metric}_loss"] = result[f"{metric}_full"] - result[f"{metric}_subset"]
    return result.loc[:, [*keys, "scenario", "f1_loss", "recall_loss"]]
