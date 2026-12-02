"""Avaliação única das configurações congeladas na etapa 15."""

import json
from io import BytesIO
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from .hashing import TEXT_HASH_CONVENTION, sha256_digest
from .model_audit import diagnostics, new_model
from .model_evaluation import (
    METRICS, RANDOM_STATE, SOURCES, metrics_by, threshold_for_training,
)
from .preprocessing import PREDICTOR_COLUMNS, QUESTION_COLUMNS, normalize_ethnicity


FINAL_MODEL = "forest_optimized"
AGE_BASELINE = "age_threshold"
FROZEN_PARAMETERS = {
    "logistic_optimized": {"classifier__C": 0.01, "classifier__class_weight": "balanced"},
    FINAL_MODEL: {
        "classifier__class_weight": "balanced", "classifier__max_depth": 20,
        "classifier__min_samples_leaf": 1, "classifier__n_estimators": 200,
    },
}
APPROACHES = ("dummy", "score_fixed", "score_tuned", AGE_BASELINE, *FROZEN_PARAMETERS)
FIXED_THRESHOLD = 7


def approved_parameters(root):
    parameters = json.loads((root / "result/tables/training_best_hyperparameters.json").read_bytes())
    if parameters != FROZEN_PARAMETERS:
        raise ValueError("Os hiperparâmetros salvos divergem da configuração congelada.")
    return parameters


def load_final_partitions(root):
    """Valide os artefatos oficiais e reconstrua os registros por identificador."""
    processed = root / "data/processed"
    table = processed / "experimental_partitions.csv"
    metadata_path = processed / "experimental_partitions_metadata.json"
    metadata = json.loads(metadata_path.read_bytes())
    provenance = json.loads((root / "result/tables/feature_importance_metadata.json").read_bytes())
    for artifact, key in ((table, "partitions_sha256"),
                          (metadata_path, "partition_metadata_sha256")):
        if sha256_digest(artifact.read_bytes(), text=True) != provenance[key]:
            raise ValueError(f"Hash divergente no artefato oficial {artifact.name}.")
    settings = {
        "hash_convention": TEXT_HASH_CONVENTION, "group_columns": list(PREDICTOR_COLUMNS),
        "splitter": "StratifiedGroupKFold", "n_splits": 5, "shuffle": True,
        "random_state": RANDOM_STATE,
    }
    if any(metadata.get(k) != v for k, v in settings.items()):
        raise ValueError("Metadados incompatíveis com a divisão aprovada.")
    manifest = pd.read_csv(table)
    if (
        list(manifest.columns) != ["record_id", "group_id", "partition", "validation_fold"]
        or not np.array_equal(manifest["record_id"], np.arange(4068))
        or not pd.api.types.is_integer_dtype(manifest["group_id"])
        or manifest["group_id"].lt(0).any()
        or set(manifest["partition"]) != {"development", "test"}
    ):
        raise ValueError("Manifesto de partições inválido.")
    manifest = manifest.set_index("record_id")
    dev = manifest.loc[manifest["partition"].eq("development")]
    test = manifest.loc[manifest["partition"].eq("test")]
    if (
        len(dev) != 3254 or len(test) != 814
        or not test["validation_fold"].isna().all()
        or set(dev["validation_fold"]) != set(range(1, 6))
        or set(dev["group_id"]) & set(test["group_id"])
        or dev.groupby("group_id")["validation_fold"].nunique().ne(1).any()
    ):
        raise ValueError("Tamanhos, dobras ou isolamento de grupos incompatíveis.")

    sources = metadata["sources"]
    if [s["file"] for s in sources] != [name for name, _, _ in SOURCES]:
        raise ValueError("Ordem das fontes incompatível com o manifesto.")
    frames, start = [], 0
    for (filename, age, count), source in zip(SOURCES, sources, strict=True):
        raw = (root / "data/raw" / filename).read_bytes()
        if sha256_digest(raw, text=True) != source["sha256"]:
            raise ValueError(f"Hash divergente no CSV {filename}.")
        frame = pd.read_csv(BytesIO(raw))
        if len(frame) != count or set(frame.columns) != {*PREDICTOR_COLUMNS, "ASD_label"}:
            raise ValueError(f"Esquema ou tamanho incompatível em {filename}.")
        frame.index = pd.RangeIndex(start, start + count, name="record_id")
        frames.append(frame.assign(age_group=age))
        start += count
    data = pd.concat(frames)
    X = data.loc[:, list(PREDICTOR_COLUMNS)]
    y = data["ASD_label"].map({"YES": 1, "NO": 0})
    if y.isna().any() or not X[list(QUESTION_COLUMNS)].isin([0, 1]).all().all():
        raise ValueError("Domínios inválidos no alvo ou nas respostas.")
    keys = X.assign(ethnicity=normalize_ethnicity(X[["ethnicity"]])["ethnicity"])
    profiles = keys.groupby(list(PREDICTOR_COLUMNS), sort=False, dropna=False).ngroup()
    pairs = pd.DataFrame({"profile": profiles, "group": manifest["group_id"]}).drop_duplicates()
    if not pairs["profile"].is_unique or not pairs["group"].is_unique:
        raise ValueError("Perfis originais incompatíveis com os grupos do manifesto.")
    y = y.astype("int8")

    def partition(ids):
        return X.loc[ids], y.loc[ids], data.loc[ids, "age_group"]

    return partition(dev.index), partition(test.index), manifest


def evaluate_final(development, reserved, parameters, log):
    X_dev, y_dev, age_dev = development
    X_test, y_test, age_test = reserved
    if any(tuple(X.columns) != PREDICTOR_COLUMNS for X in (X_dev, X_test)):
        raise ValueError("Lista de preditores incompatível com o modelo congelado.")
    train_sum = X_dev.loc[:, list(QUESTION_COLUMNS)].sum(axis=1)
    test_sum = X_test.loc[:, list(QUESTION_COLUMNS)].sum(axis=1)
    predictions, timings = [], []

    def record(approach, labels, scores, threshold=None):
        predictions.append(pd.DataFrame({
            "record_id": X_test.index, "age_group": age_test.to_numpy(),
            "y_true": y_test.to_numpy(), "question_sum": test_sum.to_numpy(),
            "approach": approach, "y_pred": np.asarray(labels), "score": np.asarray(scores),
            "threshold": threshold,
        }))

    thresholds = []
    for approach in ("score_fixed", "score_tuned", AGE_BASELINE):
        with diagnostics(log, phase="score_rule", approach=approach):
            start = perf_counter()
            if approach == AGE_BASELINE:
                by_age = {
                    age: threshold_for_training(train_sum.loc[ids], y_dev.loc[ids])
                    for age, ids in age_dev.groupby(age_dev).groups.items()
                }
                thresholds.extend({"approach": approach, "age_group": age, "threshold": threshold}
                                  for age, threshold in by_age.items())
                threshold = age_test.map(by_age)
                if threshold.isna().any():
                    raise ValueError("Faixa sem limiar ajustado no desenvolvimento.")
                threshold = threshold.to_numpy()
            else:
                threshold = (FIXED_THRESHOLD if approach == "score_fixed"
                             else threshold_for_training(train_sum, y_dev))
                thresholds.append({"approach": approach, "age_group": "all", "threshold": threshold})
            fit_seconds = perf_counter() - start
            start = perf_counter()
            margin = test_sum.to_numpy() - threshold
            scores = margin if approach == AGE_BASELINE else test_sum
            record(approach, (margin >= 0).astype(int), scores, threshold)
            timings.append(dict(approach=approach, fit_seconds=fit_seconds,
                                prediction_seconds=perf_counter() - start))

    estimators = {"dummy": DummyClassifier(strategy="most_frequent")}
    estimators.update({model: new_model(model, PREDICTOR_COLUMNS, params)
                       for model, params in parameters.items()})
    for approach, model in estimators.items():
        with diagnostics(log, phase="model", approach=approach):
            start = perf_counter()
            model.fit(X_dev, y_dev)
            fit_seconds = perf_counter() - start
            start = perf_counter()
            positive = np.flatnonzero(model.classes_ == 1).item()
            record(approach, model.predict(X_test), model.predict_proba(X_test)[:, positive])
            timings.append(dict(approach=approach, fit_seconds=fit_seconds,
                                prediction_seconds=perf_counter() - start))
    results = pd.concat(predictions, ignore_index=True)
    if set(results["approach"]) != set(APPROACHES):
        raise ValueError("Abordagens incompletas.")
    for _, rows in results.groupby("approach"):
        if (not pd.Index(rows["record_id"]).equals(X_test.index)
                or not np.array_equal(rows["y_true"], y_test)
                or not np.array_equal(rows["age_group"], age_test)
                or not rows["y_pred"].isin([0, 1]).all()
                or not np.isfinite(rows["score"]).all()):
            raise ValueError("Predições de teste inválidas ou incompletas.")
    probabilities = results.loc[results["approach"].isin(estimators), "score"]
    if not probabilities.between(0, 1).all():
        raise ValueError("Probabilidades fora do intervalo esperado.")
    return results, pd.DataFrame(thresholds), pd.DataFrame(timings)


def compare_validation(root, final_metrics, *, by_age=False):
    tables = root / "result/tables"
    main = "training_age_metrics" if by_age else "training_metrics"
    audit = "audit_age_baseline_by_age_and_fold" if by_age else "audit_age_baseline_by_fold"
    audit_pooled = "audit_age_baseline_by_age" if by_age else "audit_age_baseline_pooled"
    keys = ["approach", "age_group"] if by_age else ["approach"]
    columns = [*keys, *METRICS]

    def reference(suffix, audit_name):
        main_rows = pd.read_csv(tables / f"{main}_{suffix}.csv")
        main_rows = main_rows.loc[main_rows["approach"].isin(APPROACHES)]
        audit_rows = pd.read_csv(tables / f"{audit_name}.csv").assign(approach=AGE_BASELINE)
        fold_columns = ["fold"] if suffix == "by_fold" else []
        return pd.concat([main_rows, audit_rows], ignore_index=True)[[*columns, *fold_columns]]

    folds = reference("by_fold", audit)
    if (folds.duplicated([*keys, "fold"]).any()
            or not folds.groupby(keys)["fold"].agg(set).map(lambda v: v == set(range(1, 6))).all()):
        raise ValueError("Referência de validação por dobra incompleta.")
    summary = folds.groupby(keys)[list(METRICS)].agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_cv_{stat}" for metric, stat in summary.columns]
    oof = reference("pooled", audit_pooled)
    oof = oof.rename(columns={m: f"{m}_oof_pooled" for m in METRICS})
    test = final_metrics[columns].rename(columns={m: f"{m}_test" for m in METRICS})
    compared = test.merge(summary.reset_index(), on=keys, how="outer", validate="one_to_one")
    compared = compared.merge(oof, on=keys, how="outer", validate="one_to_one", indicator=True)
    if len(compared) != len(test) or not compared["_merge"].eq("both").all():
        raise ValueError("Abordagens ou faixas da referência incompatíveis com o teste.")
    for metric in METRICS:
        compared[f"{metric}_test_minus_cv_mean"] = compared[f"{metric}_test"] - compared[f"{metric}_cv_mean"]
    return compared.drop(columns="_merge")


def final_metric_tables(predictions):
    pooled = metrics_by(predictions, ["approach"])
    by_age = metrics_by(predictions, ["approach", "age_group"])
    for table in (pooled, by_age):
        if (not table[["tn", "fp", "fn", "tp"]].sum(axis=1).eq(table["n"]).all()
                or not table[list(METRICS)].apply(lambda col: col.dropna().between(0, 1).all()).all()):
            raise ValueError("Métricas ou matrizes de confusão inconsistentes.")
    counts = ["n", "tn", "fp", "fn", "tp"]
    pd.testing.assert_frame_equal(
        by_age.groupby("approach")[counts].sum(), pooled.set_index("approach")[counts].sort_index(),
    )
    return pooled, by_age
