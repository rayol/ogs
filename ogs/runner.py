"""Run the experiment described in the configuration and save the results."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import Config
from .data import filter_samples, load_dataset, match_genes
from .errors import OGSError
from .metrics import confusion, overall_metrics, per_class_metrics
from .model import OGSClassifier

log = logging.getLogger("ogs")


@dataclass
class Result:
    model: OGSClassifier
    mode: str
    predictions: pd.DataFrame | None = None
    per_class: pd.DataFrame | None = None
    overall: pd.DataFrame | None = None
    confusion: pd.DataFrame | None = None
    stability: pd.DataFrame | None = None


def load_data(config: Config):
    """Return (X, y, X_test, y_test); the last two are None when no test file is in use."""
    data, limit = config.data, config.preprocessing.max_missing_sample
    if not data.train:
        raise OGSError("Set data.train in the configuration.")
    X, y = load_dataset(data.train, data.train_labels, data)
    mode = resolve_mode(config)
    if mode != "test":
        if data.test:
            log.warning("evaluation.mode=%s: the data.test file will not be used.", mode)
        X, y = filter_samples(X, y, limit, "Training")
        return X, y, None, None
    if not data.test:
        raise OGSError("evaluation.mode=test requires data.test.")
    X_test, y_test = load_dataset(data.test, data.test_labels, data)
    X, X_test = match_genes(X, X_test)
    X, y = filter_samples(X, y, limit, "Training")
    X_test, y_test = filter_samples(X_test, y_test, limit, "Test")
    unseen = sorted(set(y_test) - set(y))
    if unseen:
        raise OGSError(f"The test set has class(es) absent from the training set: {unseen}")
    return X, y, X_test, y_test


def resolve_mode(config: Config) -> str:
    if config.evaluation.mode != "auto":
        return config.evaluation.mode
    return "test" if config.data.test else "cv"


def run(config: Config) -> Result:
    X, y, X_test, y_test = load_data(config)
    mode = resolve_mode(config)
    log.info("Training: %d samples, %d genes, classes %s", *X.shape, y.value_counts().to_dict())

    if mode == "none":
        return Result(OGSClassifier(config).fit(X, y), mode)
    if mode == "cv":
        return _cross_validate(X, y, config)
    if mode == "holdout":
        try:
            X, X_test, y, y_test = train_test_split(X, y, test_size=config.evaluation.test_size,
                                                    stratify=y, random_state=config.seed)
        except ValueError as exc:
            raise OGSError(f"Could not make the stratified holdout split: {exc}") from exc
    model = OGSClassifier(config).fit(X, y)
    result = Result(model, mode, predictions=_predict(model, X_test, y_test))
    return _score(result, config)


def _cross_validate(X, y, config: Config) -> Result:
    """Repeat the whole method in each fold: gene selection never sees the held-out samples."""
    folds = config.evaluation.folds
    if y.value_counts().min() < folds:
        raise OGSError(f"evaluation.folds={folds}, but the smallest class has {y.value_counts().min()} "
                       "sample(s). Use fewer folds.")
    predictions, genes = [], []
    splitter = StratifiedKFold(folds, shuffle=True, random_state=config.seed)
    for i, (train, test) in enumerate(splitter.split(X, y), 1):
        log.info("--- Fold %d/%d ---", i, folds)
        model = OGSClassifier(config).fit(X.iloc[train], y.iloc[train])
        predictions.append(_predict(model, X.iloc[test], y.iloc[test]).assign(fold=i))
        genes += [(layer.name, gene) for layer in model.layers_ for gene in layer.genes]
    log.info("--- Final model (all samples) ---")
    result = Result(OGSClassifier(config).fit(X, y), "cv", predictions=pd.concat(predictions))
    counts = pd.Series(genes).value_counts()
    result.stability = pd.DataFrame(
        [(layer, gene, n / folds) for (layer, gene), n in counts.items()],
        columns=["layer_name", "gene", "fold_fraction"],
    ).sort_values(["layer_name", "fold_fraction", "gene"], ascending=[True, False, True])
    return _score(result, config)


def _predict(model: OGSClassifier, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    scores = model.predict_scores(X).add_prefix("score_")
    return pd.concat([pd.DataFrame({"real": y, "predicted": model.predict(X)}, index=X.index), scores], axis=1)


def _score(result: Result, config: Config) -> Result:
    classes = result.model.classes_

    def evaluate(table):
        scores = None
        if config.evaluation.auprc_from == "scores":
            scores = table[[f"score_{c}" for c in classes]].set_axis(classes, axis=1)
        per_class = per_class_metrics(table["real"], table["predicted"], classes,
                                      config.evaluation.metrics, scores)
        return per_class, overall_metrics(table["real"], table["predicted"], per_class)

    table = result.predictions
    result.per_class, overall = evaluate(table)
    result.overall = pd.DataFrame({"value": overall}).rename_axis("metric")
    if "fold" in table:
        by_fold = pd.DataFrame([evaluate(part)[1] for _, part in table.groupby("fold")])
        result.overall["fold_mean"], result.overall["fold_std"] = by_fold.mean(), by_fold.std()
    result.confusion = confusion(table["real"], table["predicted"], classes)
    return result


def save_result(result: Result, config: Config) -> Path:
    out = Path(config.output.dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(
        yaml.safe_dump(config.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")
    result.model.gene_table().to_csv(out / "genes.csv", index=False)
    layers = [{"layer": i, "name": layer.name, "approach": layer.approach,
               "n_candidates": len(layer.candidates), "n_genes": len(layer.genes), "genes": layer.genes,
               "classifier": config.classifier.name, "params": layer.params, "cv_score": layer.cv_score}
              for i, layer in enumerate(result.model.layers_, 1)]
    (out / "layers.json").write_text(json.dumps(layers, indent=2, ensure_ascii=False), encoding="utf-8")

    optional = {"predictions.csv": result.predictions, "metrics_per_class.csv": result.per_class,
                "metrics_overall.csv": result.overall, "confusion_matrix.csv": result.confusion,
                "gene_stability.csv": result.stability}
    for name, table in optional.items():
        # Remove leftovers of a previous run in the same folder with another evaluation mode.
        (out / name).unlink(missing_ok=True)
        if table is not None:
            table.to_csv(out / name, index=name != "gene_stability.csv")
    (out / "model.joblib").unlink(missing_ok=True)
    if config.output.save_model:
        joblib.dump(result.model, out / "model.joblib")
    return out
