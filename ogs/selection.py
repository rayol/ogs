"""Narrowing of the gene set (Section 4.3.2): RFE or Forward Selection."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import RFE, RFECV, f_classif
from sklearn.model_selection import cross_val_score

from .classifiers import build_classifier, make_cv
from .config import ClassifierConfig, GeneSelectionConfig
from .errors import OGSError

log = logging.getLogger("ogs")


def select_genes(X: pd.DataFrame, y: np.ndarray, n_genes, config: GeneSelectionConfig,
                 classifier: ClassifierConfig, seed: int, n_jobs: int) -> list[str]:
    """X holds only the candidate genes of the layer; n_genes is an integer or "auto"."""
    if config.method == "none":
        return list(X.columns)
    if n_genes != "auto" and n_genes >= X.shape[1]:
        if n_genes > X.shape[1]:
            log.warning("%d genes requested, but there are only %d candidates; all will be used.",
                        n_genes, X.shape[1])
        return list(X.columns)
    if X.shape[1] <= config.min_genes:
        return list(X.columns)

    estimator = _estimator(config, classifier, seed)
    if config.method == "rfe":
        return _rfe(X, y, n_genes, estimator, config, seed, n_jobs)
    return _forward(X, y, n_genes, estimator, config, seed, n_jobs)


def _estimator(config: GeneSelectionConfig, classifier: ClassifierConfig, seed: int):
    if config.estimator == "svm_linear":
        return build_classifier("svm", {"kernel": "linear", "C": config.C}, classifier.standardize, seed)
    if config.estimator == "xgboost":
        return build_classifier("xgboost", classifier.params.get("xgboost") or {},
                                classifier.standardize, seed)
    params = classifier.params.get(classifier.name) or {}
    if config.method == "rfe" and (classifier.name == "knn" or (
            classifier.name == "svm" and params.get("kernel", "rbf") != "linear")):
        raise OGSError("RFE needs an estimator that assigns weights to genes; KNN and non-linear SVM "
                       "do not. Use gene_selection.estimator=svm_linear or xgboost, or "
                       "gene_selection.method=forward.")
    return build_classifier(classifier.name, params, classifier.standardize, seed)


def _importance(pipeline) -> np.ndarray:
    model = pipeline.named_steps["clf"]
    return model.coef_ if hasattr(model, "coef_") else model.feature_importances_


def _rfe(X, y, n_genes, estimator, config, seed, n_jobs) -> list[str]:
    if n_genes == "auto":
        search = RFECV(estimator, step=config.rfe_step, min_features_to_select=config.min_genes,
                       cv=make_cv(y, config.cv, seed), scoring=config.scoring, n_jobs=n_jobs,
                       importance_getter=_importance).fit(X, y)
        sizes = np.asarray(search.cv_results_["n_features"])
        scores = np.asarray(search.cv_results_["mean_test_score"])
        allowed = sizes <= (config.max_genes or X.shape[1])
        if allowed.any():
            sizes, scores = sizes[allowed], scores[allowed]
            # On ties, the smallest gene set.
            n_genes = int(sizes[scores >= scores.max() - 1e-12].min())
            log.info("RFE: %d genes (cross-validated %s = %.3f)", n_genes, config.scoring, scores.max())
        else:
            n_genes = config.max_genes
    ranking = RFE(estimator, n_features_to_select=n_genes, step=config.rfe_step,
                  importance_getter=_importance).fit(X, y)
    return list(X.columns[ranking.support_])


def _forward(X, y, n_genes, estimator, config, seed, n_jobs) -> list[str]:
    # Sort by ANOVA F: breaks ties between genes with the same score and defines the candidate cut.
    with np.errstate(divide="ignore", invalid="ignore"):
        f_values = np.nan_to_num(f_classif(X, y)[0], nan=-1.0)
    pool = list(X.columns[np.argsort(-f_values, kind="stable")])
    if config.forward_max_candidates:
        pool = pool[:max(config.forward_max_candidates, 1 if n_genes == "auto" else n_genes)]
    auto = n_genes == "auto"
    limit = min(len(pool), (config.max_genes or len(pool)) if auto else n_genes)
    cv = make_cv(y, config.cv, seed)

    def score(genes):
        return cross_val_score(estimator, X[genes], y, cv=cv, scoring=config.scoring).mean()

    selected: list[str] = []
    best_size, best_score, stalled = 0, -np.inf, 0
    with Parallel(n_jobs=n_jobs) as parallel:
        while len(selected) < limit:
            scores = np.asarray(parallel(delayed(score)(selected + [g]) for g in pool))
            if np.isnan(scores).all():
                raise OGSError("Forward Selection could not evaluate any gene. Check "
                               "gene_selection.scoring and the number of samples per fold.")
            index = int(np.nanargmax(scores))
            selected.append(pool.pop(index))
            log.debug("Forward %d: %s (%.4f)", len(selected), selected[-1], scores[index])
            if len(selected) < config.min_genes:
                continue
            if scores[index] > best_score + config.forward_tol:
                best_size, best_score, stalled = len(selected), scores[index], 0
            else:
                stalled += 1
            if auto and stalled >= config.forward_patience:
                break
    if auto:
        selected = selected[:best_size]
    log.info("Forward Selection: %d genes (cross-validated %s = %.3f)",
             len(selected), config.scoring, best_score)
    return selected
