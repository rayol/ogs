"""Available classifiers and hyperparameter search."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .config import ClassifierConfig
from .errors import OGSError


def build_classifier(name: str, params: dict, standardize: bool, seed: int) -> Pipeline:
    if name == "svm":
        model = SVC()
    elif name == "knn":
        model = KNeighborsClassifier()
    else:
        model = XGBClassifier(random_state=seed, n_jobs=1)
    _check_params(name, model, params)
    model.set_params(**params)
    return Pipeline([("scaler", StandardScaler() if standardize else "passthrough"), ("clf", model)])


def fit_classifier(X, y, config: ClassifierConfig, seed: int, n_jobs: int):
    """Return (trained model, hyperparameters used, cross-validation score or None)."""
    params = config.params.get(config.name) or {}
    model = build_classifier(config.name, params, config.standardize, seed)
    if config.search == "fixed":
        return model.fit(X, y), dict(params), None

    grid = config.grid.get(config.name)
    if not grid:
        raise OGSError(f"classifier.search=grid, but classifier.grid.{config.name} is empty.")
    grids = grid if isinstance(grid, list) else [grid]
    for g in grids:
        _check_params(config.name, model.named_steps["clf"], g)
        for key, values in g.items():
            if not isinstance(values, list):
                raise OGSError(f"classifier.grid.{config.name}.{key} must be a list of values.")
    cv = make_cv(y, config.cv, seed)
    if config.name == "knn":
        grids = _feasible_neighbors(grids, min(len(train) for train, _ in cv.split(X, y)))
    search = GridSearchCV(model, [{f"clf__{k}": v for k, v in g.items()} for g in grids],
                          scoring=config.scoring, cv=cv, n_jobs=n_jobs)
    search.fit(X, y)
    if np.isnan(search.best_score_):
        raise OGSError("No grid combination could be evaluated. Check classifier.grid and "
                       "classifier.scoring (too few samples for the requested values?).")
    best = {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}
    return search.best_estimator_, {**params, **best}, float(search.best_score_)


def _feasible_neighbors(grids: list[dict], n_train: int) -> list[dict]:
    """Drop from the KNN grid the k values larger than the number of training samples in a fold."""
    result = []
    for grid in grids:
        if "n_neighbors" in grid:
            grid = {**grid, "n_neighbors": [k for k in grid["n_neighbors"] if k <= n_train]}
            if not grid["n_neighbors"]:
                raise OGSError(f"Every value in classifier.grid.knn.n_neighbors exceeds the {n_train} "
                               "training samples per fold.")
        result.append(grid)
    return result


def positive_scores(model, X) -> np.ndarray:
    """Score in [0, 1] of the target class. For SVM it is the sigmoid of the margin (not calibrated)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return expit(model.decision_function(X))


def make_cv(y, folds: int, seed: int) -> StratifiedKFold:
    """Stratified cross-validation, limited by the size of the smallest class."""
    smallest = int(np.bincount(np.asarray(y)).min())
    if smallest < 2:
        raise OGSError("One of the classes has fewer than 2 training samples; cross-validation "
                       "(automatic gene selection or grid search) is not possible.")
    return StratifiedKFold(min(folds, smallest), shuffle=True, random_state=seed)


def _check_params(name: str, model, params: dict) -> None:
    unknown = set(params) - set(model.get_params())
    if unknown:
        raise OGSError(f"Unknown hyperparameter(s) for {name}: {sorted(unknown)}")
