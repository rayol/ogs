"""Outlier gene detection (Section 4.2) and filtering approaches (Section 4.3.1)."""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .config import OutlierApproachConfig, OutlierDetectionConfig

log = logging.getLogger("ogs")


@dataclass
class OutlierProfile:
    """Genes x classes tables. Fractions are over the non-NA samples of the class."""
    over_fraction: pd.DataFrame
    under_fraction: pd.DataFrame
    normal_fraction: pd.DataFrame
    over: pd.DataFrame
    under: pd.DataFrame
    normal: pd.DataFrame

    @property
    def outlier(self) -> pd.DataFrame:
        return self.over | self.under


def detect_outliers(X: pd.DataFrame, y: pd.Series, config: OutlierDetectionConfig,
                    max_missing_gene: float, seed: int, n_jobs: int) -> OutlierProfile:
    """X is the preprocessed training matrix, before imputation.

    reference="sample": IQR limits over all the genes of each sample (our reading of the article).
    reference="gene":   IQR limits of each gene over the samples of the other classes. The class itself is
                                            left out because it would widen the IQR and hide its own outliers.
    """
    all_values = X.to_numpy()

    tables: dict[str, dict] = {k: {} for k in ("over_f", "under_f", "normal_f", "over", "under", "normal")}
    for label in sorted(y.unique()):
        rows = (y == label).to_numpy()
        values = all_values[rows]
        q1, median, q3 = _quartiles(values, all_values[~rows], config.iqr.reference)
        iqr = q3 - q1
        is_over = values > q3 + config.iqr.multiplier * iqr
        is_under = values < q1 - config.iqr.multiplier * iqr
        present = ~np.isnan(values)
        # Robust deviation: makes the Isolation Forest columns comparable and puts NA at the center.
        deviation = np.nan_to_num((values - median) / np.where(iqr > 0, iqr, 1.0), nan=0.0)

        n_present = present.sum(axis=0)
        eligible = (n_present > 0) & (1 - n_present / len(values) <= max_missing_gene)
        total = np.maximum(n_present, 1)
        over_f, under_f = is_over.sum(axis=0) / total, is_under.sum(axis=0) / total
        normal_f = np.where(n_present > 0, 1 - over_f - under_f, 0.0)

        over = eligible & (over_f >= config.min_outlier_fraction)
        under = eligible & (under_f >= config.min_outlier_fraction)
        n_iqr = int((over | under).sum())
        if config.isolation_forest.enabled and n_iqr:
            confirmed = _isolation_forest(deviation.T, eligible, config, seed, n_jobs)
            over, under = over & confirmed, under & confirmed
        normal = eligible & (normal_f >= config.min_normal_fraction) & ~(over | under)
        log.info("Outliers in %s: %d by IQR, %d after validation (%d over-, %d underexpressed)", label,
                 n_iqr, int((over | under).sum()), int(over.sum()), int(under.sum()))
        for key, column in zip(tables, (over_f, under_f, normal_f, over, under, normal)):
            tables[key][label] = column
    return OutlierProfile(*(pd.DataFrame(t, index=X.columns) for t in tables.values()))


def _quartiles(values, others, reference):
    levels = [0.25, 0.5, 0.75]
    if reference == "sample":
        return np.nanquantile(values, levels, axis=1, keepdims=True)
    with warnings.catch_warnings():
        # Gene with no values in the other classes: NaN limits, so it is never an outlier.
        warnings.filterwarnings("ignore", message="All-NaN slice")
        return np.nanquantile(others, levels, axis=0, keepdims=True)


def _isolation_forest(genes_by_samples, eligible, config, seed, n_jobs) -> np.ndarray:
    """One forest per class: each gene is an observation described by the samples of the class."""
    options = config.isolation_forest
    forest = IsolationForest(n_estimators=options.n_estimators, max_samples=options.max_samples,
                             contamination=options.contamination, random_state=seed, n_jobs=n_jobs)
    confirmed = np.zeros(len(eligible), dtype=bool)
    confirmed[eligible] = forest.fit_predict(genes_by_samples[eligible]) == -1
    return confirmed


def candidate_genes(profile: OutlierProfile, label: str, others: list[str], approach: str,
                    config: OutlierApproachConfig) -> pd.Index:
    """Outlier genes in `label` that are opposite outliers and/or normal in the `others` classes."""
    def match(table: pd.DataFrame, how: str) -> pd.Series:
        return table[others].any(axis=1) if how == "any" else table[others].all(axis=1)

    selected = pd.Series(False, index=profile.over.index)
    if approach in ("opposite", "both"):
        selected |= profile.over[label] & match(profile.under, config.opposite_match)
        selected |= profile.under[label] & match(profile.over, config.opposite_match)
    if approach in ("normal", "both"):
        selected |= profile.outlier[label] & match(profile.normal, config.normal_match)
    return selected.index[selected]
