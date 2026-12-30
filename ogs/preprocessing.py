"""Gene preprocessing. Every parameter is estimated on the training set only."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import PreprocessingConfig
from .errors import OGSError

log = logging.getLogger("ogs")


class Preprocessor:
    def __init__(self, config: PreprocessingConfig):
        self.config = config

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        missing = X.isna().mean()
        genes = X.columns[(missing <= self.config.max_missing_gene) & (missing < 1)]
        if len(genes) < X.shape[1]:
            log.info("Genes removed due to too many NAs: %d", X.shape[1] - len(genes))
        if len(genes) == 0:
            raise OGSError("No genes left after the preprocessing.max_missing_gene filter.")
        X = self._log(X[genes])

        zeros, ones = pd.Series(0.0, index=genes), pd.Series(1.0, index=genes)
        mode = self.config.normalize
        self.center_, self.scale_ = zeros, ones
        if mode == "zscore":
            self.center_, self.scale_ = X.mean(), X.std(ddof=0)
        elif mode in ("center", "robust"):
            self.center_ = X.median()
            if mode == "robust":
                self.scale_ = X.quantile(0.75) - X.quantile(0.25)
        self.scale_ = self.scale_.where(self.scale_ > 1e-12, 1.0)

        X = (X - self.center_) / self.scale_
        self.fill_ = {"median": X.median, "mean": X.mean, "zero": lambda: zeros}[self.config.impute]()
        self.genes_ = genes
        return self

    def transform(self, X: pd.DataFrame, genes=None, impute: bool = True) -> pd.DataFrame:
        genes = self.genes_ if genes is None else pd.Index(genes)
        absent = genes[~genes.isin(X.columns)]
        if len(absent):
            raise OGSError(f"{len(absent)} gene(s) required by the model are missing: {absent[:10].tolist()}")
        X = (self._log(X[genes]) - self.center_[genes]) / self.scale_[genes]
        return X.fillna(self.fill_[genes]) if impute else X

    def _log(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.config.log2:
            return X
        if (X.to_numpy() < 0).any():
            raise OGSError("preprocessing.log2=true requires values >= 0. Is the data already on a log scale?")
        return np.log2(X + 1)
