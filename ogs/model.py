"""OGS hierarchical classifier (Section 4.4.1)."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .classifiers import fit_classifier, positive_scores
from .config import Config
from .errors import OGSError
from .outliers import candidate_genes, detect_outliers
from .preprocessing import Preprocessor
from .selection import select_genes

log = logging.getLogger("ogs")


@dataclass
class Layer:
    target: str
    rest: list[str]
    approach: dict
    candidates: list[str]
    genes: list[str]
    params: dict
    cv_score: float | None
    model: object

    @property
    def name(self) -> str:
        return f"{self.target} vs {self.rest[0] if len(self.rest) == 1 else 'rest'}"


class OGSClassifier:
    """fit(X, y) / predict(X), with X as samples x genes (DataFrame) and y with the classes."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()

    def fit(self, X: pd.DataFrame, y) -> "OGSClassifier":
        self.config.validate()
        cfg = self.config
        y = pd.Series(np.asarray(y), index=X.index).astype(str)
        self.classes_ = sorted(y.unique())
        if len(self.classes_) < 2:
            raise OGSError("At least two classes are required in the training set.")
        self._check_class_names()

        self.preprocessor_ = Preprocessor(cfg.preprocessing).fit(X)
        observed = self.preprocessor_.transform(X, impute=False)
        self._warn_if_not_centered(observed)
        self.profile_ = detect_outliers(observed, y, cfg.outlier_detection,
                                        cfg.preprocessing.max_missing_gene, cfg.seed, cfg.n_jobs)
        complete = observed.fillna(self.preprocessor_.fill_)
        self.order_ = self._resolve_order()
        log.info("Hierarchy order: %s", " > ".join(self.order_))

        self.layers_: list[Layer] = []
        for i, target in enumerate(self.order_[:-1]):
            rest = self.order_[i + 1:]
            rows = y.isin([target, *rest]).to_numpy()
            self.layers_.append(self._fit_layer(target, rest, complete.loc[rows], y[rows]))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Each sample goes down the layers until one of them accepts it."""
        result = np.full(len(X), self.order_[-1], dtype=object)
        pending = np.ones(len(X), dtype=bool)
        for layer in self.layers_:
            if not pending.any():
                break
            data = self.preprocessor_.transform(X.loc[pending], layer.genes)
            accepted = np.flatnonzero(pending)[layer.model.predict(data) == 1]
            result[accepted] = layer.target
            pending[accepted] = False
        return result

    def predict_scores(self, X: pd.DataFrame) -> pd.DataFrame:
        """Score per class: product of the scores along the hierarchy (rows sum to 1)."""
        scores, remaining = {}, np.ones(len(X))
        for layer in self.layers_:
            p = positive_scores(layer.model, self.preprocessor_.transform(X, layer.genes))
            scores[layer.target] = remaining * p
            remaining = remaining * (1 - p)
        scores[self.order_[-1]] = remaining
        return pd.DataFrame(scores, index=X.index)[self.classes_]

    def gene_table(self) -> pd.DataFrame:
        """Candidate and selected genes per layer, with the outlier fractions in each class."""
        rows = []
        for i, layer in enumerate(self.layers_, 1):
            chosen = set(layer.genes)
            for gene in layer.candidates:
                row = {"layer": i, "layer_name": layer.name, "gene": gene, "selected": gene in chosen}
                for label in self.classes_:
                    row[f"over_{label}"] = self.profile_.over_fraction.at[gene, label]
                    row[f"under_{label}"] = self.profile_.under_fraction.at[gene, label]
                rows.append(row)
        return pd.DataFrame(rows).sort_values(["layer", "selected"], ascending=[True, False], kind="stable")

    def _fit_layer(self, target: str, rest: list[str], X: pd.DataFrame, y: pd.Series) -> Layer:
        cfg = self.config
        # The last layer separates two classes, so it uses the outliers of both.
        sources = [target, rest[0]] if len(rest) == 1 else [target]
        approach = {label: self._approach(label) for label in sources}
        candidates = self._candidates(approach, [target, *rest])
        if len(candidates) == 0 and cfg.outlier_approach.if_empty == "other_approach":
            swap = {"opposite": "normal", "normal": "opposite", "both": "both"}
            approach = {label: swap[a] for label, a in approach.items()}
            candidates = self._candidates(approach, [target, *rest])
            log.warning("Layer %s: original approach found no genes; using %s", target, approach)
        if len(candidates) == 0:
            counts = self.profile_.outlier.sum().to_dict()
            raise OGSError(
                f"No candidate genes to separate '{target}' from {rest} with approach {approach}. "
                f"Outlier genes per class: {counts}. Try: lowering "
                "outlier_detection.min_outlier_fraction or iqr.multiplier; turning off isolation_forest; "
                "changing outlier_approach (normal/both); using if_empty=other_approach; or reviewing "
                "preprocessing.normalize.")

        labels = (y == target).to_numpy().astype(int)
        genes = select_genes(X[candidates], labels, self._n_genes(sources), cfg.gene_selection,
                             cfg.classifier, cfg.seed, cfg.n_jobs)
        model, params, score = fit_classifier(X[genes], labels, cfg.classifier, cfg.seed, cfg.n_jobs)
        layer = Layer(target, rest, approach, list(candidates), genes, params, score, model)
        log.info("Layer %s: %d candidates -> %d genes; %s %s", layer.name, len(candidates), len(genes),
                 cfg.classifier.name, params)
        return layer

    def _approach(self, label: str) -> str:
        return self.config.outlier_approach.per_class.get(label, self.config.outlier_approach.default)

    def _candidates(self, approach: dict, remaining: list[str]) -> pd.Index:
        cfg = self.config.outlier_approach
        pool = self.classes_ if cfg.compare_with == "all" else remaining
        chosen = pd.Series(False, index=self.profile_.over.index)
        for label, how in approach.items():
            others = [c for c in pool if c != label]
            chosen[candidate_genes(self.profile_, label, others, how, cfg)] = True
        return chosen.index[chosen]

    def _n_genes(self, sources: list[str]):
        n_genes = self.config.gene_selection.n_genes
        if isinstance(n_genes, dict):
            return next((n_genes[label] for label in sources if label in n_genes), "auto")
        return n_genes

    def _resolve_order(self) -> list[str]:
        order = self.config.hierarchy.order
        if order != "auto":
            return list(order)
        # The article sets the order by hand. Here, classes with more candidate genes come first.
        counts = {c: len(self._candidates({c: self._approach(c)}, self.classes_)) for c in self.classes_}
        return sorted(self.classes_, key=lambda c: (-counts[c], c))

    def _check_class_names(self) -> None:
        cfg = self.config
        order = cfg.hierarchy.order
        if order != "auto" and sorted(order) != self.classes_:
            raise OGSError(f"hierarchy.order {order} must contain exactly the training classes: "
                           f"{self.classes_}")
        n_genes = cfg.gene_selection.n_genes
        for name, keys in (("outlier_approach.per_class", cfg.outlier_approach.per_class),
                           ("gene_selection.n_genes", n_genes if isinstance(n_genes, dict) else {})):
            unknown = sorted(set(keys) - set(self.classes_))
            if unknown:
                raise OGSError(f"{name} mentions unknown class(es): {unknown}. "
                               f"Classes: {self.classes_}")

    def _warn_if_not_centered(self, X: pd.DataFrame) -> None:
        if self.config.outlier_detection.iqr.reference != "sample":
            return
        between, within = X.median().std(), X.std().median()
        if between > 2 * within:
            log.warning(
                "Baseline levels differ widely between genes (spread between genes %.2f, within "
                "genes %.2f). With iqr.reference=sample, genes that are always highly or lowly expressed will be "
                "outliers in every class. Consider preprocessing.normalize=zscore or "
                "iqr.reference=gene.", between, within)
