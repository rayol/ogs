"""Configuration of every step of the method. Defaults follow the article whenever it gives a value."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from .errors import OGSError

CLASSIFIERS = ("svm", "knn", "xgboost")
APPROACHES = ("opposite", "normal", "both")
METRICS = ("precision", "recall", "f1", "accuracy", "mcc", "auprc", "specificity", "npv")


@dataclass
class DataConfig:
    train: str | None = None
    train_labels: str | None = None
    test: str | None = None
    test_labels: str | None = None
    orientation: str = "samples_in_rows"
    id_column: str | None = None
    label_column: str = "subtype"
    ignore_columns: list = field(default_factory=list)
    separator: str | None = None
    duplicate_genes: str = "error"


@dataclass
class PreprocessingConfig:
    max_missing_sample: float = 0.6
    max_missing_gene: float = 0.6
    log2: bool = False
    normalize: str = "none"
    impute: str = "median"


@dataclass
class IQRConfig:
    multiplier: float = 1.5
    reference: str = "sample"


@dataclass
class IsolationForestConfig:
    enabled: bool = True
    n_estimators: int = 100
    max_samples: Any = "auto"
    contamination: Any = "auto"


@dataclass
class OutlierDetectionConfig:
    iqr: IQRConfig = field(default_factory=IQRConfig)
    min_outlier_fraction: float = 0.3
    min_normal_fraction: float = 0.5
    isolation_forest: IsolationForestConfig = field(default_factory=IsolationForestConfig)


@dataclass
class OutlierApproachConfig:
    default: str = "opposite"
    per_class: dict = field(default_factory=dict)
    opposite_match: str = "any"
    normal_match: str = "all"
    compare_with: str = "all"
    if_empty: str = "error"


@dataclass
class GeneSelectionConfig:
    method: str = "rfe"
    n_genes: Any = "auto"
    min_genes: int = 1
    max_genes: int | None = None
    estimator: str = "svm_linear"
    C: float = 0.1
    cv: int = 5
    scoring: str = "f1_macro"
    rfe_step: Any = 1
    forward_patience: int = 5
    forward_tol: float = 0.0001
    forward_max_candidates: int | None = None


@dataclass
class HierarchyConfig:
    order: Any = "auto"


def _default_params() -> dict:
    return {
        "svm": {"kernel": "linear", "C": 0.1},
        "knn": {"n_neighbors": 5},
        "xgboost": {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1},
    }


def _default_grid() -> dict:
    return {
        "svm": [
            {"kernel": ["linear"], "C": [0.01, 0.1, 1, 10, 100]},
            {"kernel": ["rbf"], "C": [0.1, 1, 10, 100], "gamma": ["scale", 0.001, 0.01, 0.1]},
        ],
        "knn": {
            "n_neighbors": [1, 3, 5, 7, 9],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"],
        },
        "xgboost": {
            "n_estimators": [50, 100, 200],
            "max_depth": [2, 3, 5],
            "learning_rate": [0.05, 0.1, 0.3],
        },
    }


@dataclass
class ClassifierConfig:
    name: str = "svm"
    search: str = "grid"
    standardize: bool = False
    params: dict = field(default_factory=_default_params)
    grid: dict = field(default_factory=_default_grid)
    cv: int = 5
    scoring: str = "f1_macro"


@dataclass
class EvaluationConfig:
    mode: str = "auto"
    test_size: float = 0.3
    folds: int = 5
    metrics: list = field(default_factory=lambda: list(METRICS))
    auprc_from: str = "labels"


@dataclass
class OutputConfig:
    dir: str = "results"
    save_model: bool = True


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    outlier_detection: OutlierDetectionConfig = field(default_factory=OutlierDetectionConfig)
    outlier_approach: OutlierApproachConfig = field(default_factory=OutlierApproachConfig)
    gene_selection: GeneSelectionConfig = field(default_factory=GeneSelectionConfig)
    hierarchy: HierarchyConfig = field(default_factory=HierarchyConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    seed: int = 42
    n_jobs: int = -1

    @classmethod
    def from_dict(cls, raw: dict | None) -> "Config":
        config = cls()
        _update(config, _parse_numbers(raw or {}), "")
        config.validate()
        return config

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        d, p, o = self.data, self.preprocessing, self.outlier_detection
        a, g, c, e = self.outlier_approach, self.gene_selection, self.classifier, self.evaluation

        _choice("data.orientation", d.orientation, ("samples_in_rows", "genes_in_rows"))
        _choice("data.duplicate_genes", d.duplicate_genes, ("error", "mean", "first"))
        _choice("preprocessing.normalize", p.normalize, ("none", "center", "zscore", "robust"))
        _choice("preprocessing.impute", p.impute, ("median", "mean", "zero"))
        _number("preprocessing.max_missing_sample", p.max_missing_sample, 0, 1)
        _number("preprocessing.max_missing_gene", p.max_missing_gene, 0, 1)

        _choice("outlier_detection.iqr.reference", o.iqr.reference, ("sample", "gene"))
        _number("outlier_detection.iqr.multiplier", o.iqr.multiplier, 0)
        _number("outlier_detection.min_outlier_fraction", o.min_outlier_fraction, 0, 1, open_low=True)
        _number("outlier_detection.min_normal_fraction", o.min_normal_fraction, 0, 1, open_low=True)
        _integer("outlier_detection.isolation_forest.n_estimators", o.isolation_forest.n_estimators, 1)
        if o.isolation_forest.contamination != "auto":
            _number("outlier_detection.isolation_forest.contamination",
                    o.isolation_forest.contamination, 0, 0.5, open_low=True)

        _choice("outlier_approach.default", a.default, APPROACHES)
        a.per_class = {str(k): v for k, v in (a.per_class or {}).items()}
        for name, approach in a.per_class.items():
            _choice(f"outlier_approach.per_class.{name}", approach, APPROACHES)
        _choice("outlier_approach.opposite_match", a.opposite_match, ("any", "all"))
        _choice("outlier_approach.normal_match", a.normal_match, ("any", "all"))
        _choice("outlier_approach.compare_with", a.compare_with, ("all", "remaining"))
        _choice("outlier_approach.if_empty", a.if_empty, ("error", "other_approach"))

        _choice("gene_selection.method", g.method, ("rfe", "forward", "none"))
        _choice("gene_selection.estimator", g.estimator, ("svm_linear", "xgboost", "classifier"))
        if isinstance(g.n_genes, dict):
            g.n_genes = {str(k): v for k, v in g.n_genes.items()}
        for name, n in (g.n_genes if isinstance(g.n_genes, dict) else {"": g.n_genes}).items():
            if n != "auto":
                _integer(f"gene_selection.n_genes{'.' + name if name else ''}", n, 1)
        _integer("gene_selection.min_genes", g.min_genes, 1)
        if g.max_genes is not None:
            _integer("gene_selection.max_genes", g.max_genes, g.min_genes)
        if g.forward_max_candidates is not None:
            _integer("gene_selection.forward_max_candidates", g.forward_max_candidates, 1)
        _integer("gene_selection.cv", g.cv, 2)
        _integer("gene_selection.forward_patience", g.forward_patience, 1)
        _number("gene_selection.forward_tol", g.forward_tol, 0)
        _number("gene_selection.C", g.C, 0, open_low=True)
        _number("gene_selection.rfe_step", g.rfe_step, 0, open_low=True)
        if g.rfe_step >= 1:
            _integer("gene_selection.rfe_step", g.rfe_step, 1)

        _choice("classifier.name", c.name, CLASSIFIERS)
        _choice("classifier.search", c.search, ("grid", "fixed"))
        _integer("classifier.cv", c.cv, 2)
        for label, section in (("params", c.params), ("grid", c.grid)):
            for name in section:
                _choice(f"classifier.{label} (key)", name, CLASSIFIERS)

        if self.hierarchy.order != "auto":
            if not isinstance(self.hierarchy.order, list):
                raise OGSError("hierarchy.order must be 'auto' or a list of classes.")
            self.hierarchy.order = [str(x) for x in self.hierarchy.order]

        _choice("evaluation.mode", e.mode, ("auto", "test", "holdout", "cv", "none"))
        _choice("evaluation.auprc_from", e.auprc_from, ("labels", "scores"))
        _integer("evaluation.folds", e.folds, 2)
        _number("evaluation.test_size", e.test_size, 0, 1, open_low=True, open_high=True)
        if not isinstance(e.metrics, list) or not e.metrics:
            raise OGSError("evaluation.metrics must be a list with at least one metric.")
        for metric in e.metrics:
            _choice("evaluation.metrics", metric, METRICS)


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Read the YAML file. Relative paths are resolved from the configuration file's folder."""
    path = Path(path)
    if not path.is_file():
        raise OGSError(f"Configuration file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise OGSError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise OGSError(f"{path} must contain a YAML mapping.")
    for item in overrides or []:
        _apply_override(raw, item)

    config = Config.from_dict(raw)
    base = path.resolve().parent
    for name in ("train", "train_labels", "test", "test_labels"):
        value = getattr(config.data, name)
        if value:
            setattr(config.data, name, str(base / Path(value).expanduser()))
    config.output.dir = str(base / Path(config.output.dir).expanduser())
    return config


def _apply_override(raw: dict, item: str) -> None:
    key, sep, value = item.partition("=")
    if not sep:
        raise OGSError(f"--set expects key=value, got: {item!r}")
    try:
        parsed = yaml.safe_load(value)
    except yaml.YAMLError as exc:
        raise OGSError(f"Invalid value in --set {item!r}: {exc}") from exc
    node = raw
    *parents, last = key.strip().split(".")
    for part in parents:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[last] = parsed


def _update(target: Any, values: Any, prefix: str) -> None:
    if not isinstance(values, dict):
        raise OGSError(f"Section '{prefix.rstrip('.')}' must be a mapping.")
    known = {f.name for f in fields(target)}
    for key, value in values.items():
        if key not in known:
            raise OGSError(f"Unknown option: '{prefix}{key}'. Valid options: {sorted(known)}")
        current = getattr(target, key)
        if is_dataclass(current):
            if value is not None:
                _update(current, value, f"{prefix}{key}.")
        elif isinstance(target, ClassifierConfig) and key in ("params", "grid"):
            # Each classifier given replaces the default of that classifier only.
            if not isinstance(value, dict):
                raise OGSError(f"'{prefix}{key}' must have one key per classifier: {CLASSIFIERS}")
            current.update({k: v or {} for k, v in value.items()})
        elif isinstance(current, bool) and not isinstance(value, bool):
            raise OGSError(f"'{prefix}{key}' must be true or false (got: {value!r}).")
        else:
            setattr(target, key, [] if value is None and isinstance(current, list) else value)


_SCIENTIFIC = re.compile(r"[-+]?\d+(\.\d*)?[eE][-+]?\d+")


def _parse_numbers(value: Any) -> Any:
    """YAML 1.1 reads '1e-3' as text; convert it to a number."""
    if isinstance(value, dict):
        return {k: _parse_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_parse_numbers(v) for v in value]
    if isinstance(value, str) and _SCIENTIFIC.fullmatch(value):
        return float(value)
    return value


def _choice(name: str, value: Any, options: tuple) -> None:
    if value not in options:
        raise OGSError(f"Invalid '{name}': {value!r}. Options: {', '.join(options)}")


def _number(name, value, low=None, high=None, open_low=False, open_high=False) -> None:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    if ok and low is not None:
        ok = value > low if open_low else value >= low
    if ok and high is not None:
        ok = value < high if open_high else value <= high
    if not ok:
        interval = f"{'(' if open_low else '['}{low}, {'∞' if high is None else high}" \
                   f"{')' if open_high or high is None else ']'}"
        raise OGSError(f"'{name}' must be a number in {interval} (got: {value!r}).")


def _integer(name: str, value: Any, low: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < low:
        raise OGSError(f"'{name}' must be an integer >= {low} (got: {value!r}).")
