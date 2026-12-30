"""Reading and checking of gene expression matrices."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig
from .errors import OGSError

log = logging.getLogger("ogs")


def load_dataset(path: str, labels_path: str | None, config: DataConfig,
                 require_labels: bool = True) -> tuple[pd.DataFrame, pd.Series | None]:
    """Return (X, y): X with samples in rows and genes in columns; y with the class of each sample."""
    raw = _read(path, config)
    labels = None

    if config.orientation == "genes_in_rows":
        if require_labels and not labels_path:
            raise OGSError("With orientation=genes_in_rows, the labels must come in a separate file "
                           "(data.train_labels / data.test_labels).")
        raw = raw.drop(columns=[c for c in config.ignore_columns if c in raw.columns])
        X = _to_numeric(raw, path, "sample").T
    else:
        if config.label_column in raw.columns:
            labels = raw.pop(config.label_column)
        elif require_labels and not labels_path:
            raise OGSError(f"Class column '{config.label_column}' not found in {path}. "
                           "Set data.label_column or provide a labels file.")
        raw = raw.drop(columns=[c for c in config.ignore_columns if c in raw.columns])
        X = _to_numeric(raw, path, "gene")

    if labels_path:
        labels = _read_labels(labels_path, config)

    X.index.name, X.columns.name = "sample", "gene"
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise OGSError(f"{path} has no samples or no genes.")
    if X.index.has_duplicates:
        dup = X.index[X.index.duplicated()].unique()[:5].tolist()
        raise OGSError(f"Duplicate sample IDs in {path}: {dup}. "
                       "The ID column is the first one in the file, or data.id_column.")
    X = _resolve_duplicate_genes(X, config.duplicate_genes, path)

    if labels is None:
        return X, None
    labels = labels.reindex(X.index).astype("string").str.strip()
    missing = labels.isna() | (labels == "")
    if missing.all():
        raise OGSError(f"No sample in {path} has a class. Do the label IDs match the matrix IDs?")
    if missing.any():
        if require_labels:
            log.warning("%d sample(s) without a class were dropped from %s", int(missing.sum()), path)
            X, labels = X.loc[~missing.to_numpy()], labels[~missing]
        else:
            return X, None
    return X, labels.astype(object).rename("label")


def match_genes(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep only the genes present in both sets (Section 4.1)."""
    common = train.columns[train.columns.isin(test.columns)]
    if len(common) == 0:
        raise OGSError("Training and test sets have no genes in common. Do they use the same type of identifier?")
    log.info("Genes in common: %d (training: %d, test: %d)", len(common), train.shape[1], test.shape[1])
    return train[common], test[common]


def filter_samples(X: pd.DataFrame, y: pd.Series, max_missing: float,
                   name: str) -> tuple[pd.DataFrame, pd.Series]:
    """Remove samples whose NA fraction exceeds the limit (Section 4.1)."""
    keep = (X.isna().mean(axis=1) <= max_missing).to_numpy()
    if not keep.all():
        log.warning("%s: %d sample(s) removed due to too many NAs: %s",
                    name, int((~keep).sum()), X.index[~keep].tolist()[:10])
    if not keep.any():
        raise OGSError(f"{name}: every sample exceeds preprocessing.max_missing_sample.")
    return X.loc[keep], y.loc[keep]


def _read(path: str, config: DataConfig) -> pd.DataFrame:
    if not Path(path).is_file():
        raise OGSError(f"File not found: {path}")
    name = str(path).lower().removesuffix(".gz")
    sep = config.separator or ("\t" if name.endswith((".tsv", ".txt", ".tab")) else ",")
    try:
        columns = pd.read_csv(path, sep=sep, nrows=0).columns
        id_column = config.id_column or columns[0]
        if id_column not in columns:
            raise OGSError(f"ID column '{id_column}' not found in {path}.")
        if len(columns) < 2:
            raise OGSError(f"{path} has a single column; check data.separator (used: {sep!r}).")
        if id_column == config.label_column:
            raise OGSError(f"In {path}, the first column is the class. Set data.id_column to the column "
                           "that identifies the samples.")
        dtypes = {id_column: str, config.label_column: str}
        # pandas renames repeated headers (TP53, TP53.1); the original header is read again below.
        frame = pd.read_csv(path, sep=sep, dtype={k: v for k, v in dtypes.items() if k in columns},
                            low_memory=False)
        header = pd.read_csv(path, sep=sep, nrows=1, header=None, dtype=str).iloc[0]
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise OGSError(f"Could not read {path}: {exc}") from exc
    if len(header) == frame.shape[1]:
        frame.columns = [h.strip() if isinstance(h, str) else c for h, c in zip(header, frame.columns)]
    for special in (id_column, config.label_column):
        if list(frame.columns).count(special) > 1:
            raise OGSError(f"Column '{special}' appears more than once in {path}.")
    if frame[id_column].isna().any():
        raise OGSError(f"There are empty identifiers in column '{id_column}' of {path}.")
    ids = pd.to_numeric(frame[id_column], errors="coerce")
    if len(ids) and ids.notna().all() and (ids % 1 != 0).any():
        raise OGSError(f"Column '{id_column}' of {path} contains decimal values and looks like a gene, "
                       "not an identifier. The first column must be the ID (or set data.id_column).")
    frame[id_column] = frame[id_column].str.strip()
    return frame.set_index(id_column)


def _read_labels(path: str, config: DataConfig) -> pd.Series:
    # data.id_column refers to the matrix; in the labels file the ID is the first column.
    frame = _read(path, DataConfig(label_column=config.label_column, separator=config.separator))
    if config.label_column not in frame.columns:
        raise OGSError(f"Class column '{config.label_column}' not found in {path}. "
                       f"Columns: {list(frame.columns)[:10]}")
    if frame.index.has_duplicates:
        raise OGSError(f"Duplicate sample IDs in {path}.")
    return frame[config.label_column]


def _to_numeric(frame: pd.DataFrame, path: str, kind: str) -> pd.DataFrame:
    bad = [str(frame.columns[i]) for i in range(frame.shape[1])
           if not pd.api.types.is_numeric_dtype(frame.dtypes.iloc[i])
           or pd.api.types.is_bool_dtype(frame.dtypes.iloc[i])]
    if bad:
        raise OGSError(f"{path}: {len(bad)} {kind} column(s) with non-numeric values: {bad[:5]}. "
                       "If they are metadata (age, stage...), list them in data.ignore_columns.")
    frame = frame.astype(float)
    if np.isinf(frame.to_numpy()).any():
        raise OGSError(f"{path} contains infinite values (log of zero?). Fix them or replace them with NA.")
    return frame


def _resolve_duplicate_genes(X: pd.DataFrame, policy: str, path: str) -> pd.DataFrame:
    duplicated = X.columns.duplicated()
    if not duplicated.any():
        return X
    names = X.columns[duplicated].unique()
    if policy == "error":
        raise OGSError(f"{len(names)} duplicate gene(s) in {path}: {names[:5].tolist()}. "
                       "Set data.duplicate_genes to 'mean' or 'first'.")
    log.warning("%d duplicate gene(s) in %s resolved with '%s'", len(names), path, policy)
    if policy == "first":
        return X.loc[:, ~duplicated]
    return X.T.groupby(level=0, sort=False).mean().T
