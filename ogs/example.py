"""Synthetic data (no biological meaning) to try out and test the system."""
from __future__ import annotations

import numpy as np
import pandas as pd

CLASSES = ("ClassA", "ClassB", "ClassC", "ClassD")


def make_example(sizes=(25, 20, 35, 25), n_genes=1000, seed=0, sample_prefix="S",
                 missing=0.02) -> tuple[pd.DataFrame, pd.Series]:
    """Zero-centered values, like log-ratios. Markers of each class:

    A and B: overexpressed in the class and underexpressed in another (opposite outliers).
    C and D: outliers only in the class itself (outlier versus normal).
    """
    rng = np.random.default_rng(seed)
    labels = np.repeat(CLASSES, sizes)
    values = rng.normal(0, 1, (len(labels), n_genes))
    shifts = [("ClassA", "ClassB", range(0, 10)), ("ClassB", "ClassC", range(10, 20)),
              ("ClassC", None, range(20, 30)), ("ClassD", None, range(30, 40))]
    for over, under, genes in shifts:
        for gene in genes:
            values[labels == over, gene] += 3.5
            if under:
                values[labels == under, gene] -= 3.5
    values[rng.random(values.shape) < missing] = np.nan
    X = pd.DataFrame(values.round(4), columns=[f"GENE{i:04d}" for i in range(n_genes)],
                     index=pd.Index([f"{sample_prefix}{i:03d}" for i in range(len(labels))], name="sample"))
    return X, pd.Series(labels, index=X.index, name="subtype")
