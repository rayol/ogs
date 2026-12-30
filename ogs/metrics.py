"""Metrics from Section 5.4: per class (one vs. rest) and overall."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef


def confusion(y_true, y_pred, classes: list[str]) -> pd.DataFrame:
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=classes),
                        index=pd.Index(classes, name="real"), columns=classes)


def per_class_metrics(y_true, y_pred, classes: list[str], metrics: list[str],
                      scores: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per class. Classes absent from y_true get NaN (and are left out of the average)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rows = {}
    for label in classes:
        real, predicted = y_true == label, y_pred == label
        if not real.any():
            rows[label] = dict.fromkeys(metrics, np.nan)
            continue
        tp, fp = int((real & predicted).sum()), int((~real & predicted).sum())
        fn, tn = int((real & ~predicted).sum()), int((~real & ~predicted).sum())
        precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        ranking = predicted.astype(float) if scores is None else scores[label].to_numpy()
        values = {
            "precision": precision,
            "recall": recall,
            "f1": _ratio(2 * precision * recall, precision + recall),
            "accuracy": (tp + tn) / len(real),
            "mcc": matthews_corrcoef(real, predicted),
            "auprc": average_precision_score(real, ranking),
            "specificity": _ratio(tn, tn + fp),
            "npv": _ratio(tn, tn + fn),
        }
        rows[label] = {m: values[m] for m in metrics}
    return pd.DataFrame.from_dict(rows, orient="index", columns=metrics).rename_axis("class")


def overall_metrics(y_true, y_pred, per_class: pd.DataFrame) -> dict[str, float]:
    """Accuracy and MCC are multiclass; the others are the plain average over classes (macro)."""
    result = {}
    for metric in per_class.columns:
        if metric == "accuracy":
            result["accuracy"] = float((np.asarray(y_true) == np.asarray(y_pred)).mean())
        elif metric == "mcc":
            result["mcc"] = float(matthews_corrcoef(y_true, y_pred))
        else:
            result[f"{metric}_macro"] = float(per_class[metric].mean())
    return result


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0
