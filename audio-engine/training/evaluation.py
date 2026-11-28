"""Recording-level evaluation and model selection.

Windows are only an implementation detail of feature extraction: every metric is
computed per RECORDING (window probabilities are averaged per file), because that is
what the API returns. The class "abnormal" (label 1) is the pathological class.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

SELECTION_METRIC = "recall_pathological"


def aggregate_by_file(proba: np.ndarray, y: np.ndarray, file_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean window probability and the label of each recording."""
    unique_ids = np.unique(file_ids)
    labels = np.array([y[file_ids == i][0] for i in unique_ids])
    probabilities = np.array([proba[file_ids == i].mean() for i in unique_ids])
    return labels, probabilities


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    """Metrics for one fold. Confusion matrix layout: [[tn, fp], [fn, tp]]."""
    y_pred = (proba >= threshold).astype(int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    def ratio(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    precision = ratio(tp, tp + fp)
    metrics = {
        "recall_pathological": recall,
        "specificity": specificity,
        "precision_pathological": precision,
        "f1_pathological": ratio(2 * precision * recall, precision + recall) if precision + recall else 0.0,
        "accuracy": ratio(tp + tn, len(y_true)),
        "balanced_accuracy": (recall + specificity) / 2,
        "confusion": [[tn, fp], [fn, tp]],
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, proba))
    return metrics


def summarize_folds(fold_metrics: list[dict]) -> dict:
    """Mean/std of every scalar metric over the folds, plus the summed confusion matrix."""
    summary: dict = {}
    scalar_keys = [key for key in fold_metrics[0] if key != "confusion"]
    for key in scalar_keys:
        values = [m[key] for m in fold_metrics if key in m]
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
    summary["confusion"] = np.sum([m["confusion"] for m in fold_metrics], axis=0).tolist()
    return summary


def select_best(summaries: dict[str, dict], min_specificity: float = 0.5) -> tuple[str, str]:
    """Pick the model with the highest mean pathological recall.

    A model that flags everything as pathological has perfect recall and is useless,
    so candidates must keep a mean specificity of at least `min_specificity`.
    If none qualifies, fall back to the best balanced accuracy.
    Returns (model name, human-readable reason).
    """
    if not summaries:
        raise ValueError("no models to select from")
    eligible = {n: s for n, s in summaries.items() if s["specificity_mean"] >= min_specificity}
    if eligible:
        best = max(eligible, key=lambda n: (eligible[n][f"{SELECTION_METRIC}_mean"], eligible[n]["specificity_mean"]))
        reason = f"highest mean {SELECTION_METRIC} among models with specificity >= {min_specificity}"
        return best, reason
    best = max(summaries, key=lambda n: summaries[n]["balanced_accuracy_mean"])
    return best, f"no model reached specificity >= {min_specificity}; chose the best balanced accuracy"
