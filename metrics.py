import numpy as np
from sklearn.metrics import auc, precision_recall_curve


def pr_auc(y_true, probability):
    """Trapezoidal area under the precision-recall curve."""
    y = np.asarray(y_true)
    if len(np.unique(y)) < 2:
        return float("nan")
    precision, recall, _ = precision_recall_curve(y, probability)
    return float(auc(recall, precision))


def spatial_auc(probability, area, labels):
    """Integrate the hit curve on the study's 201 equally spaced area budgets."""
    probability, area, labels = map(np.asarray, (probability, area, labels))
    if not (len(probability) == len(area) == len(labels)) or labels.sum() <= 0:
        raise ValueError("Invalid spatial inputs")
    order = np.lexsort((np.arange(len(probability)), -probability))
    cumulative = np.cumsum(area[order]) / float(area.sum())
    hits = np.cumsum(labels[order] == 1)
    budgets = np.linspace(0.0, 1.0, 201)
    count = np.searchsorted(cumulative, budgets, side="right")
    count[-1] = len(order)
    pod = np.zeros(len(budgets))
    mask = count > 0
    pod[mask] = hits[count[mask] - 1] / labels.sum()
    return float(auc(budgets, pod))
