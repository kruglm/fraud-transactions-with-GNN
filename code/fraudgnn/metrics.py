import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


def ranking(labels, scores):
    has_both = np.unique(labels).size == 2
    pr = precision_recall_curve(labels, scores) if labels.any() else None
    return {
        "roc_auc": float(roc_auc_score(labels, scores)) if has_both else None,
        "average_precision": float(average_precision_score(labels, scores)) if pr else None,
        "pr_auc_trapezoid": float(auc(pr[1], pr[0])) if pr else None,
    }


def validation_threshold(labels, scores):
    if not labels.any():
        return 0.5
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    # Choose the larger threshold in a tie.
    best = len(thresholds) - 1 - int(np.argmax(f1[:-1][::-1]))
    return float(thresholds[best])


def _at_threshold(labels, scores, threshold):
    predicted = scores >= threshold
    tp = int(np.sum(labels[predicted]))
    precision = tp / max(int(predicted.sum()), 1)
    recall = tp / max(int(labels.sum()), 1)
    return {
        "threshold": threshold, "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if tp else 0.0,
        "accuracy": float(np.mean(predicted == labels)),
    }


def evaluate(labels, scores, threshold, top_k):
    if not (len(labels) == len(scores) > 0 and np.isfinite(scores).all()):
        raise ValueError("Expected finite scores and aligned, nonempty labels")
    ranked = np.argsort(-scores, kind="stable")
    result = ranking(labels, scores)
    result["at_0_5"] = _at_threshold(labels, scores, 0.5)
    result["at_validation_threshold"] = _at_threshold(labels, scores, threshold)
    result["top_k"] = {}
    for k in top_k:
        if not isinstance(k, int) or k <= 0:
            raise ValueError("top_k requires positive integers")
        count = min(k, len(labels))
        tp = int(labels[ranked[:count]].sum())
        result["top_k"][str(k)] = {
            "evaluated": count, "precision": tp/count, "recall": tp/max(1, int(labels.sum())),
        }
    return result
