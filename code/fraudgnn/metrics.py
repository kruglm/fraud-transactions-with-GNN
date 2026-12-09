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
    result.update(calibration_errors(labels, scores))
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


def calibration_errors(labels, scores, bins=10):
    """Brier score and ECE with equally spaced probability bins."""
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("Calibration requires probabilities in [0, 1]")
    group = np.minimum((scores*bins).astype(np.intp), bins-1)
    observed = np.bincount(group, weights=labels, minlength=bins)
    predicted = np.bincount(group, weights=scores, minlength=bins)
    return {"brier": float(np.mean((labels-scores)**2)),
            "ece": float(np.abs(observed-predicted).sum()/len(labels))}


def precision_operating_points(labels, scores, targets):
    """Select the highest-recall feasible cutoff using validation labels only."""
    p, r, thresholds = precision_recall_curve(labels, scores)
    points = {}
    for target in targets:
        if not 0 < target <= 1:
            raise ValueError("Target precision must be in (0, 1]")
        feasible = np.flatnonzero((p[:-1] >= target) & (r[:-1] > 0))
        best = feasible[np.argmax(r[feasible])] if len(feasible) else None
        points[str(target)] = float(thresholds[best]) if best is not None else None
    return points


def evaluate_operating_points(labels, scores, points):
    return {
        target: _at_threshold(labels, scores, threshold) if threshold is not None
        else {"threshold": None, "precision": None, "recall": 0.0, "f1": 0.0, "accuracy": None}
        for target, threshold in points.items()
    }


def paired_block_bootstrap(labels, lhs, rhs, times, block_seconds=86400, repeats=200, seed=42):
    """Percentile interval for AP difference, resampling whole time blocks."""
    if block_seconds <= 0 or repeats < 1:
        raise ValueError("Bootstrap block duration and repeats must be positive")
    key = np.floor((times-times.min())/block_seconds)
    edges = np.r_[0, np.flatnonzero(np.diff(key))+1, len(times)]
    blocks = [np.arange(a, b) for a, b in zip(edges, edges[1:])]
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(repeats):
        ids = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        if labels[ids].any():
            estimates.append(average_precision_score(labels[ids], lhs[ids]) - average_precision_score(labels[ids], rhs[ids]))
    return {
        "ap_delta": float(average_precision_score(labels, lhs)-average_precision_score(labels, rhs)),
        "interval_95": np.quantile(estimates, [.025, .975]).tolist() if len(blocks) > 1 and estimates else None,
        "blocks": len(blocks), "block_seconds": block_seconds, "replicates": len(estimates),
    }
