import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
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


def ranked_indices(scores, transaction_ids=None):
    if transaction_ids is None:
        return np.argsort(-scores, kind="stable")
    return np.lexsort((transaction_ids, -scores))


def fit_calibration(labels, scores):
    """Fit a monotone Platt transform on validation scores."""
    prevalence = np.clip(labels.mean(), 1e-8, 1-1e-8)
    if not labels.min() < labels.max() or np.ptp(scores) == 0:
        return {"slope": 0.0, "intercept": float(np.log(prevalence/(1-prevalence)))}
    fit = LogisticRegression(solver="lbfgs", max_iter=500).fit(scores.reshape(-1, 1), labels)
    if fit.coef_[0, 0] <= 0:
        return {"slope": 0.0, "intercept": float(np.log(prevalence/(1-prevalence)))}
    return {"slope": float(fit.coef_[0, 0]), "intercept": float(fit.intercept_[0])}


def calibrated_probabilities(scores, calibration):
    return expit(scores.astype(np.float64) * calibration["slope"] + calibration["intercept"])


def prediction_scores(frame):
    """Read ranking scores from current files and legacy probability-only files."""
    return frame["logit" if "logit" in frame else "probability"].to_numpy()


def evaluate(labels, scores, threshold, top_k, probabilities=None, transaction_ids=None):
    if not (len(labels) == len(scores) > 0 and np.isfinite(scores).all()):
        raise ValueError("Expected finite scores and aligned, nonempty labels")
    probabilities = scores if probabilities is None else probabilities
    ranked = ranked_indices(scores, transaction_ids)
    result = ranking(labels, scores)
    result.update(calibration_errors(labels, probabilities))
    result["at_0_5"] = _at_threshold(labels, probabilities, 0.5)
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
    return paired_ap_intervals(labels, {"lhs": lhs, "rhs": rhs}, "rhs", times, block_seconds, repeats, seed)["lhs"]


def _resampled_ap(labels, scores, block, counts):
    # Score order is unchanged by resampling. Use block multiplicities at every tie endpoint.
    order = np.argsort(-scores, kind="stable")
    ordered_score = scores[order]
    sorted_block = block[order]
    positives = np.flatnonzero(labels[order])
    group_ends = np.r_[np.flatnonzero(np.diff(ordered_score)), len(order)-1]
    at_positive = group_ends[np.searchsorted(group_ends, positives)]
    positives_at_stop = np.searchsorted(positives, at_positive, side="right") - 1
    positive_blocks = sorted_block[positives]
    n_blocks = counts.shape[1]
    max_sample_rows = n_blocks * int(np.bincount(block).max())
    # For modest block counts, multiply with prefix counts only at positive
    # endpoints. These sums of integers are exact in float32 up to 2**24.
    use_prefix_counts = n_blocks * len(positives) <= 2_000_000 and max_sample_rows <= 2**24
    if use_prefix_counts:
        depth_by_block = np.empty((n_blocks, len(positives)), dtype=np.float32)
        hits_by_block = np.empty_like(depth_by_block)
        for index in range(n_blocks):
            positions = np.flatnonzero(sorted_block == index)
            hits = positives[positive_blocks == index]
            depth_by_block[index] = np.searchsorted(positions, at_positive, side="right")
            hits_by_block[index] = np.searchsorted(hits, at_positive, side="right")
    output = np.empty(len(counts))
    for start in range(0, len(counts), 32):
        sample = counts[start:start+32]
        pos_weights = sample[:, positive_blocks]
        if use_prefix_counts:
            multiplicity = sample.astype(np.float32)
            true_positives = multiplicity @ hits_by_block
            depths = multiplicity @ depth_by_block
        else:
            true_positives = np.cumsum(pos_weights, axis=1)[:, positives_at_stop]
            depths = np.cumsum(sample[:, sorted_block], axis=1)[:, at_positive]
        precisions = np.divide(true_positives, depths, dtype=np.float64,
                               out=np.zeros_like(depths, dtype=float), where=depths > 0)
        n_positive = pos_weights.sum(axis=1)
        output[start:start+len(sample)] = np.divide(
            (precisions*pos_weights).sum(axis=1), n_positive,
            out=np.full(len(sample), np.nan), where=n_positive > 0,
        )
    return output


def paired_ap_intervals(labels, probabilities, reference, times, block_seconds=86400, repeats=5000, seed=42):
    pairs = {name: (name, reference) for name in probabilities if name != reference}
    return paired_ap_contrasts(labels, probabilities, pairs, times, block_seconds, repeats, seed)


def paired_ap_contrasts(labels, probabilities, contrasts, times, block_seconds=86400, repeats=5000, seed=42):
    effects = {key: ((model, 1), (reference, -1)) for key, (model, reference) in contrasts.items()}
    return paired_ap_effects(labels, probabilities, effects, times, block_seconds, repeats, seed)


def paired_ap_effects(labels, scores, effects, times, block_seconds=86400, repeats=5000, seed=42):
    """Use the same block draws and each model's AP samples across all contrasts."""
    if block_seconds <= 0 or repeats < 1 or len(labels) != len(times) or not labels.any():
        raise ValueError("Bootstrap requires a positive block duration, replicates and aligned positive observations")
    if not np.isfinite(times).all() or any(len(score) != len(labels) or not np.isfinite(score).all()
                                           for score in scores.values()):
        raise ValueError("Bootstrap requires aligned finite timestamps and scores")
    _, block = np.unique(np.floor((times-times.min())/block_seconds), return_inverse=True)
    n_blocks = int(block.max()) + 1
    rng = np.random.default_rng(seed)
    drawn = rng.integers(n_blocks, size=(repeats, n_blocks))
    counts = np.zeros_like(drawn, dtype=np.int32)
    np.add.at(counts, (np.arange(repeats)[:, None], drawn), 1)
    names = {name for terms in effects.values() for name, _ in terms}
    replicates = {name: _resampled_ap(labels, scores[name], block, counts) for name in names}
    estimates = {name: average_precision_score(labels, scores[name]) for name in names}
    results = {}
    for key, terms in effects.items():
        delta = sum(coefficient*replicates[name] for name, coefficient in terms)
        finite = delta[np.isfinite(delta)]
        results[key] = {
            "ap_delta": float(sum(coefficient*estimates[name] for name, coefficient in terms)),
            "interval_95": np.quantile(finite, [.025, .975]).tolist() if n_blocks > 1 and len(finite) else None,
            "blocks": n_blocks, "block_seconds": block_seconds, "replicates": len(finite),
        }
        if n_blocks > 1 and len(finite):
            tails = min(np.count_nonzero(finite <= 0), np.count_nonzero(finite >= 0))
            results[key]["p_value_block"] = min(1.0, 2*(tails+1)/(len(finite)+1))
    return results
