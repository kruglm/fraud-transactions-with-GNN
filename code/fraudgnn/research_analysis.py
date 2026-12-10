"""Paired error analysis and measured routing on chronological validation rows."""
import time

import numpy as np
from scipy.stats import spearmanr

from .artifacts import json_write
from .hybrids import combine_scores
from .metrics import ranked_indices, ranking, validation_threshold


def error_overlap(labels, left, right, budget, transaction_ids=None):
    count = min(int(budget), len(labels))
    if count < 1:
        raise ValueError("A review budget must be positive")
    a = np.zeros(len(labels), dtype=bool)
    b = a.copy()
    a[ranked_indices(left, transaction_ids)[:count]] = True
    b[ranked_indices(right, transaction_ids)[:count]] = True
    positive = labels == 1
    return {
        "budget": count, "n_fraud": int(positive.sum()), "both": int((positive & a & b).sum()),
        "boost_only": int((positive & a & ~b).sum()), "gnn_only": int((positive & b & ~a).sum()),
        "missed_both": int((positive & ~a & ~b).sum()),
        "alert_overlap": int((a & b).sum()), "false_positives_boost": int((a & ~positive).sum()),
        "false_positives_gnn": int((b & ~positive).sum()),
    }


def _descriptors(study, history, boost):
    rows = study.val
    historical_counts = history[rows, ::5]
    frequency = history[rows, 4::5]
    cutoff = validation_threshold(study.labels, boost)
    return {
        "incident_relations": (study.graph.nodes[rows] >= 0).sum(axis=1),
        "relations_with_history": (historical_counts > 0).sum(axis=1),
        "prior_relation_incidence": historical_counts.sum(axis=1),
        "mean_category_frequency": frequency.mean(axis=1),
        "missing_features": study.dataset.missing_count[rows],
        "new_fields_relative_to_A": (study.dataset.category[rows] == 0).sum(axis=1),
        "time": study.dataset.times[rows],
        "threshold_distance": np.abs(boost-cutoff),
    }


def analyze_pair(study, boost, gnn, history):
    descriptors = _descriptors(study, history, boost)
    report = {}
    for name, value in descriptors.items():
        edges = np.unique(np.quantile(value, [.25, .50, .75]))
        slices = np.searchsorted(edges, value, side="left")
        report[name] = []
        for i in np.unique(slices):
            mask = slices == i
            y = study.labels[mask]
            p_boost, p_gnn = boost[mask], gnn[mask]
            a, b = ranking(y, p_boost)["average_precision"], ranking(y, p_gnn)["average_precision"]
            report[name].append({
                "min": float(value[mask].min()), "max": float(value[mask].max()), "n": int(mask.sum()),
                "positives": int(y.sum()), "boost_ap": a, "gnn_ap": b,
                "delta_ap": b-a if a is not None and b is not None else None,
            })
    if np.ptp(boost) and np.ptp(gnn):
        pearson = float(np.corrcoef(boost, gnn)[0, 1])
        spearman = float(spearmanr(boost, gnn).statistic)
    else:
        pearson, spearman = None, None
    json_write(study.output/"complementarity.json", {
        "pearson": pearson, "spearman": spearman, "segments": report,
        "error_overlap": [error_overlap(study.labels, boost, gnn, k, study.dataset.ids[study.val])
                          for k in study.config["evaluation"]["top_k"]],
    })


def route_order(policy, boost, history, cutoff, rng):
    n = len(boost)
    if policy == "random":
        return rng.permutation(n)
    distance = np.abs(boost-cutoff)
    if policy == "uncertainty":
        return np.argsort(distance, kind="stable")
    if policy == "history":
        return np.argsort(-history, kind="stable")
    if policy == "combined":
        order_uncertainty = np.argsort(np.argsort(distance, kind="stable"))
        order_history = np.argsort(np.argsort(-history, kind="stable"))
        return np.argsort(order_uncertainty+order_history, kind="stable")
    raise ValueError(f"Unknown routing policy: {policy}")


def cascade(study, tree, graph, boost, graph_scores, history):
    rows, y = study.val, study.labels
    budgets = study.config["hybrid"]["budgets"]
    policies = study.config["hybrid"]["routes"]
    seed = study.config["seed"]
    cutoff = validation_threshold(y, boost)
    count_by_relation = history[rows, ::5].sum(axis=1)
    records = []
    for policy in policies:
        for budget in budgets:
            if not 0 <= budget <= 1:
                raise ValueError("Routing budgets must be in [0, 1]")
            start = time.perf_counter()
            early, _ = tree(rows)
            count = int(round(budget*len(rows)))
            order = route_order(policy, early, count_by_relation, cutoff, np.random.default_rng(seed))
            selected = np.sort(order[:count])
            result = early.copy()
            routing_s = time.perf_counter()-start
            gnn_s = 0.
            if count:
                tick = time.perf_counter()
                p, _ = graph(rows[selected])
                gnn_s = time.perf_counter()-tick
                result[selected] = combine_scores(early[selected], p, .5, "probability")
            records.append({
                "policy": policy, "budget": budget, "n": len(rows), "routed": count,
                "wall_s": time.perf_counter()-start, "tree_and_routing_s": routing_s, "graph_s": gnn_s,
                **ranking(y, result),
            })
    # Idealized labeling oracle ranks per-transaction reductions in log loss.
    p = combine_scores(boost, graph_scores, .5, "probability")
    signed = 2*y.astype(np.float64)-1
    gain = np.logaddexp(0, -signed*boost) - np.logaddexp(0, -signed*p)
    best = np.argsort(-gain, kind="stable")
    for budget in budgets:
        selected = best[:int(round(budget*len(rows)))]
        predictions = boost.copy()
        predictions[selected] = p[selected]
        records.append({"policy": "label_oracle_logloss", "budget": budget, "n": len(rows), "routed": len(selected),
                        "wall_s": None, "tree_and_routing_s": None, "graph_s": None, **ranking(y, predictions)})
    return records
