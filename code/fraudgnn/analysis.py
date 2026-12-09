"""Dataset and graph summaries computed without expanding the transaction projection."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .data import SPLITS


def _histogram(integers):
    values, frequency = np.unique(integers, return_counts=True)
    return {str(value): int(count) for value, count in zip(values, frequency)}


def _class_counts(labels):
    positive = int(labels.sum())
    return {"n": len(labels), "positive": positive, "negative": len(labels)-positive,
            "fraud_rate": positive/len(labels) if len(labels) else None}


def data_statistics(dataset, bins=20):
    n = len(dataset.ids)
    manifest = dataset.manifest
    time_bin_edges = np.linspace(dataset.times[0], dataset.times[-1], bins+1)
    bounds = np.searchsorted(dataset.times, time_bin_edges, side="left")
    bounds[-1] = n
    time = [
        {"start": float(a), "end": float(b), **_class_counts(dataset.labels[lo:hi])}
        for a, b, lo, hi in zip(time_bin_edges, time_bin_edges[1:], bounds, bounds[1:])
    ]
    categorical = {}
    for name, stats in manifest["category_stats"].items():
        novel = {
            split: {**values, "fraction_among_observed": values["new"]/values["observed"] if values["observed"] else None}
            for split, values in stats["novel"].items()
        }
        categorical[name] = {**stats, "novel": novel, "missing_fraction": stats["missing_count"]/n}
    numerical = {
        name: {**stats, "missing_fraction": stats["missing_count"]/n}
        for name, stats in manifest["numeric_stats"].items()
    }
    missing_cells = sum(s["missing_count"] for s in (*categorical.values(), *numerical.values()))
    total_features = len(categorical) + len(numerical)
    return {
        "dataset": manifest["dataset"], "source_sha256": manifest["sha256"],
        "transaction": _class_counts(dataset.labels),
        "source_features_excluding_ids_label_time": manifest["source_features"],
        "statistics_features_including_configured_time": total_features,
        "transformed_numeric_features": dataset.numeric.shape[1], "categorical_fields": dataset.category.shape[1],
        "one_hot_dimensions": dataset.numeric.shape[1] + sum(s["fit_cardinality"] + 1 for s in categorical.values()),
        "identity_rows": manifest["identity_rows"],
        "transactions_with_identity": manifest["transactions_with_identity"],
        "missing_fraction": missing_cells / (n*total_features) if total_features else None,
        "splits": {
            name: {**_class_counts(dataset.labels[dataset.rows(name)]),
                   "start": float(dataset.times[lo]), "end": float(dataset.times[hi-1])}
            for name in SPLITS for lo, hi in [manifest["splits"][name]]
        },
        "time_bins": time, "numeric": numerical, "categorical": categorical,
    }


def _label_pairs(degree, positives, prevalence):
    # int64 counts; pairs are unordered and weighted once per shared value in this relation.
    negatives = degree - positives
    p11 = int((positives*(positives-1)//2).sum())
    p00 = int((negatives*(negatives-1)//2).sum())
    p01 = int((positives*negatives).sum())
    total = p11 + p00 + p01
    endpoint_rate = (2*p11 + p01)/(2*total) if total else None
    agreement = (p11+p00)/total if total else None
    baseline = endpoint_rate**2 + (1-endpoint_rate)**2 if total else None
    given_fraud = (2*p11)/(2*p11+p01) if 2*p11+p01 else None
    return {
        "pairs": total, "both_fraud": p11, "both_legitimate": p00, "mixed": p01,
        "agreement": agreement, "mixed_fraction": p01/total if total else None,
        "fraud_rate_in_split": prevalence, "fraud_rate_at_pair_endpoint": endpoint_rate,
        "agreement_independent_matched_endpoint": baseline,
        "agreement_adjusted": (agreement-baseline)/(1-baseline) if total and baseline < 1 else None,
        "p_neighbor_fraud_given_fraud": given_fraud,
        "fraud_lift_vs_endpoint": given_fraud/endpoint_rate if given_fraud is not None and endpoint_rate else None,
    }


def graph_statistics(dataset, graph, scope, anchors=256, seed=42):
    if scope not in {"train", "all"} or anchors < 1:
        raise ValueError("Expected graph scope train/all and at least one projection anchor")
    limit = dataset.train_end if scope == "train" else graph.n
    labels = dataset.labels[:limit]
    tx_degree = np.count_nonzero(graph.nodes[:limit] >= 0, axis=1)
    per_relation, x_edges, y_edges = {}, [], []
    offset = limit
    for i, (name, _, missing) in enumerate(graph.relations):
        values = graph.nodes[:limit, i]
        rows = np.flatnonzero(values >= 0)
        groups = values[rows] - graph.offsets[i]
        counts = np.bincount(groups)
        existing = counts > 0
        mapping = np.cumsum(existing) - 1
        x_edges.append(rows.astype(np.int32))
        y_edges.append((offset + mapping[groups]).astype(np.int32))
        offset += int(existing.sum())
        relation = {
            "vertices": int(existing.sum()), "edges_forward": len(rows), "edges_reverse": len(rows),
            "missing_policy": missing, "missing_vertex_degree": (
                int(counts[0]) if missing == "node" and np.any(dataset.entities[:limit, i] < 0) else 0
            ),
            "category_degree": _histogram(counts[existing]),
            "projected_relation_neighbors_per_transaction": _histogram(
                np.bincount(rows, weights=counts[groups]-1, minlength=limit).astype(np.int64)
            ),
        }
        if scope == "train":
            positives = np.bincount(groups, weights=labels[rows], minlength=len(counts)).astype(np.int64)
            relation["label_agreement"] = _label_pairs(counts, positives, float(labels.mean()))
        per_relation[name] = relation

    rows = np.concatenate(x_edges) if x_edges else np.empty(0, dtype=np.int32)
    cols = np.concatenate(y_edges) if y_edges else np.empty(0, dtype=np.int32)
    matrix = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(offset, offset)).tocsr()
    n_components, components = connected_components(matrix, directed=False, return_labels=True)
    component_sizes = np.bincount(components)
    transaction_component_sizes = np.bincount(components[:limit])

    rng = np.random.default_rng(seed)
    anchors = min(anchors, limit)
    sample = np.arange(limit) if anchors == limit else rng.choice(limit, anchors, replace=False)
    marks = np.zeros(limit, dtype=np.int32)
    projection = np.zeros(anchors, dtype=np.int64)
    for position, transaction in enumerate(sample):
        for i, node in enumerate(graph.nodes[transaction]):
            if node < 0:
                continue
            group = node - graph.offsets[i]
            lo, hi = graph.starts[i][group:group+2]
            posting = graph.postings[i][lo:hi]
            posting = posting[:np.searchsorted(posting, limit)]
            marks[posting] = position + 1
        marks[transaction] = 0
        projection[position] = np.count_nonzero(marks == position + 1)

    return {
        "scope": scope, "vertices": offset, "transactions": limit, "directed_edges": 2*len(rows),
        "isolated_transactions": int((tx_degree == 0).sum()), "isolated_fraction": float((tx_degree == 0).mean()),
        "transaction_degree_one_direction": _histogram(tx_degree),
        "components": n_components, "component_sizes": _histogram(component_sizes),
        "component_transaction_counts": _histogram(transaction_component_sizes),
        "largest_component": int(component_sizes.max()),
        "projected_union_neighbors": {
            "anchors": anchors, "seed": seed, "exact_population": anchors == limit,
            "histogram": _histogram(projection), "quantiles": dict(zip(
                ("q0", "q25", "q50", "q75", "q95", "q100"), np.quantile(projection, [0, .25, .5, .75, .95, 1]).tolist(),
            )),
        },
        "relations": per_relation,
    }
