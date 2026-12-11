"""Audit strict historical relations using only training-period fraud labels."""

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from fraudgnn.adaptive_graph import AdaptiveGraphIndex, _recent
from fraudgnn.artifacts import PeakMemory, json_write
from fraudgnn.config import load_config
from fraudgnn.data import prepare
from fraudgnn.graph import TransactionGraph
from fraudgnn.history import HOUR


DAY = 24*HOUR


def quantiles(values):
    percentiles = (0, 25, 50, 75, 90, 95, 99, 100)
    if not len(values):
        return {f"p{p}": None for p in percentiles}
    return dict(zip((f"p{p}" for p in percentiles), np.percentile(values, percentiles).tolist()))


def exposure(group, degree, target_hits):
    positive = group & (degree > 0)
    degree_sum = int(degree[group].sum())
    hits = int(target_hits[group].sum())
    return {
        "target_transactions": int(group.sum()),
        "targets_with_history": int(positive.sum()),
        "historical_edges": degree_sum, "fraud_historical_edges": hits,
        "edge_weighted_fraud_rate": hits/degree_sum if degree_sum else None,
        "root_weighted_fraud_rate": float((target_hits[positive]/degree[positive]).mean()) if positive.any() else None,
    }


def degree_report(index, relation, roots, labels, weeks, fanout, high_degree, chunk_size):
    cutoff = index.cutoffs[roots]
    codes = relation.codes[roots]
    begin, end = relation.ranges(codes, cutoff, index.n)
    counts = end - begin
    observed = codes >= 0
    have_history = counts > 0
    entity_degree = np.unique(codes[observed], return_counts=True)[1]
    # Never index labels of rows outside the audit's training interval, even
    # though postings share an index with unlabelled prediction-time history.
    fraud_by_position = np.zeros(len(relation.postings), dtype=np.uint8)
    inside = (relation.postings >= roots[0]) & (relation.postings <= roots[-1])
    fraud_by_position[inside] = labels[relation.postings[inside]-roots[0]]
    prefix_fraud = np.r_[0, np.cumsum(fraud_by_position, dtype=np.int64)]
    hits = prefix_fraud[end] - prefix_fraud[begin]

    elapsed = []
    for start in range(0, len(roots), chunk_size):
        batch = slice(start, start+chunk_size)
        p, position = _recent(begin[batch], end[batch], fanout)
        elapsed.append(((index.times[roots[batch][p]]-index.times[relation.postings[position]])/HOUR).astype(np.float32))
    nearest = (index.times[roots[have_history]]-index.times[relation.postings[end[have_history]-1]])/HOUR
    farthest = (index.times[roots[have_history]]-index.times[relation.postings[begin[have_history]]])/HOUR
    period = {}
    for week in np.unique(weeks):
        member = weeks == week
        period[str(week)] = {
            "fraud_rate": float(labels[member].mean()),
            "fraud_targets": exposure(member & (labels == 1), counts, hits),
            "legitimate_targets": exposure(member & (labels == 0), counts, hits),
        }
    return {
        "distinct_entities_train": len(entity_degree), "entity_degree_train": quantiles(entity_degree),
        "historical_neighbors_all_past": quantiles(counts), "historical_edge_incidences": int(counts.sum()),
        "missing_targets_fraction": float(np.mean(~observed)), "targets_without_history_fraction": float(np.mean(~have_history)),
        "new_values_fraction_among_observed_targets": float(np.mean(~have_history[observed])) if observed.any() else None,
        "nearest_history_hours": quantiles(nearest), "farthest_history_hours": quantiles(farthest),
        "recent_sample_elapsed_hours": quantiles(np.concatenate(elapsed)), "high_past_degree_threshold": high_degree,
        "historical_edges_through_high_past_degree_fraction": (
            float(counts[counts >= high_degree].sum()/counts.sum()) if counts.sum() else None),
        "fraud_targets": exposure(labels == 1, counts, hits), "legitimate_targets": exposure(labels == 0, counts, hits),
        "week_from_train_start": period,
    }


def overlap_report(index, roots, fanout, chunk_size):
    n_types = len(index.relationship_names)
    cooccurrence = np.zeros((n_types, n_types), dtype=np.int64)
    exclusive = np.zeros(n_types, dtype=np.int64)
    unique_count = total = 0
    for start in range(0, len(roots), chunk_size):
        block = roots[start:start+chunk_size]
        cutoff = index.cutoffs[block]
        encodings = []
        for relation in index.relationships:
            begin, end = relation.ranges(relation.codes[block], cutoff, index.n)
            parent, positions = _recent(begin, end, fanout)
            encodings.append(parent*index.n + relation.postings[positions])
        packed = np.concatenate(encodings)
        unique, inverse = np.unique(packed, return_inverse=True)
        belongs = np.zeros((len(unique), n_types), dtype=np.int32)
        belongs[inverse, np.repeat(np.arange(n_types), [len(part) for part in encodings])] = 1
        cooccurrence += belongs.T @ belongs
        exclusive += belongs[belongs.sum(axis=1) == 1].sum(axis=0)
        unique_count += len(unique)
        total += len(packed)
    names = index.relationship_names
    selected = cooccurrence.diagonal()
    union = selected[:, None]+selected[None, :]-cooccurrence
    return {
        "sampling": "latest_per_relation", "fanout": fanout,
        "historical_edge_incidences": total, "unique_edges": unique_count,
        "unique_fraction": unique_count/total if total else None,
        "by_relation": {
            name: {"sampled_edges": int(selected[i]), "exclusive_edges": int(exclusive[i]),
                   "exclusive_fraction": float(exclusive[i]/selected[i]) if selected[i] else None}
            for i, name in enumerate(names)
        },
        "cross_relation_sampled_intersections": dict(zip(names, (dict(zip(names, row)) for row in cooccurrence.tolist()))),
        "cross_relation_sampled_jaccard": {
            name: {other: float(cooccurrence[i, j]/union[i, j]) if union[i, j] else None for j, other in enumerate(names)}
            for i, name in enumerate(names)
        },
    }


def audit_relations(dataset, graph, *, fanout=6, high_degree=512, chunk_size=4096):
    if any(type(value) is not int or value < 1 for value in (fanout, high_degree, chunk_size)):
        raise ValueError("Fanout, degree threshold and chunk size must be positive integers")
    start, stop = dataset.manifest["splits"]["train"]
    if start != 0:
        raise ValueError("The audit requires an initial training prefix")
    roots = np.arange(start, stop, dtype=np.int64)
    labels = dataset.labels[start:stop]
    if not len(roots) or not np.isin(labels, (0, 1)).all():
        raise ValueError("The audit requires a nonempty binary-label training prefix")
    weeks = 1+np.floor((dataset.times[roots]-dataset.times[roots[0]])/(7*DAY)).astype(np.int32)
    index = AdaptiveGraphIndex(dataset, graph, {"kind": "G0", "source_cap": fanout})
    return {
        "split": "train", "label_use": "retrospective audit only",
        "train_targets": len(roots), "fraud_targets": int(labels.sum()), "base_fraud_rate": float(labels.mean()),
        "cohort_sha256": hashlib.sha256(np.asarray(dataset.ids[roots], dtype="<i8").tobytes()).hexdigest(),
        "elapsed_sample": "latest positive-age neighbors per relation; exact nearest/farthest reported separately",
        "relations": {relation.name: degree_report(index, relation, roots, labels, weeks, fanout, high_degree, chunk_size)
                      for relation in index.relationships},
        "overlap": overlap_report(index, roots, fanout, chunk_size),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/adaptive_graph/profile.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--fanout", type=int, default=6)
    parser.add_argument("--high-degree", type=int, default=512)
    parser.add_argument("--chunk-size", type=int, default=4096)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.data_path is not None:
        config["data"]["path"] = str(args.data_path)
    if args.cache is not None:
        config["data"]["cache"] = str(args.cache)
    start = time.perf_counter()
    with PeakMemory() as memory:
        dataset, preparation = prepare(config)
        graph = TransactionGraph(dataset, config)
        report = audit_relations(dataset, graph, fanout=args.fanout, high_degree=args.high_degree, chunk_size=args.chunk_size)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    report.update({"dataset": dataset.manifest["dataset"], "data_sha256": dataset.manifest["sha256"],
                   "commit": commit, "preparation": preparation, "elapsed_s": time.perf_counter()-start,
                   "peak_rss_bytes": memory.rss})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_write(args.out, report)
    print(f"Audited {len(report['relations'])} relations across {report['train_targets']} training transactions")


if __name__ == "__main__":
    main()
