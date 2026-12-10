"""Audit active parameters and optionally remove individual relations at inference."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from fraudgnn.artifacts import json_write
from fraudgnn.data import ARRAYS, Prepared
from fraudgnn.graph import TransactionGraph
from fraudgnn.history import temporal_history
from fraudgnn.metrics import ranking
from fraudgnn.models import build_neural
from fraudgnn.training import _infer_torch, stage_features


def distinct_nonpadding(columns):
    return sum(len(np.unique(column[column > 0])) for column in columns.T)


def load_inputs(run):
    config = json.loads((run/"config.json").read_text())
    summary = json.loads((run/"research_summary.json").read_text())
    cache = Path(config["data"]["cache"])/summary["preprocessing"]["stage_b"]["cache_key"]
    metadata = json.loads((cache/"manifest.json").read_text())
    dataset = Prepared(metadata, *(np.load(cache/f"{name}.npy", mmap_mode="r") for name in ARRAYS))
    graph = TransactionGraph(dataset, config)
    return config, summary, dataset, graph


def audit(run, config, summary, dataset, graph):
    with np.load(run/"transaction_ids.npz", allow_pickle=False) as archive:
        ids = archive["union"]
    order = np.argsort(dataset.ids)
    roots = order[np.searchsorted(dataset.ids, ids, sorter=order)]
    np.testing.assert_array_equal(dataset.ids[roots], ids)

    category_slots = sum(len(values)+1 for values in dataset.manifest["category_maps"].values())
    entity_slots = sum(size-1 for size in graph.embedding_sizes)
    root_categories = distinct_nonpadding(dataset.category[roots])
    root_entities = distinct_nonpadding(graph.entity_codes(roots))
    options = config["experiment"]["models"]["full"]["model"]
    fanout = options.get("temporal_fanout", config["model"]["temporal_fanout"])
    neighbors = graph.recent_neighbors(fanout)[roots]
    history_inputs = np.unique(np.r_[roots, neighbors[neighbors >= 0]])
    history_categories = distinct_nonpadding(dataset.category[history_inputs])
    unused_relations = int((~(neighbors >= 0).any(axis=(0, 2))).sum())

    counts = {}
    for model, entities, messages in (("root_only", False, False), ("entity_only", True, False),
                                      ("neighbors", False, True), ("full", True, True)):
        training = summary["models"][model]["training"]
        width = config["model"]["hidden"]
        used_categories = history_categories if messages else root_categories
        used_entities = root_entities if entities else 0
        unused = width*(category_slots-used_categories)
        if entities:
            unused += width*(entity_slots-used_entities)
        if messages:
            unused += unused_relations*(width**2+width)
        counts[model] = {
            "parameters": training["parameters"], "trainable_without_padding": training["trainable_parameters"],
            "structurally_active_on_train_inputs": training["trainable_parameters"]-unused,
            "active_tabular_one_hot_rows": used_categories, "active_entity_embedding_rows": used_entities,
        }
    return {"training_cohort": summary["cohorts"]["union"], "counts": counts}


def remove_relations(run, config, summary, dataset, graph):
    winner = config["experiment"]["selection_lock"]["graph"]["winner"]
    state = torch.load(run/f"{winner}.pt", map_location="cpu", weights_only=True)
    options = state["config"]
    device = options["resolved_device"]
    torch.set_num_threads(options["threads"])
    torch.use_deterministic_algorithms(options["deterministic"], warn_only=True)
    if options["model"].get("temporal_gate"):
        dataset = replace(dataset, relation_context=temporal_history(dataset, graph)[2])
    model = build_neural(dataset, graph, options["model"])
    model.load_state_dict(state["state_dict"])
    model.to(device)
    matrix, _ = stage_features(dataset, options)
    rows = dataset.rows("val", config["evaluation"]["max_targets"])
    with np.load(run/"transaction_ids.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(dataset.ids[rows], archive["val"])
    intact_ap = summary["models"][winner]["val"]["quality"]["average_precision"]
    audit = {}
    for mode in [None, *(name for name, _, _ in graph.relations)]:
        variant = options if mode is None else {**options, "model": {**options["model"],
                                                "masked_message_relations": [mode]}}
        predictions, _ = _infer_torch(model, dataset, graph, variant, rows, matrix, output_logits=True)
        ap = ranking(dataset.labels[rows], predictions)["average_precision"]
        if mode is None:
            np.testing.assert_allclose(ap, intact_ap, atol=1e-5, rtol=0)
        else:
            audit[mode] = {"masked_validation_ap": ap, "ap_loss": intact_ap-ap}
    return {"model": winner, "seed": summary["seed"], "intact_validation_ap": intact_ap,
            "validation_cohort": summary["cohorts"]["val"], "per_relation": audit}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--relation-ablation", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    inputs = load_inputs(args.run)
    with Path(__file__).open("rb") as source:
        audit_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    provenance = {
        "audit_source_sha256": audit_sha256,
        "checkpoint_environment": json.loads((args.run/"environment.json").read_text()),
    }
    json_write(args.out, {**provenance, **audit(args.run, *inputs)})
    if args.relation_ablation:
        json_write(args.relation_ablation, {**provenance, **remove_relations(args.run, *inputs)})
