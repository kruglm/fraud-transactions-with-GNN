"""Count structurally active trainable parameters in the four factorial models."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from fraudgnn.artifacts import json_write
from fraudgnn.data import ARRAYS, Prepared
from fraudgnn.graph import TransactionGraph


def distinct_nonpadding(columns):
    return sum(len(np.unique(column[column > 0])) for column in columns.T)


def audit(run):
    config = json.loads((run/"config.json").read_text())
    summary = json.loads((run/"research_summary.json").read_text())
    cache = Path(config["data"]["cache"])/summary["preprocessing"]["stage_b"]["cache_key"]
    metadata = json.loads((cache/"manifest.json").read_text())
    dataset = Prepared(metadata, *(np.load(cache/f"{name}.npy", mmap_mode="r") for name in ARRAYS))
    graph = TransactionGraph(dataset, config)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    json_write(args.out, audit(args.run))
