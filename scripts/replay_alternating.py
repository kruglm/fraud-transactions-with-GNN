"""Evaluate saved alternating checkpoints on validation before and after the tree update."""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import json

import joblib
import numpy as np
import torch

from fraudgnn.artifacts import json_write
from fraudgnn.boosting import boost_input
from fraudgnn.hybrids import prepare_stages
from fraudgnn.graph import TransactionGraph
from fraudgnn.metrics import ranking
from fraudgnn.models import GraphNet
from fraudgnn.training import _infer_torch, stage_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    run = args.run
    config = json.loads((run/"config.json").read_text())
    device = args.device or config["resolved_device"]
    config["resolved_device"] = device
    config["train"]["cache_features_on_device"] = device == "cuda"
    config["train"]["precision"] = "fp32"
    torch.set_num_threads(config["threads"])
    upstream, dataset, _ = prepare_stages(config)
    graph = TransactionGraph(dataset, config)
    rows = dataset.rows("val", config["evaluation"].get("max_targets"))
    store, _ = stage_features(dataset, config)
    values = boost_input(dataset, None, rows, "lightgbm")
    booster = joblib.load(run/"boost_A.pkl")
    trees = joblib.load(run/"alternate_residual_trees.pkl")
    step = config["hybrid"]["cycle_step"]
    labels = dataset.labels[rows]
    offsets = np.zeros(len(dataset.ids), dtype=np.float32)
    offsets[rows] = booster.predict(boost_input(upstream, None, rows, "lightgbm"),
                                    raw_score=True, num_threads=config["threads"])
    initial = offsets[rows].copy()
    bound = config["hybrid"].get("cycle_clip")
    summary = json.loads((run/"research_summary.json").read_text())
    legacy = "calibration" not in summary["models"]["alternating_residual"]["val"]
    scores = [{"cycle": 0, "phase": "boost_only", **ranking(labels, initial)}]
    for cycle, tree in enumerate(trees, 1):
        state = torch.load(run/f"alternate_cycle_{cycle}.pt", map_location=device, weights_only=True)
        if legacy:
            config["model"]["sampling"].update(strict_history=False, legacy_relation_fanout=True)
        model = GraphNet(dataset, graph, state["config"]["model"]).to(device)
        model.load_state_dict(state["state_dict"])
        for phase in ("after_gnn", "after_tree"):
            if phase == "after_tree":
                offsets[rows] += step*tree.predict(values, num_threads=config["threads"])
                if bound is not None:
                    offsets[rows] = initial + np.clip(offsets[rows]-initial, -bound, bound)
            view = replace(dataset, logit_offset=offsets, residual_clip=bound)
            output, timing = _infer_torch(model, view, graph, config, rows, store, warmup=True, output_logits=True)
            scores.append({"cycle": cycle, "phase": phase, **ranking(labels, output),
                           "validation_inference_s": timing["total_s"]})
    json_write(args.output, {"split": "val", "targets": len(rows), "stages": scores})


if __name__ == "__main__":
    main()
