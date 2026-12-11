"""Measure held-out sensitivity to removing one relation from a fixed finalist."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from fraudgnn.artifacts import json_write
from fraudgnn.config import merge
from fraudgnn.graph import TransactionGraph
from fraudgnn.hybrids import prepare_stages
from fraudgnn.metrics import ranking
from fraudgnn.models import build_neural
from fraudgnn.training import _infer_torch, run_environment, stage_features, validation_window_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="neighbor_only")
    args = parser.parse_args()
    summary = json.loads((args.run/"research_summary.json").read_text())
    saved = torch.load(args.run/f"{args.model}.pt", map_location="cpu", weights_only=True)
    config = saved["config"]
    if config["model"].get("architecture") != "neighborhood" or not config["model"]["temporal_depth"]:
        raise ValueError("The finalist must use a temporal neighborhood")
    if config["experiment"]["models"][args.model].get("features", "raw") != "raw":
        raise ValueError("This intervention expects the finalist's raw input view")
    device = config["resolved_device"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(config["deterministic"], warn_only=True)
    _, data, _ = prepare_stages(config)
    if data.manifest["sha256"] != summary["data_sha256"]:
        raise ValueError("The evaluation data differ from the original run")
    graph = TransactionGraph(data, config)
    model = build_neural(data, graph, config["model"]).to(device).eval()
    model.load_state_dict(saved["state_dict"])
    store, _ = stage_features(data, config)
    windows = {name: validation_window_rows(data, *bounds)
               for name, bounds in config["evaluation"]["validation_windows"].items()}
    with np.load(args.run/"transaction_ids.npz", allow_pickle=False) as archive:
        if any(not np.array_equal(data.ids[rows], archive[name]) for name, rows in windows.items()):
            raise ValueError("Held-out evaluation windows differ from the original IDs")
    rows = np.concatenate(list(windows.values()))
    archived = pd.read_csv(args.run/f"{args.model}_val_predictions.csv.gz", usecols=["TransactionID", "logit"])
    positions = pd.Index(archived.TransactionID).get_indexer(data.ids[rows])
    if np.any(positions < 0):
        raise ValueError("The archived prediction file does not cover both held-out windows")
    archived_logits = archived.logit.to_numpy()[positions]
    names = [name for name, _, _ in graph.relations]
    probes = {"unmasked": [], **{name: [name] for name in names}}
    for label, prefix in (("cards", "card"), ("addresses", "addr"), ("emails", ("P_email", "R_email"))):
        probe = [name for name in names if name.startswith(prefix)]
        if len(probe) > 1:
            probes[label] = probe
    output = []
    reference = {}
    replay_error = None
    for probe, removed in probes.items():
        variant = merge(config, {"model": {"masked_message_relations": removed}})
        scores, timing = _infer_torch(model, data, graph, variant, rows, store, warmup=True, output_logits=True)
        if probe == "unmasked":
            replay_error = float(np.max(np.abs(scores-archived_logits)))
            if replay_error > 2e-3:
                raise ValueError(f"Unmasked inference differs from the archived logits by up to {replay_error:.6f}")
        groups = {**windows, "both_holdouts": rows}
        for name, members in groups.items():
            positions = np.searchsorted(rows, members)
            labels = data.labels[members]
            ap = ranking(labels, scores[positions])["average_precision"]
            if probe == "unmasked":
                reference[name] = ap
            gain = reference[name]-ap if reference[name] is not None and ap is not None else None
            output.append({"probe": probe, "removed": removed, "window": name, "average_precision": ap,
                           "ap_drop": gain, "n": len(labels), "n_positive": int(labels.sum()),
                           "inference_s_both_holdouts": timing["total_s"]})
        print(probe, output[-1]["average_precision"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_write(args.out, {"model": args.model, "seed": config["seed"], "best_epoch": saved["epoch"],
                          "data_sha256": summary["data_sha256"], "environment": run_environment(config, device),
                          "max_abs_logit_replay_error": replay_error,
                          "cohorts": {name: summary["cohorts"][name] for name in windows}, "results": output})


if __name__ == "__main__":
    main()
