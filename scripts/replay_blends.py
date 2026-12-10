"""Score the checkpointed A-only models and both validation-locked mixtures."""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from fraudgnn.artifacts import json_write
from fraudgnn.hybrids import HybridStudy, combine_scores, prepare_stages
from fraudgnn.metrics import calibrated_probabilities
from fraudgnn.models import GraphNet
from fraudgnn.training import _write_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    config = json.loads((run/"config.json").read_text())
    summary = json.loads((run/"research_summary.json").read_text())
    if config["resolved_device"] == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(config["deterministic"], warn_only=True)
    upstream, dataset, _ = prepare_stages(config)
    if dataset.manifest["sha256"] != summary["data_sha256"]:
        raise ValueError("Replay must use the training run's data")
    args.output.mkdir(parents=True, exist_ok=False)
    study = HybridStudy(dataset, config, args.output, upstream)
    state = torch.load(run/"gnn_A.pt", map_location=config["resolved_device"], weights_only=True)
    net_config = state["config"]
    models = summary["models"]
    legacy = "calibration" not in models["blend_logit"]["val"]
    if legacy:
        net_config["model"]["sampling"].update(strict_history=False, legacy_relation_fanout=True)
    network = GraphNet(study.a, study.a_graph, net_config["model"]).to(config["resolved_device"])
    network.load_state_dict(state["state_dict"])
    graph_predictor = study.neural_predictor(network, net_config, study.upstream_view, graph=study.a_graph)
    boost_predictor = study.tree_predictor(joblib.load(run/"boost_A.pkl"), study.upstream_raw)
    weights = {space: models[f"blend_{space}"]["training"]["alpha_boost"] for space in ("probability", "logit")}
    json_write(args.output/"locked_weights.json", {"split": "val", "weights": weights})
    rows = dataset.rows("test", config["evaluation"].get("max_targets"))
    tree_score, tree_timing = boost_predictor(rows)
    graph_score, graph_timing = graph_predictor(rows)
    results = {}
    for space, alpha in weights.items():
        name = f"blend_{space}"

        def predict(_):
            return combine_scores(tree_score, graph_score, alpha, space), {}

        reference = models[name]["val"]
        if legacy:
            def threshold(value):
                if value is None:
                    return None
                p = np.clip(value, 1e-12, 1-1e-12)
                return float(np.log(p)-np.log1p(-p))
            reference = {**reference, "threshold": threshold(reference["threshold"]),
                         "operating_thresholds": {k: threshold(v) for k, v in reference["operating_thresholds"].items()},
                         "calibration": {"slope": 1., "intercept": 0.}}
        score, test = study._evaluate(rows, predict, reference)
        _write_predictions(args.output/f"{name}_test_predictions.csv.gz", dataset, rows, score,
                           calibrated_probabilities(score, test["calibration"]))
        results[space] = {"alpha_boost": alpha, "quality": test["quality"],
                          "recall_at_validation_precision": test["recall_at_validation_precision"]}
    json_write(args.output/"blend_replay.json", {"seed": summary["seed"], "split": "test",
              "targets": len(rows), "models": results,
              "boost_inference": tree_timing, "graph_inference": graph_timing})


if __name__ == "__main__":
    main()
