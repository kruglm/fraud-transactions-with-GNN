"""Score the checkpointed A-only models and both validation-locked mixtures."""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from fraudgnn.artifacts import json_write
from fraudgnn.data import prepare
from fraudgnn.hybrids import HybridStudy, combine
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
    dataset, _ = prepare(config)
    if dataset.manifest["sha256"] != summary["data_sha256"]:
        raise ValueError("Replay must use the training run's data")
    args.output.mkdir(parents=True, exist_ok=False)
    study = HybridStudy(dataset, config, args.output)
    state = torch.load(run/"gnn_A.pt", map_location=config["resolved_device"], weights_only=True)
    net_config = state["config"]
    network = GraphNet(study.a, study.graph, net_config["model"]).to(config["resolved_device"])
    network.load_state_dict(state["state_dict"])
    graph_predictor = study.neural_predictor(network, net_config, lambda: dataset)
    boost_predictor = study.tree_predictor(joblib.load(run/"boost_A.pkl"), study.raw)
    models = summary["models"]
    weights = {space: models[f"blend_{space}"]["training"]["alpha_boost"] for space in ("probability", "logit")}
    json_write(args.output/"locked_weights.json", {"split": "val", "weights": weights})
    rows = dataset.rows("test", config["evaluation"].get("max_targets"))
    tree_score, tree_timing = boost_predictor(rows)
    graph_score, graph_timing = graph_predictor(rows)
    results = {}
    for space, alpha in weights.items():
        name = f"blend_{space}"

        def predict(_):
            return combine(tree_score, graph_score, alpha, space), {}

        score, test = study._evaluate(rows, predict, models[name]["val"])
        _write_predictions(args.output/f"{name}_test_predictions.csv.gz", dataset, rows, score)
        results[space] = {"alpha_boost": alpha, "quality": test["quality"],
                          "recall_at_validation_precision": test["recall_at_validation_precision"]}
    json_write(args.output/"blend_replay.json", {"seed": summary["seed"], "split": "test",
              "targets": len(rows), "models": results,
              "boost_inference": tree_timing, "graph_inference": graph_timing})


if __name__ == "__main__":
    main()
