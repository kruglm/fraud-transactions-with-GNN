"""Check ranking sensitivity to sigmoid saturation using retained checkpoints."""
import argparse
import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import joblib
import numpy as np
import pandas as pd
import torch

from fraudgnn.artifacts import json_write
from fraudgnn.graph import history_features
from fraudgnn.hybrids import HybridStudy, frozen_inputs, prepare_stages
from fraudgnn.metrics import paired_ap_contrasts, ranking
from fraudgnn.models import GraphNet, TabularNet
from fraudgnn.relation_study import relation_view, relation_views
from fraudgnn.training import _batches, _target_rows, run_environment
from report import write_csv

RELATION_MODELS = ("plain_gnn", "risk_edges_gnn", "learned_gate", "mlp_risk_history")
RELATION_CONTRASTS = [("learned_gate", name) for name in RELATION_MODELS if name != "learned_gate"]
RELATION_CONTRASTS.append(("plain_gnn", "mlp_risk_history"))


def load_study(run):
    config = json.loads((run/"config.json").read_text())
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(config["deterministic"], warn_only=True)
    upstream, dataset, _ = prepare_stages(config)
    return HybridStudy(dataset, config, run, upstream), _target_rows(dataset, "test", config)


def predict_logits(study, rows, name, view):
    state = torch.load(study.output/f"{name}.pt", map_location="cpu", weights_only=True)
    config = state["config"]
    model_config = config["model"]
    prediction = study.output/f"{name}_test_predictions.csv.gz"
    if not prediction.exists() and name.startswith("alternate_cycle_"):
        prediction = study.output/"alternating_residual_test_predictions.csv.gz"
    if "logit" not in pd.read_csv(prediction, nrows=0):
        model_config["sampling"].update(strict_history=False, legacy_relation_fanout=True)
    model = (GraphNet(view, study.graph, model_config) if model_config["name"] == "gnn"
             else TabularNet(view, model_config))
    model.load_state_dict(state["state_dict"])
    return study.neural_predictor(model, config, lambda: view, output_logits=True)(rows)[0]


def replay_relation(study, rows):
    dataset = study.dataset
    with np.load(study.output/"prefix_risks.npz", allow_pickle=False) as archive:
        n = len(archive["ids"])
        if not np.array_equal(archive["ids"], dataset.ids[:n]) or rows[-1] >= n:
            raise ValueError(f"Risk replay cohort mismatch in {study.output}")
        risk = np.zeros((len(dataset.ids), 2), dtype=np.float32)
        risk[:n, 0] = archive["logit"]
        risk[:n, 1] = archive["score_model"] >= 0
    _, options = relation_views(dataset, history_features(dataset, study.graph), risk)
    return {name: predict_logits(study, rows, name, relation_view(dataset, **options[name]))
            for name in RELATION_MODELS}


def replay_alternating(study, rows):
    dataset, config = study.dataset, study.config["hybrid"]
    booster = joblib.load(study.output/"boost_A.pkl")
    extra, _ = frozen_inputs(booster, study.upstream, study.cut, len(dataset.ids),
                              study.threads, config["leaf_trees"])
    initial = extra[:, 0]
    residual = predict_logits(study, rows, "residual_gnn", replace(dataset, logit_offset=initial))
    trees = joblib.load(study.output/"alternate_residual_trees.pkl")
    updated = initial.copy()
    bound = config.get("cycle_clip")
    for tree in trees:
        for batch in _batches(rows, 8192):
            updated[batch] += config["cycle_step"]*tree.predict(study.raw(batch), num_threads=study.threads)
            if bound is not None:
                updated[batch] = initial[batch] + np.clip(updated[batch]-initial[batch], -bound, bound)
    view = replace(dataset, logit_offset=updated, residual_clip=bound)
    alternating = predict_logits(study, rows, f"alternate_cycle_{len(trees)}", view)
    return {"residual_gnn": residual, "alternating_residual": alternating}


def compare_predictions(study, rows, name, logits):
    original = pd.read_csv(study.output/f"{name}_test_predictions.csv.gz")
    dataset = study.dataset
    labels = dataset.labels[rows]
    if not np.array_equal(original.TransactionID, dataset.ids[rows]) or not np.array_equal(original.isFraud, labels):
        raise ValueError(f"Prediction replay cohort mismatch for {name} in {study.output}")
    probability = original.probability.to_numpy()
    if "logit" in original:
        from fraudgnn.metrics import calibrated_probabilities
        summary = json.loads((study.output/"research_summary.json").read_text())
        calibration = summary["models"][name]["val"]["calibration"]
        replay_probability = calibrated_probabilities(logits, calibration)
        if not np.allclose(logits, original.logit.to_numpy(), rtol=1e-6, atol=1e-6):
            raise ValueError(f"Replayed raw scores differ from {name} in {study.output}")
    else:
        probability = probability.astype(np.float32)
        replay_probability = torch.from_numpy(logits).to(study.config["resolved_device"]).sigmoid().cpu().numpy()
    max_error = float(np.max(np.abs(replay_probability-probability)))
    if max_error > 1e-6:
        raise ValueError(f"Replayed probabilities differ from {name} in {study.output} by {max_error:.3g}")
    one = probability == 1
    for space, values in (("probability_fp32", probability), ("logit", logits)):
        indices = np.argsort(-values, kind="stable")
        points = {f"precision@{k}": float(labels[indices[:k]].mean()) for k in study.config["evaluation"]["top_k"]}
        yield {"study": study.config["study"], "seed": study.config["seed"], "model": name, "score_space": space,
               "targets": len(rows), "probabilities_equal_to_one": int(one.sum()),
               "positives_at_probability_one": int(labels[one].sum()), "max_probability_replay_error": max_error,
               **ranking(labels, values), **points}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relation-runs", type=Path, required=True)
    parser.add_argument("--alternating-run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-repeats", type=int, default=5000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    metrics, intervals, manifest = [], [], []
    runs = [(run, replay_relation) for run in sorted(args.relation_runs.glob("seed_*"))]
    if args.alternating_run:
        runs.append((args.alternating_run, replay_alternating))
    if not runs:
        raise ValueError("No checkpoints were supplied for replay")
    for run, replay in runs:
        study, rows = load_study(run)
        scores = replay(study, rows)
        dataset, seed = study.dataset, study.config["seed"]
        metrics.extend(row for name, logits in scores.items() for row in compare_predictions(study, rows, name, logits))
        name = f"{study.config['study']}_seed_{seed}_logits.npz"
        np.savez_compressed(args.out/name, ids=dataset.ids[rows], **scores)
        with (args.out/name).open("rb") as stream:
            manifest.append({"path": name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                             "seed": seed, "study": study.config["study"],
                             "source_environment": json.loads((run/"environment.json").read_text()),
                             "environment": run_environment(study.config, study.config["resolved_device"])})
        if replay is replay_relation and args.bootstrap_repeats:
            for days in (.5, 1, 2, 7):
                contrasts = paired_ap_contrasts(dataset.labels[rows], scores, {pair: pair for pair in RELATION_CONTRASTS},
                                                dataset.times[rows], days*86400, args.bootstrap_repeats, seed)
                for (model, reference), result in contrasts.items():
                    bound = result.pop("interval_95") or [None, None]
                    intervals.append({"seed": seed, "model": model, "reference": reference, "block_days": days,
                                      "lo_95": bound[0], "hi_95": bound[1], **result})
        print(f"Replayed {len(scores)} test logits for {study.config['study']} seed {seed}", flush=True)
    write_csv(args.out/"logit_sensitivity.csv", metrics)
    write_csv(args.out/"logit_intervals.csv", intervals)
    json_write(args.out/"logit_manifest.json", manifest)


if __name__ == "__main__":
    main()
