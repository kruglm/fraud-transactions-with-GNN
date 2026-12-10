"""Verify exact training budgets, aligned scored cohorts, and prediction schema."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def verify(run, budget):
    with np.load(run/"transaction_ids.npz", allow_pickle=False) as archive:
        cohorts = dict(archive)
    if len(cohorts["A"])*2 != budget or len(cohorts["B"])*2 != budget:
        raise ValueError(f"{run}: label count differs from the requested A/B budget")
    if not np.array_equal(cohorts["union"], np.r_[cohorts["A"], cohorts["B"]]):
        raise ValueError(f"{run}: training contains a different A/B union")
    summary = json.loads((run/"research_summary.json").read_text())
    config = json.loads((run/"config.json").read_text())
    if set(config["experiment"]["selected_models"]) != set(summary["models"]):
        raise ValueError(f"{run}: missing or unexpected model in the summary")
    if "val" in cohorts and "test" in cohorts and np.intersect1d(cohorts["val"], cohorts["test"]).size:
        raise ValueError(f"{run}: validation and test cohorts intersect")
    for split, ids in cohorts.items():
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"{run}: duplicate ids in {split}")
        digest = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
        if digest != summary["cohorts"][split]["sha256_ordered_ids_int64_le"]:
            raise ValueError(f"{run}: cohort hash mismatch in {split}")
        if split in {"val", "test"} and np.intersect1d(ids, cohorts["union"]).size:
            raise ValueError(f"{run}: {split} overlaps training")
    evaluation_metadata = {}
    for name, result in summary["models"].items():
        if result["training_cohort"] != "union" or result["training"]["training_labels"] != budget:
            raise ValueError(f"{run}: {name} has a different training budget")
        kind = result["group"]
        if kind == "hybrid":
            checkpoints = (f"{name}_A.pt", f"{name}.pkl")
        else:
            checkpoints = (f"{name}.pt" if kind == "neural" else f"{name}.pkl",)
        if any(not (run/file).is_file() or (run/file).stat().st_size == 0 for file in checkpoints):
            raise ValueError(f"{run}: {name} has an incomplete checkpoint")
        for split in ("val", "test"):
            if split not in cohorts:
                continue
            with gzip.open(run/f"{name}_{split}_predictions.csv.gz", "rt", newline="") as stream:
                records = csv.DictReader(stream)
                if records.fieldnames != ["TransactionID", "TransactionDT", "isFraud", "logit", "probability"]:
                    raise ValueError(f"{run}: incorrect prediction schema")
                packed = [(int(r["TransactionID"]), float(r["TransactionDT"]), int(r["isFraud"]),
                           float(r["logit"]), float(r["probability"])) for r in records]
            data = np.asarray(packed, dtype=[("id", "<i8"), ("time", "f8"), ("label", "i1"), ("score", "f8"), ("p", "f8")])
            if (not np.array_equal(cohorts[split], data["id"]) or not np.isfinite(data["score"]).all()
                    or not np.isfinite(data["time"]).all() or np.any(np.diff(data["time"]) < 0)
                    or not np.isin(data["label"], [0, 1]).all()
                    or int(data["label"].sum()) != summary["cohorts"][split]["n_positive"]
                    or not ((data["p"] >= 0) & (data["p"] <= 1)).all()):
                raise ValueError(f"{run}: {name} produced a misaligned evaluation cohort")
            metadata = data[["time", "label"]]
            reference = evaluation_metadata.setdefault(split, metadata.copy())
            if not np.array_equal(metadata, reference):
                raise ValueError(f"{run}: {name} produced different times or labels for {split}")
    return len(summary["models"])


def verify_nested(root):
    phases = ("curve_16384", "curve_32768", "final", "curve_131072")
    budgets = (16384, 32768, 65536, 131072)
    lock = json.loads((root/"screening"/"selection.json").read_text())
    previous = None
    for phase, budget in zip(phases, budgets):
        paths = sorted((root/phase).glob("seed_*/transaction_ids.npz"))
        expected = range(42, 47) if phase == "final" else range(42, 45)
        if [path.parent.name for path in paths] != [f"seed_{seed}" for seed in expected]:
            raise ValueError(f"{phase}: expected seeds {list(expected)}")
        current = None
        for path in paths:
            config = json.loads((path.parent/"config.json").read_text())
            experiment = config["experiment"]
            if experiment["selection_lock"] != lock or experiment["budget"] != budget:
                raise ValueError(f"{path}: screening lock or configured budget changed")
            with np.load(path, allow_pickle=False) as archive:
                cohorts = {key: archive[key] for key in ("A", "B", "val", "test")}
            if len(cohorts["A"])*2 != budget or len(cohorts["B"])*2 != budget:
                raise ValueError(f"{path}: wrong budget")
            if current is None:
                current = cohorts
            elif any(not np.array_equal(cohorts[key], current[key]) for key in cohorts):
                raise ValueError(f"{path}: seed-dependent training or evaluation population")
        if previous is not None:
            if any(not np.isin(previous[key], current[key]).all() for key in ("A", "B")):
                raise ValueError(f"{phase}: smaller budget is not nested")
            if any(not np.array_equal(previous[key], current[key]) for key in ("val", "test")):
                raise ValueError(f"{phase}: evaluation cohorts change across label budgets")
        previous = current


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--budget", type=int)
    mode.add_argument("--nested", action="store_true")
    args = parser.parse_args()
    if args.nested:
        verify_nested(args.run)
        print("Verified exact nested budgets and evaluation cohorts across all seeds")
    else:
        print(f"Verified the cohorts and score schema of {verify(args.run, args.budget)} models")
