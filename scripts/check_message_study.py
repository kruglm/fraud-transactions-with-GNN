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
    for split, ids in cohorts.items():
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"{run}: duplicate ids in {split}")
        digest = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
        if digest != summary["cohorts"][split]["sha256_ordered_ids_int64_le"]:
            raise ValueError(f"{run}: cohort hash mismatch in {split}")
        if split in {"val", "test"} and np.intersect1d(ids, cohorts["union"]).size:
            raise ValueError(f"{run}: {split} overlaps training")
    for name, result in summary["models"].items():
        if result["training_cohort"] != "union" or result["training"]["training_labels"] != budget:
            raise ValueError(f"{run}: {name} has a different training budget")
        for split in ("val", "test"):
            if split not in cohorts:
                continue
            with gzip.open(run/f"{name}_{split}_predictions.csv.gz", "rt", newline="") as stream:
                records = csv.DictReader(stream)
                if records.fieldnames != ["TransactionID", "TransactionDT", "isFraud", "logit", "probability"]:
                    raise ValueError(f"{run}: incorrect prediction schema")
                packed = [(int(r["TransactionID"]), float(r["logit"]), float(r["probability"])) for r in records]
            data = np.asarray(packed, dtype=[("id", "<i8"), ("score", "f8"), ("p", "f8")])
            if (not np.array_equal(cohorts[split], data["id"]) or not np.isfinite(data["score"]).all()
                    or not ((data["p"] >= 0) & (data["p"] <= 1)).all()):
                raise ValueError(f"{run}: {name} produced a misaligned evaluation cohort")
    return len(summary["models"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    print(f"Verified the cohorts and score schema of {verify(args.run, args.budget)} models")
