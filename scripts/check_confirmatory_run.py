"""Verify exact label budgets and artifact alignment in a completed matched run."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def verify(directory, test_targets=None):
    summary = json.loads((directory/"research_summary.json").read_text())
    with np.load(directory/"transaction_ids.npz", allow_pickle=False) as archive:
        cohorts = dict(archive)
    stages = summary["stage_fit_end"]
    if stages["A"] != summary["first_stage_cut"] or stages["B"] != summary["outer_splits"]["train"][1]:
        raise ValueError(f"Training fit boundaries are incorrect in {directory}")
    if len(np.intersect1d(cohorts["A"], cohorts["B"])) or not np.array_equal(
        cohorts["union"], np.concatenate((cohorts["A"], cohorts["B"])),
    ):
        raise ValueError(f"The population union is not exact in {directory}")
    for name, ids in cohorts.items():
        stored = summary["cohorts"][name]
        if len(np.unique(ids)) != stored["n_unique"] or any(
            hashlib.sha256(values.astype("<i8").tobytes()).hexdigest() != stored[key]
            for key, values in (("sha256_ordered_ids_int64_le", ids), ("sha256_sorted_ids_int64_le", np.sort(ids)))
        ):
            raise ValueError(f"Population hash mismatch in {directory} for {name}")
    for name, record in summary["models"].items():
        expected = "B" if name == "boost_B" else "union"
        if record["training_cohort"] != expected or record["training"]["training_labels"] != len(cohorts[expected]):
            raise ValueError(f"Training label budget mismatch for {name}")
        for split in ("val", "test"):
            if split not in record:
                continue
            predictions = directory/f"{name}_{split}_predictions.csv.gz"
            with gzip.open(predictions, "rt", newline="") as stream:
                ids = np.fromiter((int(row["TransactionID"]) for row in csv.DictReader(stream)), dtype=np.int64)
            if not np.array_equal(ids, cohorts[split]) or len(ids) != record[split]["n"]:
                raise ValueError(f"Evaluation cohort mismatch for {name} on {split}")
        if test_targets is not None and record.get("test", {}).get("n") != test_targets:
            raise ValueError(f"{name} does not have {test_targets} test predictions")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--test-targets", type=int)
    args = parser.parse_args()
    summary = verify(args.directory, args.test_targets)
    print(f"Verified exact populations and predictions for {len(summary['models'])} methods")


if __name__ == "__main__":
    main()
