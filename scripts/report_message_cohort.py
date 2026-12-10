"""Verify the earlier exact cohort and report the two-model sensitivity check."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np

from confirmatory_report import aligned_predictions, load_runs, save_manifest
from research_report import write_csv


COHORTS = ("A", "B", "union", "test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = list(load_runs(args.runs))
    with tarfile.open(args.archive, "r:gz") as archive:
        stream = archive.extractfile("matched/seed_42/transaction_ids.npz")
        with np.load(io.BytesIO(stream.read()), allow_pickle=False) as old:
            earlier = {key: old[key] for key in COHORTS}
    lock = json.loads((args.reference/"screening"/"selection.json").read_text())
    graph, history = (lock[role]["winner"] for role in ("graph", "history"))
    models = [graph, history]
    comparisons, cohorts = [], {}
    for run, current, cfg, _ in records:
        seed = current["seed"]
        reference = args.reference/"final"/f"seed_{seed}"
        main_summary = json.loads((reference/"research_summary.json").read_text())
        if cfg["experiment"].get("previous_label_selector") is not True:
            raise ValueError(f"{run}: absolute-rank selection was not enabled")
        if current["data_sha256"] != main_summary["data_sha256"]:
            raise ValueError(f"{run}: dataset differs from the original study")
        meta, _ = aligned_predictions(run, models)
        original_meta, _ = aligned_predictions(reference, models)
        if not meta.equals(original_meta):
            raise ValueError(f"{run}: different evaluated transactions")
        with np.load(run/"transaction_ids.npz", allow_pickle=False) as retrained,                 np.load(reference/"transaction_ids.npz", allow_pickle=False) as newer:
            for key, ids in earlier.items():
                if not np.array_equal(retrained[key], ids):
                    raise ValueError(f"{run}: archived cohort {key} does not match exactly")
                row = {
                    "rows": len(ids), "different_positions": int((newer[key] != ids).sum()),
                    "earlier_sha256_ordered_ids_int64_le": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
                    "earlier_positive": current["cohorts"][key]["n_positive"],
                    "nested_sha256_ordered_ids_int64_le": main_summary["cohorts"][key]["sha256_ordered_ids_int64_le"],
                    "nested_positive": main_summary["cohorts"][key]["n_positive"],
                }
                if key in cohorts and cohorts[key] != row:
                    raise ValueError(f"{run}: cohort differed by seed")
                cohorts[key] = row
        aps = {}
        for label, study in (("archived", current), ("nested", main_summary)):
            for name in models:
                aps[f"{label}_{name}_test_ap"] = study["models"][name]["test"]["quality"]["average_precision"]
            aps[f"{label}_delta_ap"] = aps[f"{label}_{graph}_test_ap"]-aps[f"{label}_{history}_test_ap"]
        comparisons.append({"seed": seed, "graph": graph, "history": history, **aps})
    if sorted(row["seed"] for row in comparisons) != list(range(42, 47)):
        raise ValueError("The exact-cohort comparison requires all five main seeds")
    result = {"earlier_reproduction": "matched/seed_42", "seeds": sorted(row["seed"] for row in comparisons),
              "cohorts": cohorts, "test_status": "exploratory_reused_ieee_cis"}
    (args.out/"alignment.json").write_text(json.dumps(result, indent=2)+"\n")
    save_manifest(args.runs, records, args.out)
    write_csv(args.out/"comparison.csv", comparisons)


if __name__ == "__main__":
    main()
