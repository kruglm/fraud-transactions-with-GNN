"""Lock graph candidates from validation AP and emit a fully specified next plan."""
import argparse
import json
from pathlib import Path

import yaml

from report import load_runs

ROOT = Path(__file__).resolve().parents[1]


def build_plan(source, phase):
    expected_study = "confirmatory_screen" if phase == "tune" else "confirmatory_graph_tuning"
    runs = [record for record in load_runs([source]) if record[2].get("study") == expected_study]
    by_architecture = {}
    for path, summary, config, environment in runs:
        if summary["protocol"] != "temporal" or "test" in summary["splits"]:
            raise ValueError(f"Selection inputs must be temporal validation-only runs: {path}")
        model = config["model"]
        key = model["mode"], model["operator"]
        quality = summary["splits"]["val"]["quality"]["average_precision"]
        by_architecture.setdefault(key, []).append((quality, summary["name"], model, path.name, environment["code_sha256"]))
    expected = 15 if phase == "tune" else 3
    if len(by_architecture) != expected or (phase == "tune" and len(runs) != 15):
        raise ValueError(f"Expected complete results for {expected} architectures, got {len(runs)} runs")
    winners = sorted((max(values, key=lambda row: (row[0], row[1])) for values in by_architecture.values()),
                     key=lambda row: (-row[0], row[1]))[:3]
    shortlist, lock = [], []
    for ap, name, model, run_id, source_hash in winners:
        lock.append({"name": name, "validation_ap": ap, "run_id": run_id, "code_sha256": source_hash, "model": model})
        if phase == "final":
            shortlist.append({"name": f"{name}_final", "model": model, "evaluation": {"test": True}})
            continue
        for variant, changes in (
            ("reference", {}), ("wide", {"hidden": 128}), ("compact", {"hidden": 32}),
            ("two_layers", {"layers": 2, "sampling": {**model["sampling"], "fanout": [5, 5]}}),
            ("fanout5", {"sampling": {**model["sampling"], "fanout": [5]}}),
            ("low_dropout", {"dropout": 0.15}), ("type_embedding", {"node_init": "type"}),
            ("no_embedding", {"embeddings": False}),
        ):
            shortlist.append({"name": f"{name}_{variant}", "model": model | changes,
                              "train": {"epochs": 4, "max_targets": 16384}})
    profile = "screen_profile.yaml" if phase == "tune" else "profile.yaml"
    label = "confirmatory_graph_tuning" if phase == "tune" else "confirmatory_graph_final"
    return {"base": str(ROOT/"configs/confirmatory"/profile), "study": label, "runs": shortlist}, lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", required=True, choices=("tune", "final"))
    args = parser.parse_args()
    plan, lock = build_plan(args.source, args.phase)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    args.output.with_suffix(".selection.json").write_text(json.dumps(lock, indent=2)+"\n", encoding="utf-8")
    print(f"Validation locked {len(lock)} graph architectures and {len(plan['runs'])} configurations")


if __name__ == "__main__":
    main()
