"""Aggregate completed checkpoints and build comparison figures without retraining."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QUALITY = ("roc_auc", "average_precision", "pr_auc_trapezoid")
PERFORMANCE = ("training_s", "inference_s", "forward_s", "sampling_s", "throughput_per_s")
MEASUREMENTS = QUALITY + PERFORMANCE


def write_csv(path, rows):
    if not rows:
        path.unlink(missing_ok=True)
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_runs(locations):
    records = []
    directories = {item.parent.resolve() for location in locations for item in location.rglob("summary.json")}
    for path in sorted(directories):
        summary = json.loads((path / "summary.json").read_text())
        config = json.loads((path / "config.json").read_text())
        env = json.loads((path / "environment.json").read_text())
        records.append((path, summary, config, env))
    return records


def config_key(config, paired=False):
    drop = {"output", "seed"}
    if paired:
        drop |= {"study", "protocol"}
    document = {key: val for key, val in config.items() if key not in drop}
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()[:12]


def measurements(split, performance):
    quality = split["quality"]
    timing = split["inference"]
    return {
        **{key: quality[key] for key in QUALITY}, "training_s": performance["training_s"],
        "inference_s": timing["total_s"], "forward_s": timing["forward_s"],
        "sampling_s": timing["sampling_s"], "throughput_per_s": timing["throughput_per_s"],
    }


def all_rows(records):
    rows = []
    for path, summary, config, env in records:
        model = config["model"]
        for split, result in summary["splits"].items():
            rows.append({
                "study": config.get("study", ""), "dataset": summary["dataset"], "protocol": summary["protocol"],
                "name": summary["name"], "seed": summary["seed"], "split": split, "device": summary["device"],
                "hidden": model["hidden"], "layers": model["layers"], "fanout": str(model["sampling"]["fanout"]),
                "fit_scope": config["data"]["preprocessing"]["fit_scope"], "epochs": config["train"]["epochs"],
                "train_limit": config["train"].get("max_targets"), "eval_limit": config["evaluation"].get("max_targets"),
                "training_targets": summary.get("training_targets"), "evaluated_targets": result.get("targets"),
                "config_key": config_key(config), "commit": env.get("commit"), "code_sha256": env["code_sha256"],
                "data_key": hashlib.sha256(json.dumps(summary.get("data_sha256"), sort_keys=True).encode()).hexdigest(),
                "cohort_hash": summary.get("cohorts", {}).get(split, {}).get("sha256_ordered_ids_int64_le"),
                "cpu": env["cpu"], "gpu": env["gpu"],
                **measurements(result, summary["performance"]),
                "parameters": summary["performance"].get("parameters"),
                "fitted_trees": summary["performance"].get("fitted_trees"),
                "fitted_tree_leaves": summary["performance"].get("fitted_tree_leaves"),
                "peak_rss_bytes": summary["performance"].get("peak_rss_bytes"),
                "peak_torch_gpu_bytes": summary["performance"].get("peak_torch_gpu_bytes"),
                "peak_gpu_process_bytes": summary["performance"].get("peak_gpu_process_bytes"),
                "run_id": path.name,
            })
    return rows


def seed_groups(rows):
    groups = {}
    keys = ("study", "dataset", "protocol", "name", "config_key", "commit", "code_sha256", "data_key", "cohort_hash",
            "split", "device", "cpu", "gpu")
    for row in rows:
        signature = tuple(row[key] for key in keys)
        seeds = groups.setdefault(signature, {})
        seed = row["seed"]
        if seed in seeds:
            raise ValueError(f"Duplicate seed {seed}: {seeds[seed]['run_id']} and {row['run_id']}")
        seeds[seed] = row
    aggregates = []
    for signature, seed_to_row in groups.items():
        result = dict(zip(keys, signature))
        result["seeds"] = ",".join(map(str, sorted(seed_to_row)))
        result["n_seeds"] = len(seed_to_row)
        for key in MEASUREMENTS:
            values = [row[key] for row in seed_to_row.values() if row[key] is not None]
            result[f"{key}_mean"] = np.mean(values) if values else None
            result[f"{key}_sd"] = np.std(values, ddof=1) if len(values) >= 2 else None
        aggregates.append(result)
    return aggregates


def comparison(rows):
    with (ROOT / "results/coursework/table1.csv").open(newline="", encoding="utf-8") as stream:
        baseline = list(csv.DictReader(stream))
    eligible = [
        row for row in rows if row["dataset"] == "ieee-cis"
        and row["protocol"] == "coursework" and row["split"] == "test"
        and row["study"].startswith("coursework_")
    ]
    table = []
    for old in baseline:
        matching = [row for row in eligible if row["name"] == old["model"]]
        for current in matching or [None]:
            entry = {"model": old["model"], **{f"coursework_{k}": old[k] for k in old if k != "model"}}
            entry["status"] = "completed" if current else "pending"
            if current:
                entry.update({k: current[k] for k in ("study", "seed", "device", "fit_scope", "epochs", "train_limit", "eval_limit", "run_id")})
            for new, reference in (
                ("roc_auc", "roc_auc"), ("average_precision", "pr_auc"), ("pr_auc_trapezoid", "pr_auc"),
                ("training_s", "training_s"), ("inference_s", "inference_s"),
            ):
                value = current[new] if current else None
                entry[new] = value
                difference = (f"arithmetic_gap_{new}_vs_unknown_historical_pr_auc"
                              if reference == "pr_auc" else f"delta_{new}")
                entry[difference] = value - float(old[reference]) if value is not None else None
            table.append(entry)
    return table


def protocol_pairs(records):
    groups = {}
    applicable = set()
    for _, summary, config, env in records:
        study = config.get("study", "")
        if not (study.startswith("protocol_ablation") or study.startswith("coursework_cpu")):
            continue
        key = (config_key(config, paired=True), summary["seed"], env["code_sha256"])
        protocol = summary["protocol"]
        versions = groups.setdefault(key, {})
        if study.startswith("protocol_ablation"):
            applicable.add(key)
            versions[protocol] = (summary, config)
        else:
            versions.setdefault(protocol, (summary, config))
    comparisons = []
    for (configuration, seed, source), runs in groups.items():
        if (configuration, seed, source) not in applicable or set(runs) != {"temporal", "coursework"}:
            continue
        temporal, config = runs["temporal"]
        diagnostic, _ = runs["coursework"]
        if temporal["data_sha256"] != diagnostic["data_sha256"]:
            continue
        for split in temporal["splits"].keys() & diagnostic["splits"].keys():
            row = {
                "study": config["study"], "name": temporal["name"], "dataset": temporal["dataset"],
                "seed": seed, "split": split, "config_pair": configuration,
            }
            left = measurements(temporal["splits"][split], temporal["performance"])
            right = measurements(diagnostic["splits"][split], diagnostic["performance"])
            for key in MEASUREMENTS:
                row[f"temporal_{key}"], row[f"diagnostic_{key}"] = left[key], right[key]
                row[f"delta_{key}"] = left[key] - right[key] if left[key] is not None and right[key] is not None else None
            comparisons.append(row)
    return comparisons


def efficiency(aggregates, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = [row for row in aggregates if row["study"] == "efficiency" and row["split"] == "val"
              and row["average_precision_mean"] is not None]
    facets = {}
    for row in points:
        key = tuple(row[field] for field in ("dataset", "device", "cpu", "gpu", "code_sha256", "seeds"))
        facets.setdefault(key, []).append(row)
    for index, (key, rows) in enumerate(facets.items(), 1):
        figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
        for point in rows:
            x, y = point["inference_s_mean"], point["average_precision_mean"]
            optimal = not any(
                other["inference_s_mean"] <= x and other["average_precision_mean"] >= y
                and (other["inference_s_mean"] < x or other["average_precision_mean"] > y)
                for other in rows
            )
            point["pareto"] = optimal
            axis.scatter(x, y, color="#006e73" if optimal else "#8a9aa4", s=65)
            axis.annotate(point["name"], (x, y), xytext=(5, 6), textcoords="offset points")
        axis.margins(x=.18, y=.15)
        axis.set(xlabel="End-to-end validation inference (s)", ylabel="Validation average precision",
                 title=f"Quality and inference time · {key[0]} · {key[1]}")
        figure.savefig(output / f"efficiency_{index}.png", dpi=150)
        plt.close(figure)
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", default=[ROOT/"results/runs"])
    parser.add_argument("--out", type=Path, default=ROOT/"artifacts/report")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = load_runs(args.runs)
    rows = all_rows(records)
    aggregates = seed_groups(rows)
    write_csv(args.out / "runs.csv", rows)
    write_csv(args.out / "seed_summary.csv", aggregates)
    write_csv(args.out / "coursework_comparison.csv", comparison(rows))
    write_csv(args.out / "protocol_deltas.csv", protocol_pairs(records))
    write_csv(args.out / "efficiency.csv", efficiency(aggregates, args.out))
    print(f"{len(records)} completed runs → {args.out}")


if __name__ == "__main__":
    main()
