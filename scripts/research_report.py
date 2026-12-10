"""Build publication plots and aggregate tables from saved IEEE-CIS experiments."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import precision_recall_curve

from report import all_rows, comparison, load_runs, seed_groups, write_csv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
from fraudgnn.metrics import evaluate, evaluate_operating_points, paired_block_bootstrap, prediction_scores, precision_operating_points, validation_threshold
from fraudgnn.research_analysis import error_overlap
FIELDS = ("roc_auc", "average_precision", "pr_auc_trapezoid")


def save(fig, destination):
    fig.savefig(destination.with_suffix(".png"), dpi=160)
    fig.savefig(destination.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def research_records(locations):
    paths = {p.parent for location in locations for p in location.rglob("research_summary.json")}
    return [(path, json.loads((path/"research_summary.json").read_text())) for path in sorted(paths)]


def flatten(records):
    rows = []
    for path, summary in records:
        config = json.loads((path/"config.json").read_text())
        environment = json.loads((path/"environment.json").read_text())
        common = {key: value for key, value in config.items() if key not in {"seed", "output"}}
        common["data_sha256"] = summary["data_sha256"]
        signature = hashlib.sha256(json.dumps(common, sort_keys=True).encode()).hexdigest()
        for name, result in summary["models"].items():
            options = result["training"]
            for split in ("val", "test"):
                if split not in result:
                    continue
                evaluation = result[split]
                metric = evaluation["quality"]
                timing = evaluation["inference"]
                operating = evaluation["recall_at_validation_precision"]
                row = {
                    "dataset": summary["dataset"], "seed": summary["seed"], "model": name, "group": result["group"],
                    "training_configuration": signature, "code_sha256": environment["code_sha256"],
                    "commit": environment["commit"], "gpu": environment["gpu"],
                    "run_id": f"{path.parent.name}/{path.name}",
                    "training_cohort": result.get("training_cohort"),
                    "training_labels": options.get("training_labels"),
                    "cohort_hash": summary.get("cohorts", {}).get(split, {}).get("sha256_ordered_ids_int64_le"),
                    "split": split, "targets": evaluation["n"], "train_a": summary["first_stage_targets"],
                    "train_b": summary["second_stage_targets"], **{key: metric[key] for key in FIELDS},
                    "f1_at_locked_threshold": metric["at_validation_threshold"]["f1"],
                    "total_train_s": options.get("total_train_s"), "inference_wall_s": timing["pipeline_wall_s"],
                    "throughput_per_s": timing["wall_throughput_per_s"],
                    "training_peak_rss_bytes": options.get("peak_rss_bytes"),
                    "study_peak_rss_bytes": summary.get("peak_process_rss_bytes"),
                    "gpu_allocated_bytes": options.get("peak_gpu_allocated_bytes"),
                    "neural_parameters": options.get("parameters"), "trees": options.get("trees") or options.get("trees_added"),
                    "tree_leaves": options.get("leaves"), "feature_snapshot_s": options.get("snapshot_features_s"),
                    "upstream_train_s": options.get("upstream_train_s"),
                    "tree_train_s": options.get("tree_train_s"), "neural_train_s": options.get("neural_train_s"),
                    "tree_forward_s": timing.get("tree_forward_s"), "input_s": timing.get("input_s"),
                    "neural_forward_s": timing.get("forward_s"), "sampling_s": timing.get("sampling_s"),
                    "features_to_device_s": timing.get("feature_upload_s"), "boost_component_s": timing.get("boost_s"),
                    "graph_component_s": timing.get("gnn_s"), "meta_forward_s": timing.get("meta_forward_s"),
                    "online_input_cost_measured": options.get("online_tree_cost_included", True),
                }
                for target, point in operating.items():
                    row[f"recall_at_val_precision_{target}"] = point["recall"]
                    row[f"realized_precision_at_val_precision_{target}"] = point["precision"]
                for k, point in metric["top_k"].items():
                    row[f"precision@{k}"] = point["precision"]
                    row[f"recall@{k}"] = point["recall"]
                rows.append(row)
    return rows


def hybrid_seed_summary(rows):
    groups = {}
    fields = ("dataset", "model", "split", "train_a", "train_b", "targets", "cohort_hash",
              "training_configuration", "commit", "code_sha256", "gpu")
    for entry in rows:
        key = tuple(entry[field] for field in fields)
        seeds = groups.setdefault(key, {})
        seed = entry["seed"]
        if seed in seeds:
            raise ValueError(f"Duplicate seed {seed} for {entry['model']}: {seeds[seed]['run_id']} and {entry['run_id']}")
        seeds[seed] = entry
    statistics = []
    for key, seeds in groups.items():
        row = dict(zip(fields, key))
        row.update(n_seeds=len(seeds), seeds=",".join(map(str, sorted(seeds))))
        for field in (*FIELDS, "total_train_s", "inference_wall_s"):
            values = [r[field] for r in seeds.values() if r[field] is not None]
            row[f"{field}_mean"] = float(np.mean(values)) if values else None
            row[f"{field}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        statistics.append(row)
    return statistics


def repeated_representations(records, out):
    methods = {
        "boost_B": ("LightGBM on B", "#6e536d"),
        "raw_embeddings": ("GraphSAGE → LightGBM", "#007c83"),
        "raw_mlp_embeddings": ("MLP → LightGBM", "#a55831"),
    }
    repeated = [(path, summary) for path, summary in records
                if all("test" in summary["models"].get(name, {}) for name in methods)]
    if not repeated:
        return
    rows = [r for r in flatten(repeated) if r["split"] == "test" and r["model"] in methods]
    fig, (paired, latency) = plt.subplots(1, 2, sharey=True, figsize=(10, 4), layout="constrained")
    for model, (label, color) in methods.items():
        points = sorted((r for r in rows if r["model"] == model), key=lambda r: r["seed"])
        ap = [r["average_precision"] for r in points]
        paired.plot([r["seed"] for r in points], ap, "o-", label=label, color=color)
        latency.scatter([r["inference_wall_s"] for r in points], ap, color=color)
    paired.set(xlabel="Training seed", ylabel="Test average precision", xticks=sorted({r["seed"] for r in rows}))
    paired.legend(fontsize=8, loc="lower left")
    latency.set(xlabel="End-to-end inference (s)", xscale="log")
    latency.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 3)))
    latency.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    save(fig, out/"representation_repeats")


def aligned_full_baselines(baselines, records):
    result = []
    seen = set()
    for path, summary in records:
        matched = {}
        template = path/"boost_A_val_predictions.csv.gz"
        if not template.exists():
            continue
        matched["val"] = pd.read_csv(template)
        selected = json.loads((path/"locked_selection.json").read_text())["models"] if (path/"locked_selection.json").exists() else []
        if selected:
            matched["test"] = pd.read_csv(path/f"{selected[0]}_test_predictions.csv.gz")
        cohorts = tuple(hashlib.sha256(cohort["TransactionID"].to_numpy(dtype=np.int64).tobytes()).hexdigest()
                        for cohort in matched.values())
        key = summary["seed"], tuple(sorted(summary["data_sha256"].items())), cohorts
        if key in seen:
            continue
        seen.add(key)
        for model_path, run, cfg, _ in baselines:
            if (cfg.get("study") != "research_full" or run["protocol"] != "temporal"
                    or run["seed"] != summary["seed"] or run["data_sha256"] != summary["data_sha256"]):
                continue
            points = None
            for split, cohort in matched.items():
                scores_file = model_path/f"{split}_predictions.csv.gz"
                if not scores_file.exists():
                    continue
                predictions = pd.read_csv(scores_file).set_index("TransactionID")
                if not predictions.index.is_unique:
                    raise ValueError(f"{run['name']} has duplicate predictions in {split}")
                predictions = predictions.loc[cohort["TransactionID"]]
                if not (np.array_equal(predictions["TransactionDT"], cohort["TransactionDT"]) and
                        np.array_equal(predictions["isFraud"], cohort["isFraud"])):
                    raise ValueError(f"{run['name']} has mismatched labels or times for {split}")
                y, p = cohort["isFraud"].to_numpy(), prediction_scores(predictions)
                if split == "val":
                    threshold = validation_threshold(y, p)
                    points = precision_operating_points(y, p, [.8, .9])
                assert points is not None
                scores = evaluate(y, p, threshold, [100, 500, 1000], predictions["probability"].to_numpy(),
                                  cohort["TransactionID"].to_numpy())
                op = evaluate_operating_points(y, p, points)
                result.append({
                    "model": run["name"], "seed": run["seed"], "split": split, "targets": len(cohort),
                    "training_targets": run["training_targets"], **{key: scores[key] for key in FIELDS},
                    "f1_at_locked_threshold": scores["at_validation_threshold"]["f1"],
                    **{f"recall_at_val_precision_{target}": values["recall"] for target, values in op.items()},
                    **{f"realized_precision_at_val_precision_{target}": values["precision"] for target, values in op.items()},
                    **{f"precision@{k}": values["precision"] for k, values in scores["top_k"].items()},
                    **{f"recall@{k}": values["recall"] for k, values in scores["top_k"].items()},
                })
    return result


def full_model_errors(baselines, out):
    full = [run for run in baselines if run[2].get("study") == "research_full" and run[1]["protocol"] == "temporal"]
    by_seed = {}
    for run in full:
        by_seed.setdefault(run[1]["seed"], []).append(run)
    report = []
    decisions = []
    for seed, runs in by_seed.items():
        boosts = [r for r in runs if r[2]["model"]["name"] in {"catboost", "lightgbm", "history_boost", "xgboost"}]
        graphs = [r for r in runs if r[2]["model"]["name"] == "gnn"]
        if not boosts or not graphs:
            continue
        ap = lambda r: r[1]["splits"]["val"]["quality"]["average_precision"]
        tree, graph = max(boosts, key=ap), max(graphs, key=ap)
        tree_path, tree_result, _, _ = tree
        graph_path, graph_result, _, _ = graph
        if tree_result["data_sha256"] != graph_result["data_sha256"]:
            raise ValueError("Selected full baselines have differing data fingerprints")
        for split in ("val", "test"):
            tree_file, graph_file = (path/f"{split}_predictions.csv.gz" for path in (tree_path, graph_path))
            if not tree_file.exists() or not graph_file.exists():
                continue
            left, right = pd.read_csv(tree_file), pd.read_csv(graph_file)
            columns = ["TransactionID", "TransactionDT", "isFraud"]
            pair = left[columns].assign(score_boost=prediction_scores(left)).merge(
                right[columns].assign(score_gnn=prediction_scores(right)), on=columns, validate="one_to_one")
            if len(pair) != len(left) or len(pair) != len(right):
                raise ValueError("Leading full baselines do not share the same target cohort")
            y = pair["isFraud"].to_numpy()
            boost, gnn = pair["score_boost"].to_numpy(), pair["score_gnn"].to_numpy()
            prefix = {"seed": seed, "split": split, "boost": tree_result["name"], "gnn": graph_result["name"]}
            report.extend({**prefix, **error_overlap(y, boost, gnn, k, pair["TransactionID"].to_numpy())}
                          for k in (100, 500, 1000))
            decisions.append({
                **prefix, "selection": "maximum AP on validation within each family",
                "pearson": float(np.corrcoef(boost, gnn)[0,1]) if np.ptp(boost) and np.ptp(gnn) else None,
                "spearman": float(pair["score_boost"].corr(pair["score_gnn"], method="spearman"))
                if np.ptp(boost) and np.ptp(gnn) else None,
            })
    if report:
        write_csv(out/"full_model_error_overlap.csv", report)
        (out/"full_model_error_correlation.json").write_text(json.dumps(decisions, indent=2)+"\n")


def block_sensitivity(path, out):
    files = [path/f"{name}_test_predictions.csv.gz" for name in ("raw_embeddings", "boost_B")]
    if not all(file.exists() for file in files):
        return
    left, right = (pd.read_csv(file) for file in files)
    metadata = ["TransactionID", "TransactionDT", "isFraud"]
    if not left[metadata].equals(right[metadata]):
        raise ValueError("Paired block sensitivity requires identical test objects")
    rows = []
    for days in (.5, 1, 2, 7):
        result = paired_block_bootstrap(left["isFraud"].to_numpy(), prediction_scores(left),
                                        prediction_scores(right), left["TransactionDT"].to_numpy(),
                                        block_seconds=days*86400, repeats=200)
        rows.append({"days": days, **result})
    write_csv(out/"bootstrap_block_sensitivity.csv", rows)


def matched_representation_comparisons(records, baseline_runs, out):
    rows = []
    for path, summary in records:
        candidate = path/"raw_embeddings_test_predictions.csv.gz"
        if not candidate.exists():
            continue
        controls = [("raw_mlp_embeddings", path/"raw_mlp_embeddings_test_predictions.csv.gz")]
        if "raw_mlp_embeddings" not in summary["models"]:
            controls.extend((run["name"], model_path/"test_predictions.csv.gz")
                            for model_path, run, cfg, _ in baseline_runs
                            if cfg.get("study") == "matched_label_budget"
                            and run["seed"] == summary["seed"] and run["data_sha256"] == summary["data_sha256"])
        data = pd.read_csv(candidate).set_index("TransactionID")
        for model, file in controls:
            if not file.exists():
                continue
            reference = pd.read_csv(file).set_index("TransactionID")
            metadata = ["TransactionDT", "isFraud"]
            if not data[metadata].equals(reference[metadata]):
                raise ValueError(f"Paired comparison with {model} requires identical test objects")
            interval = paired_block_bootstrap(data["isFraud"].to_numpy(), prediction_scores(data),
                                              prediction_scores(reference), data["TransactionDT"].to_numpy(),
                                              repeats=200, seed=summary["seed"])
            rows.append({"seed": summary["seed"], "model": "raw_embeddings", "reference": model, **interval})
    if rows:
        write_csv(out/"matched_representation_comparisons.csv", rows)


def quality_frontier(rows, out):
    candidates = [row for row in rows if row["split"] == "val" and row["online_input_cost_measured"]]
    if not candidates:
        return
    fig, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    frontier = []
    x = "inference_wall_s"
    y = "average_precision"
    for row in candidates:
        dominated = any(other[x] <= row[x] and other[y] >= row[y]
                        and (other[x] < row[x] or other[y] > row[y]) for other in candidates)
        axis.scatter(row[x], row[y], color="#9aa5b1" if dominated else "#007c83", s=35)
        if not dominated:
            frontier.append(row)
    frontier.sort(key=lambda r: r[x])
    axis.plot([row[x] for row in frontier], [row[y] for row in frontier], color="#007c83", alpha=.55)
    for index, row in enumerate(frontier):
        right = row[x] > np.sqrt(min(r[x] for r in candidates)*max(r[x] for r in candidates))
        dx, dy = (-7 if right else 7), (15 if index % 2 == 0 else -20)
        axis.annotate(row["model"].replace("_", " "), (row[x], row[y]), xytext=(dx, dy),
                      textcoords="offset points", ha="right" if right else "left", fontsize=8,
                      arrowprops={"arrowstyle": "-", "color": "#007c83", "lw": .7})
    axis.margins(x=.17, y=.12)
    axis.set(xscale="log", xlabel="Validation inference, including input preparation (s)", ylabel="Average precision")
    axis.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    write_csv(out/"pareto.csv", frontier)
    save(fig, out/"quality_latency")


def pr_curves(path, summary, out):
    eligible = [(name, metrics["val"]["quality"]["average_precision"]) for name, metrics in summary["models"].items()]
    named = [name for name in ("boost_A", "gnn_A", "history_boost_B", "alternating_residual") if name in summary["models"]]
    named.extend(name for name, _ in sorted(eligible, key=lambda x: -x[1])[:2] if name not in named)
    fig, axis = plt.subplots(figsize=(7, 5), layout="constrained")
    for name in named:
        table = pd.read_csv(path/f"{name}_val_predictions.csv.gz")
        precision, recall, _ = precision_recall_curve(table["isFraud"], prediction_scores(table))
        axis.plot(recall, precision, label=name)
    axis.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axis.legend(fontsize=8)
    save(fig, out/"precision_recall")


def test_curves(path, summary, out):
    chosen = [name for name, result in summary["models"].items() if "test" in result]
    if not chosen:
        return
    fig, axis = plt.subplots(figsize=(7, 5), layout="constrained")
    tails = []
    for name in chosen:
        table = pd.read_csv(path/f"{name}_test_predictions.csv.gz")
        precision, recall, _ = precision_recall_curve(table["isFraud"], prediction_scores(table))
        axis.plot(recall, precision, label=name.replace("_"," "))
        tails.append({
            "model": name, "fraud_at_100": int(table["isFraud"].iloc[:100].sum()),
            "fraud_at_500": int(table["isFraud"].iloc[:500].sum()),
            "legitimate_with_score_gt_0_99": int(((table["isFraud"] == 0) & (table["probability"] > .99)).sum()),
        })
    axis.set(xlabel="Recall on held-out test", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axis.legend(fontsize=8)
    save(fig, out/"precision_recall_test")
    write_csv(out/"test_score_tail.csv", tails)


def calibration(path, out):
    names = ("boost_B", "raw_embeddings", "alternating_residual")
    bins = np.linspace(0, 1, 11)
    rows, reliability = [], []
    fig, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    for name in names:
        for split in ("val", "test"):
            source = path/f"{name}_{split}_predictions.csv.gz"
            if not source.exists():
                continue
            frame = pd.read_csv(source)
            y = frame["isFraud"].to_numpy()
            p = frame["probability"].to_numpy()
            safe = np.clip(p, 1e-8, 1-1e-8)
            membership = np.minimum(np.searchsorted(bins[1:], p, side="right"), len(bins)-2)
            points = []
            for group in np.unique(membership):
                mask = membership == group
                points.append({"model": name, "split": split, "n": int(mask.sum()),
                               "bin_lower": float(bins[group]), "bin_upper": float(bins[group+1]),
                               "mean_score": float(p[mask].mean()), "fraud_rate": float(y[mask].mean())})
            rows.append({"model": name, "split": split, "n": len(y), "brier": float(np.mean((p-y)**2)),
                         "log_loss": float(-np.mean(y*np.log(safe)+(1-y)*np.log1p(-safe))),
                         "ece_10": sum(q["n"]*abs(q["mean_score"]-q["fraud_rate"]) for q in points)/len(y)})
            reliability.extend(points)
            if split == "test":
                axis.plot([q["mean_score"] for q in points], [q["fraud_rate"] for q in points],
                          ".-", label=name.replace("_"," "))
    if rows:
        axis.plot([0,1],[0,1], "--", color="#777777", linewidth=1)
        axis.set(xlabel="Mean raw model score", ylabel="Observed fraud rate on test", xlim=(0, 1), ylim=(0, 1))
        axis.legend(fontsize=8, loc="upper left")
        save(fig, out/"probability_reliability")
        write_csv(out/"probability_diagnostics.csv", rows)
        write_csv(out/"probability_bins.csv", reliability)
    else:
        plt.close(fig)


def ensemble(path, out):
    source = path/"ensemble_curves.json"
    if not source.exists():
        return
    data = json.loads(source.read_text())
    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    for space, series in data.items():
        axis.plot([r["alpha_boost"] for r in series], [r["average_precision"] for r in series], ".-", label=space)
    axis.set(xlabel="Boosting weight", ylabel="Validation average precision")
    axis.legend()
    save(fig, out/"ensemble_weight")
    write_csv(out/"ensemble_weight.csv", [{"space": key, **row} for key, series in data.items() for row in series])


def complementarity(path, out):
    source = path/"complementarity.json"
    if not source.exists():
        return
    data = json.loads(source.read_text())
    rows = data["error_overlap"]
    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    previous = np.zeros(len(rows), dtype=int)
    for key, color in zip(("both", "boost_only", "gnn_only", "missed_both"),
                          ("#007c83", "#edb458", "#5577b5", "#bfc9d3")):
        values = [r[key] for r in rows]
        axis.bar([str(r["budget"]) for r in rows], values, bottom=previous, color=color, label=key.replace("_", " "))
        previous += values
    axis.set(xlabel="Alerts per model on validation", ylabel="Fraudulent transactions")
    axis.legend(fontsize=8, loc="lower left")
    save(fig, out/"error_overlap")
    write_csv(out/"error_overlap.csv", rows)
    write_csv(out/"error_slices.csv", [{"feature": key, **row} for key, series in data["segments"].items() for row in series])
    (out/"prediction_correlation.json").write_text(json.dumps({key: data[key] for key in ("pearson", "spearman")})+"\n")


def cascade(path, out):
    source = path/"cascade.json"
    if not source.exists():
        return
    rows = json.loads(source.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for policy in dict.fromkeys(row["policy"] for row in rows):
        series = [row for row in rows if row["policy"] == policy]
        x = [100*row["budget"] for row in series]
        style = "--" if "oracle" in policy else ".-"
        axes[0].plot(x, [row["average_precision"] for row in series], style, label=policy)
        if series[0]["wall_s"] is not None:
            axes[1].plot(x, [row["wall_s"] for row in series], ".-", label=policy)
    axes[0].set(xlabel="Validation roots routed to GNN (%)", ylabel="Average precision")
    axes[1].set(xlabel="Validation roots routed to GNN (%)", ylabel="End-to-end inference (s)")
    axes[0].legend(fontsize=8)
    save(fig, out/"cascade")
    write_csv(out/"cascade.csv", rows)
    online = [r for r in rows if r["wall_s"] is not None]
    frontier = [r for r in online if not any(
        o["wall_s"] <= r["wall_s"] and o["average_precision"] >= r["average_precision"]
        and (o["wall_s"] < r["wall_s"] or o["average_precision"] > r["average_precision"]) for o in online)]
    if not online:
        return
    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    axis.scatter([r["wall_s"] for r in online], [r["average_precision"] for r in online], c="#99aab7", s=18)
    frontier.sort(key=lambda r:r["wall_s"])
    axis.plot([r["wall_s"] for r in frontier], [r["average_precision"] for r in frontier], "o-", color="#007c83")
    for i, row in enumerate(frontier):
        label = f"{row['policy']} {row['budget']:.0%}" if row["budget"] else "boosting only"
        dx = -5 if row["budget"] == 1 else 5
        axis.annotate(label, (row["wall_s"], row["average_precision"]),
                      xytext=(dx, 10 if i%2 == 0 else -16), textcoords="offset points",
                      ha="right" if dx < 0 else "left", fontsize=8)
    axis.margins(x=.15, y=.15)
    axis.set(xlabel="End-to-end inference (s)", ylabel="Validation average precision")
    write_csv(out/"cascade_pareto.csv", frontier)
    save(fig, out/"cascade_frontier")



def training_curves(path, summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    selected = sorted(summary["models"], key=lambda n: (
        summary["models"][n]["val"]["quality"]["average_precision"]), reverse=True)
    plotted = 0
    values = []
    for name in selected:
        file = path/f"{name}_history.json"
        if not file.exists():
            continue
        rows = json.loads(file.read_text())
        if not rows[0]["validation"]:
            continue
        axes[0].plot([r["epoch"] for r in rows], [r["loss"] for r in rows], ".-", label=name)
        axes[1].plot([r["epoch"] for r in rows], [r["validation"]["average_precision"] for r in rows], ".-", label=name)
        values.extend({"model": name, "epoch": r["epoch"], "loss": r["loss"],
                       "ap": r["validation"]["average_precision"]} for r in rows)
        plotted += 1
        if plotted == 5:
            break
    if not plotted:
        plt.close(fig)
        return
    axes[0].set(xlabel="Epoch", ylabel="Weighted training BCE")
    axes[1].set(xlabel="Epoch", ylabel="Validation average precision")
    axes[1].legend(fontsize=7)
    write_csv(out/"learning_curves.csv", values)
    save(fig, out/"learning_curves")


def scaling(baselines, out):
    dimensions = {
        "scale_width": ("hidden", "Hidden dimension"),
        "scale_neighbors": ("fanout", "Sampled neighbors per hop"),
        "scale_depth": ("layers", "GNN layers"),
        "scale_train": ("training_targets", "Training roots"),
    }
    for study, (key, label) in dimensions.items():
        points = [r for r in baselines if r["study"] == study and r["split"] == "val"]
        if not points:
            continue
        points = sorted(points, key=lambda r: int(r[key]) if key != "fanout" else json.loads(r[key])[0])
        x = [int(r[key]) if key != "fanout" else json.loads(r[key])[0] for r in points]
        fig, (quality, runtime) = plt.subplots(2, 1, sharex=True, figsize=(6, 5), layout="constrained")
        quality.plot(x, [r["average_precision"] for r in points], "o-", color="#007c83")
        quality.set_ylabel("Validation AP")
        runtime.plot(x, [r["inference_s"] for r in points], "o-", color="#8e542c")
        runtime.set(xlabel=label, ylabel="Validation inference (s)")
        runtime.set_xticks(x, [f"{v:,}" for v in x])
        save(fig, out/study)
        write_csv(out/f"{study}.csv", points)


def architecture(out):
    fig, axes = plt.subplots(3, 1, figsize=(10, 5), layout="constrained")
    panels = [
        ("Frozen boosting as input", ("Tabular features", "Boosting on A", "Scores or leaves", "GNN on B")),
        ("Frozen graph encoder as input", ("Temporal graph", "GNN on A", "Graph embedding", "Boosting on B")),
        ("Alternating logit updates", ("Boosting on A", "Joint logit on B", "Fit GNN", "Fit trees to residual")),
    ]
    for axis, (title, items) in zip(axes, panels):
        axis.set(xlim=(0, 10), ylim=(0, 1))
        axis.set_axis_off()
        axis.set_title(title, fontsize=11, loc="left")
        for i, item in enumerate(items):
            x = i*2.5+.15
            axis.add_patch(FancyBboxPatch((x, .20), 2.15, .55, boxstyle="round,pad=.03", fc="#e7f2f1", ec="#007c83"))
            axis.text(x+1.075, .475, item, va="center", ha="center", fontsize=9)
            if i:
                axis.annotate("", (x-.04,.475), (x-.32,.475), arrowprops={"arrowstyle": "->", "lw": 1})
    save(fig, out/"hybrid_architectures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    baseline_runs = load_runs(args.runs)
    baselines = all_rows(baseline_runs)
    write_csv(args.out/"baselines.csv", baselines)
    write_csv(args.out/"baseline_seeds.csv", seed_groups(baselines))
    write_csv(args.out/"coursework_comparison.csv", comparison(baselines))
    scaling(baselines, args.out)
    full_model_errors(baseline_runs, args.out)
    architecture(args.out)
    records = research_records(args.runs)
    temporal = flatten(records)
    repeated_representations(records, args.out)
    write_csv(args.out/"aligned_full_baselines.csv", aligned_full_baselines(baseline_runs, records))
    matched_representation_comparisons(records, baseline_runs, args.out)
    write_csv(args.out/"graph_ablations.csv", [row for row in baselines if row["study"] == "temporal_ablation"])
    write_csv(args.out/"hybrids.csv", temporal)
    write_csv(args.out/"hybrid_seeds.csv", hybrid_seed_summary(temporal))
    write_csv(args.out/"compute.csv", [
        {key: value for key, value in row.items() if not key.startswith(("precision@", "recall@"))}
        for row in temporal
    ])
    write_csv(args.out/"controls.csv", [row for row in temporal if row["group"] in {"upstream_control","tabular","neural"}])
    independent_and_sequential = {"boost_A", "gnn_A", "blend_probability", "blend_logit", "raw_embeddings", "gnn_raw_score"}
    write_csv(args.out/"joint_vs_sequential.csv", [row for row in temporal
              if row["model"] in independent_and_sequential or row["model"].startswith(("residual_", "alternating"))])
    write_csv(args.out/"ablations.csv", [row for row in temporal if any(
        item in row["model"] for item in ("embeddings", "root_only", "leaves", "residual", "score"))])
    replay_files = sorted({file for location in args.runs for file in location.rglob("alternating_replay.json")})
    if replay_files:
        replay = json.loads(replay_files[0].read_text())
        write_csv(args.out/"alternating_validation_cycles.csv", [
            {"split": replay["split"], "targets": replay["targets"], **stage} for stage in replay["stages"]
        ])
    blend_replays = []
    for path in sorted({p for location in args.runs for p in location.rglob("blend_replay.json")}):
        replay = json.loads(path.read_text())
        for space, result in replay["models"].items():
            quality = result["quality"]
            blend_replays.append({
                "seed": replay["seed"], "space": space, "split": replay["split"], "targets": replay["targets"],
                "alpha_boost": result["alpha_boost"], **{key: quality[key] for key in FIELDS},
                "f1_at_locked_threshold": quality["at_validation_threshold"]["f1"],
                **{f"precision@{k}": v["precision"] for k, v in quality["top_k"].items()},
                **{f"recall@{k}": v["recall"] for k, v in quality["top_k"].items()},
                **{f"recall_at_val_precision_{target}": v["recall"]
                   for target, v in result["recall_at_validation_precision"].items()},
            })
    if blend_replays:
        write_csv(args.out/"blend_test.csv", blend_replays)
    primary = max(records, key=lambda record: len(record[1]["models"]))[0] if records else None
    for path, summary in records:
        target = args.out if path == primary else args.out/f"{path.parent.name}_seed_{summary['seed']}"
        target.mkdir(exist_ok=True)
        quality_frontier(flatten([(path, summary)]), target)
        pr_curves(path, summary, target)
        test_curves(path, summary, target)
        block_sensitivity(path, target)
        calibration(path, target)
        ensemble(path, target)
        complementarity(path, target)
        cascade(path, target)
        training_curves(path, summary, target)
        bootstrap = path/"test_bootstrap.json"
        if bootstrap.exists():
            (target/"paired_bootstrap.json").write_text(bootstrap.read_text())
    print(f"Publication figures and tables: {args.out}")


if __name__ == "__main__":
    main()
