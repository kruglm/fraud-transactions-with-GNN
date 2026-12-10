"""Summarize confirmed runs and calculate paired inference from retained predictions."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator

from research_report import plt, save, write_csv
from fraudgnn.metrics import paired_ap_contrasts, prediction_scores, ranking

QUALITY = ("average_precision", "pr_auc_trapezoid", "roc_auc", "brier", "ece")
ID_COLUMNS = ["TransactionID", "TransactionDT", "isFraud"]


def load_runs(root):
    for path in sorted({p for pattern in ("summary.json", "research_summary.json") for p in root.rglob(pattern)}):
        run = path.parent
        summary = json.loads(path.read_text())
        if "models" not in summary and "splits" not in summary:
            continue
        config = json.loads((run/"config.json").read_text())
        env = json.loads((run/"environment.json").read_text())
        yield run, summary, config, env


def table_rows(root, records):
    for run, summary, config, env in records:
        semantic = {key: value for key, value in config.items() if key not in {"seed", "output"}}
        semantic["data_sha256"] = summary["data_sha256"]
        signature = hashlib.sha256(json.dumps(semantic, sort_keys=True).encode()).hexdigest()
        common = {"run": str(run.relative_to(root)), "study": config.get("study", ""),
                  "seed": summary["seed"], "code_sha256": env["code_sha256"], "commit": env["commit"],
                  "configuration": signature, "gpu": env.get("gpu")}
        models = summary.get("models")
        if models is None:
            cost = summary["performance"]
            models = {summary["name"]: {"training": {"training_cohort": "train", "training_labels": summary["training_targets"],
                       "total_train_s": cost.get("fit_wall_s", cost["training_s"]), **cost}, **summary["splits"]}}
        for model, result in models.items():
            cost = result["training"]
            for split in ("val", "test"):
                if split not in result:
                    continue
                row = result[split]
                inference = row["inference"]
                quality = row["quality"]
                yield {**common, "model": model, "split": split, "targets": row.get("n", row.get("targets")),
                       "cohort": summary.get("cohorts", {}).get(split, {}).get("sha256_ordered_ids_int64_le"),
                       "training_labels": cost.get("training_labels"), "parameters": cost.get("parameters"),
                       "trees": cost.get("trees", cost.get("fitted_trees")), "train_s": cost.get("total_train_s"),
                       "snapshot_s": cost.get("risk_snapshot_s", cost.get("snapshot_features_s")),
                       "context_s": cost.get("context_preparation_s"), "best_epoch": cost.get("best_epoch", summary.get("best_epoch")),
                       "inference_s": inference.get("pipeline_wall_s", inference.get("total_s")),
                       "f1": quality["at_validation_threshold"]["f1"], **{name: quality.get(name) for name in QUALITY},
                       **{f"precision@{k}": v["precision"] for k,v in quality["top_k"].items()},
                       **{f"recall@{k}": v["recall"] for k,v in quality["top_k"].items()},
                       **{f"recall_at_val_precision_{target}": d["recall"]
                          for target, d in row["recall_at_validation_precision"].items()},
                       **{f"test_precision_at_val_precision_{target}": d["precision"]
                          for target, d in row["recall_at_validation_precision"].items()}}


def mean_and_sd(rows):
    groups = {}
    fields = ("study", "model", "split", "cohort", "configuration", "commit", "code_sha256")
    for row in rows:
        key = tuple(row[name] for name in fields)
        seeds = groups.setdefault(key, {})
        seed = row["seed"]
        if seed in seeds:
            raise ValueError(f"Duplicate configuration, version, and seed: {seeds[seed]['run']} and {row['run']}")
        seeds[seed] = row
    for key, seeds in groups.items():
        totals = {**dict(zip(fields, key)), "n_seeds": len(seeds), "seeds": " ".join(map(str, sorted(seeds)))}
        for name in (*QUALITY, "inference_s", "train_s"):
            values = [row[name] for row in seeds.values() if row[name] is not None]
            totals[f"{name}_mean"] = float(np.mean(values)) if values else None
            totals[f"{name}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        yield totals


def aligned_predictions(run, names, split="test"):
    metadata, probabilities = None, {}
    for name in names:
        current = pd.read_csv(run/f"{name}_{split}_predictions.csv.gz", float_precision="round_trip")
        if metadata is None:
            metadata = current[ID_COLUMNS]
            if not metadata.TransactionID.is_unique:
                raise ValueError(f"Duplicate test transactions in {run}")
        elif not metadata.equals(current[ID_COLUMNS]):
            raise ValueError(f"Unmatched transactions in {run} for {name}")
        probabilities[name] = prediction_scores(current)
    return metadata, probabilities


def inference(records, repeats):
    for path, data, config, _ in records:
        if not repeats or config.get("study") not in {"confirmatory_matched", "confirmatory_relation_repeat"}:
            continue
        if config["study"] == "confirmatory_matched":
            pairs = [("raw_embeddings", baseline) for baseline in
                     ("boost_union", "history_boost_union", "raw_mlp_embeddings", "raw_root_only_embeddings")]
            pairs.extend([(name, "boost_union") for name in ("raw_mlp_embeddings", "raw_root_only_embeddings")])
        else:
            pairs = [("learned_gate", baseline) for baseline in ("mlp_risk_history", "plain_gnn", "risk_edges_gnn")]
            pairs.append(("plain_gnn", "mlp_risk_history"))
        candidates = sorted({name for pair in pairs for name in pair})
        if any("test" not in data["models"].get(name, {}) for name in candidates):
            continue
        meta, scores = aligned_predictions(path, candidates)
        targets, times = meta.isFraud.to_numpy(), meta.TransactionDT.to_numpy()
        for days in (.5, 1, 2, 7):
            comparisons = paired_ap_contrasts(targets, scores, {pair:pair for pair in pairs}, times,
                                               days*86400, repeats, data["seed"])
            for (model, reference), result in comparisons.items():
                bound = result.pop("interval_95") or [None, None]
                yield {"study": config["study"], "seed": data["seed"], "reference": reference, "model": model,
                       "block_days": days, "lo_95": bound[0], "hi_95": bound[1], **result}


def block_interval_plot(interval_file, out):
    if not interval_file.exists():
        return
    intervals = pd.read_csv(interval_file)
    contrasts = (("raw_embeddings", "history_boost_union", "GraphSAGE hybrid vs LightGBM + history"),
                 ("learned_gate", "mlp_risk_history", "Relation gate vs MLP + risk + history"))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4.1), layout="constrained")
    sizes = (.5, 1, 2, 7)
    colors = ("#305B82", "#00767C", "#B05739", "#785179")
    for axis, (model, reference, title) in zip(axes, contrasts):
        compared = intervals.loc[intervals.model.eq(model) & intervals.reference.eq(reference)]
        axis.set(title=title, xlabel="Test AP difference")
        axis.axvline(0, color="#636D73", linewidth=1)
        for offset, size, color in zip(np.linspace(-.24, .24, len(sizes)), sizes, colors):
            block = compared.loc[compared.block_days.eq(size)].dropna(subset=["lo_95", "hi_95"])
            axis.hlines(block.seed + offset, block.lo_95, block.hi_95, color=color, label=f"{size:g} d")
        estimate = compared.drop_duplicates(subset="seed")
        axis.scatter(estimate.ap_delta, estimate.seed, color="#172D3B", s=17, zorder=3)
    axes[0].set(ylabel="Training seed", yticks=sorted(intervals.seed.unique()))
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=len(sizes), fontsize=8)
    save(fig, out/"block_intervals")


def week_and_alert_tables(records, out):
    weeks, overlaps = [], []
    for path, data, config, _ in records:
        if config.get("study") != "confirmatory_matched" or "test" not in data["models"]["boost_union"]:
            continue
        methods = ("boost_union", "history_boost_union", "raw_embeddings", "raw_mlp_embeddings", "raw_root_only_embeddings")
        meta, scores = aligned_predictions(path, methods)
        labels, times = meta.isFraud.to_numpy(), meta.TransactionDT.to_numpy()
        period = np.floor((times-times.min())/(7*86400)).astype(int)
        for i in np.unique(period):
            mask = period == i
            for name in methods:
                weeks.append({"seed": data["seed"], "week": i+1, "model": name, "targets": int(mask.sum()),
                              "positive": int(labels[mask].sum()), **ranking(labels[mask], scores[name][mask])})
        for k in (100, 500, 1000):
            truth = labels.astype(bool)
            graph = set(np.argsort(-scores["raw_embeddings"], kind="stable")[:k])
            for name in ("boost_union", "history_boost_union"):
                reference = set(np.argsort(-scores[name], kind="stable")[:k])
                overlaps.append({"seed": data["seed"], "budget": k, "positive": int(labels.sum()), "reference": name,
                                 "both": int(truth[list(reference & graph)].sum()),
                                 "only_reference": int(truth[list(reference - graph)].sum()),
                                 "only_graph": int(truth[list(graph - reference)].sum())})
    write_csv(out/"matched_test_weeks.csv", weeks)
    write_csv(out/"matched_alert_overlap.csv", overlaps)


def relation_slices(records, out):
    rows = []
    alerts = []
    for run, summary, config, _ in records:
        study = config.get("study")
        if study not in {"confirmatory_relation_gating", "confirmatory_relation_repeat"}:
            continue
        methods = ("plain_gnn", "risk_edges_gnn", "learned_gate", "mlp_risk_history")
        if any("test" not in summary["models"][name] for name in methods):
            continue
        meta, scores = aligned_predictions(run, methods)
        labels, times = meta.isFraud.to_numpy(), meta.TransactionDT.to_numpy()
        with np.load(run/"val_relation_context.npz", allow_pickle=False) as validation:
            bounds = np.quantile(validation["counts"].sum(axis=1), [.25,.5,.75])
            missing_border = np.median(validation["missing"])
        with np.load(run/"test_relation_context.npz", allow_pickle=False) as test:
            if not np.array_equal(test["ids"], meta.TransactionID):
                raise ValueError(f"Test summaries and predictions are misaligned in {run}")
            quarters = np.searchsorted(bounds, test["counts"].sum(axis=1), side="left")
            novelty = test["new"].any(axis=1)
            missing = test["missing"] > missing_border
            periods = np.floor((times-times.min())/(7*86400)).astype(int)
            splits = [("History volume", f"Q{i+1}", quarters == i) for i in range(4)]
            splits.extend([("New category", "Present", novelty), ("New category", "Absent", ~novelty),
                           ("Missing values", "Above validation median", missing), ("Missing values", "At or below median", ~missing)])
            splits.extend(("Test week", str(i+1), periods == i) for i in np.unique(periods))
            splits.extend(("At least one past match", name, test["counts"][:, i] > 0)
                          for i, name in enumerate(test["relation_names"]))
        for method in methods:
            top = np.argsort(-scores[method], kind="stable")[:500]
            for period in np.unique(periods):
                flagged = top[periods[top] == period]
                alerts.append({"study": study, "seed": summary["seed"], "method": method, "week": int(period)+1,
                               "budget": len(top), "alerts": len(flagged), "true_positive": int(labels[flagged].sum())})
        for family, group, mask in splits:
            if not mask.any():
                continue
            y = labels[mask]
            for method in methods:
                node = {"study": study, "seed": summary["seed"], "factor": family, "group": group, "method": method,
                        "targets": int(mask.sum()), "positive": int(y.sum())}
                rows.append({**node, **ranking(y, scores[method][mask])})
    if not rows:
        return
    write_csv(out/"relation_slices.csv", rows)
    write_csv(out/"relation_alerts_by_week.csv", alerts)
    fig, (axis, delta) = plt.subplots(1,2,figsize=(10,4.2), layout="constrained")
    volume = [r for r in rows if r["factor"] == "History volume"]
    repeats = [r for r in volume if r["study"] == "confirmatory_relation_repeat"]
    volume = repeats or volume
    reference = {(r["group"], r["seed"]): r["average_precision"]
                 for r in volume if r["method"] == "mlp_risk_history"}
    quarters = sorted({r["group"] for r in volume})
    for method, label in (("plain_gnn", "GraphSAGE"), ("risk_edges_gnn", "Risk-weighted edges"),
                          ("learned_gate", "Relation gate"), ("mlp_risk_history", "MLP + risk + history")):
        by_quarter = [[r for r in volume if r["method"] == method and r["group"] == group
                       and r["average_precision"] is not None] for group in quarters]
        means = [np.mean([r["average_precision"] for r in group]) if group else np.nan for group in by_quarter]
        line, = axis.plot(quarters, means, "o-", label=label)
        if method != "mlp_risk_history":
            differences = [[r["average_precision"]-reference[(r["group"], r["seed"])] for r in group
                            if reference.get((r["group"], r["seed"])) is not None] for group in by_quarter]
            means = [np.mean(values) if values else np.nan for values in differences]
            spread = [np.std(values, ddof=1) if len(values) > 1 else 0 for values in differences]
            delta.errorbar(quarters, means, yerr=spread, fmt="o-", color=line.get_color(), capsize=3)
    axis.set(xlabel="Historical degree quartile", ylabel="Test average precision")
    delta.axhline(0, color="#a6afb4", linewidth=1)
    delta.set(xlabel="Historical degree quartile", ylabel="AP difference vs MLP + risk + history")
    axis.legend(fontsize=8)
    save(fig, out/"relation_by_history")


def convergence(records, out):
    rows = []
    for run, summary, config, _ in records:
        if config.get("study") not in {"confirmatory_convergence", "confirmatory_graph_final"}:
            continue
        for step in json.loads((run/"history.json").read_text()):
            rows.append({"model": summary["name"], "seed": summary["seed"], "epoch": step["epoch"],
                         "training_loss": step["loss"], "learning_rate": step["lr"],
                         "validation_ap": step["validation"]["average_precision"],
                         "validation_roc_auc": step["validation"]["roc_auc"], "best_epoch": summary["best_epoch"]})
    if not rows:
        return
    write_csv(out/"convergence.csv", rows)
    fig, axes = plt.subplots(2, 2, figsize=(9,6.6), layout="constrained")
    for model in dict.fromkeys(r["model"] for r in rows):
        points = [r for r in rows if r["model"] == model]
        for axis, key, label in zip(axes.flat, ("training_loss", "validation_ap", "validation_roc_auc", "learning_rate"),
                                    ("Weighted BCE", "Validation AP", "Validation ROC-AUC", "Learning rate")):
            axis.plot([r["epoch"] for r in points], [r[key] for r in points], label=model, linewidth=1)
            axis.set(xlabel="Epoch", ylabel=label)
    axes[1,1].set_yscale("log")
    axes[0,0].legend(fontsize=6)
    save(fig, out/"convergence")


def matched_repeats(rows, out):
    methods = {
        "boost_union": ("LightGBM on A+B", "#143C51", "o"),
        "history_boost_union": ("LightGBM + history on A+B", "#52752B", "v"),
        "raw_mlp_embeddings": ("MLP → LightGBM", "#A45730", "^"),
        "raw_embeddings": ("GraphSAGE → LightGBM", "#077A7F", "s"),
        "raw_root_only_embeddings": ("Root only → LightGBM", "#806080", "D"),
    }
    rows = [r for r in rows if r["study"] == "confirmatory_matched" and r["split"] == "test" and r["model"] in methods]
    if not rows:
        return
    fig, (by_seed, by_time) = plt.subplots(1,2,sharey=True,figsize=(10,4.2),layout="constrained")
    for model, (label, color, marker) in methods.items():
        points = sorted((r for r in rows if r["model"] == model), key=lambda r: r["seed"])
        by_seed.plot([r["seed"] for r in points], [r["average_precision"] for r in points], color=color,
                     marker=marker, label=label, linewidth=1)
        by_time.scatter([r["inference_s"] for r in points], [r["average_precision"] for r in points],
                        color=color, marker=marker)
    by_seed.set(xlabel="Training seed", ylabel="Test average precision",
                xticks=sorted({r["seed"] for r in rows}))
    by_seed.legend(fontsize=7)
    by_time.set(xlabel="Test inference (seconds)", xscale="log")
    by_time.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 4, 6)))
    by_time.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    save(fig, out/"matched_repeats")


def walk_forward(rows, out):
    rows = [r for r in rows if r["study"] == "confirmatory_walk_forward" and r["split"] == "test"]
    if not rows:
        return
    write_csv(out/"walk_forward.csv", rows)
    fig, axis = plt.subplots(figsize=(7,4.2), layout="constrained")
    methods = {"boost_union": "LightGBM on A+B", "history_boost_union": "LightGBM + history on A+B",
               "raw_embeddings": "GraphSAGE → LightGBM", "raw_mlp_embeddings": "MLP → LightGBM",
               "raw_root_only_embeddings": "Root only → LightGBM"}
    for model, label in methods.items():
        points = sorted((r for r in rows if r["model"] == model), key=lambda r: r["run"])
        axis.plot([r["run"].split("/")[0] for r in points], [r["average_precision"] for r in points], "o-", label=label)
    axis.set(xlabel="Chronological evaluation window", ylabel="Test average precision")
    axis.legend(fontsize=8)
    save(fig, out/"walk_forward")


def alternating(records, out):
    rows = []
    for run, summary, config, _ in records:
        initial = run/"alternating_validation_base.json"
        if not initial.exists():
            continue
        named = {"variant": run.parent.name, "seed": summary["seed"], "tree_step": config["hybrid"]["cycle_step"],
                 "clip": config["hybrid"].get("cycle_clip"), "weight_power": config["train"].get("positive_weight_power", 1)}
        rows.append({**named, "cycle": 0, "phase": "boost", **json.loads(initial.read_text())})
        for cycle in json.loads((run/"alternate_cycles.json").read_text()):
            for phase in ("gnn", "tree"):
                rows.append({**named, "cycle": cycle["cycle"], "phase": phase, "class_weight": cycle["positive_weight"],
                             "abs_antigradient_mean": cycle["mean_abs_antigradient"],
                             "abs_antigradient_positive_p95": cycle["antigradient_abs_quantiles_50_95_99_100"]["1"][1],
                             "abs_antigradient_negative_p95": cycle["antigradient_abs_quantiles_50_95_99_100"]["0"][1],
                             **cycle[f"validation_after_{phase}"]})
    write_csv(out/"alternating_calibration.csv", rows)


def risk_snapshot_audit(root, records, out):
    rows = []
    for run, summary, config, _ in records:
        audit_path = run/"risk_audit.json"
        if not audit_path.exists():
            continue
        audit = json.loads(audit_path.read_text())
        for model in audit["models"]:
            if model["train_last_time"] >= model["score_start_time"]:
                raise ValueError(f"Risk snapshot crosses the scoring boundary in {run}")
            rows.append({"run": str(run.relative_to(root)), "study": config["study"], "seed": summary["seed"],
                         "unscored": audit["unscored"], "total_preparation_s": audit["wall_s"], **model})
    write_csv(out/"risk_snapshots.csv", rows)


def save_manifest(root, records, out):
    manifest = []
    retained = {"transaction_ids.npz", "config.yaml", "environment.json", "prefix_risks.npz",
                "risk_audit.json", "val_relation_context.npz", "test_relation_context.npz"}
    for run, summary, config, env in records:
        relative = run.relative_to(root)
        destination = out/"configs"/relative/"config.yaml"
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(run/"config.yaml", destination)
        files = {}
        for item in sorted(run.iterdir()):
            message_artifact = config.get("study") == "temporal_message_passing" and (
                item.suffix in {".pt", ".pkl", ".npz"} or item.name.endswith(("_variant.json", "_history.json"))
                or item.name in {"relation_removal_validation.json", "research_summary.json"})
            if item.name in retained or item.name.endswith("_predictions.csv.gz") or message_artifact:
                with item.open("rb") as stream:
                    files[item.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest.append({"directory": str(relative), "study": config.get("study"), "seed": summary["seed"],
                         "data_sha256": summary["data_sha256"], "environment": env, "files_sha256": files,
                         "cohorts": summary.get("cohorts"), "stage_fit_end": summary.get("stage_fit_end"),
                         "time_bounds": summary.get("time_bounds")})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bootstrap-repeats", type=int, default=5000)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    records = list(load_runs(args.runs))
    rows = list(table_rows(args.runs, records))
    write_csv(args.out/"metrics.csv", rows)
    write_csv(args.out/"seed_summary.csv", list(mean_and_sd(rows)))
    save_manifest(args.runs, records, args.out)
    convergence(records, args.out)
    matched_repeats(rows, args.out)
    walk_forward(rows, args.out)
    alternating(records, args.out)
    risk_snapshot_audit(args.runs, records, args.out)
    relation_slices(records, args.out)
    week_and_alert_tables(records, args.out)
    interval_file = args.out/"time_block_intervals.csv"
    if args.bootstrap_repeats:
        write_csv(interval_file, list(inference(records, args.bootstrap_repeats)))
    block_interval_plot(interval_file, args.out)


if __name__ == "__main__":
    main()
