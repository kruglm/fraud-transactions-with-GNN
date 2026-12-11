"""Verify and publish aggregate architecture-search results from private runs."""

import argparse
import hashlib
import json
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from threadpoolctl import threadpool_limits

from confirmatory_report import ID_COLUMNS, QUALITY
from message_report import holm, slice_groups
from research_report import plt, save, write_csv
from fraudgnn.config import merge
from fraudgnn.metrics import evaluate, paired_ap_effects, ranked_indices, ranking


AP = "average_precision"
STAGES = ("A", "B", "C")
HOLDOUTS = ("val_holdout_early", "val_holdout_late")
REGISTRIES = ("screening_core.json", "screening.json", "refinement.json", "architecture_lock.json")
LABELS = {
    "root_only": "Root-only", "entity_only": "Entity-only", "neighbor_only": "Neighbor-only",
    "full_gnn": "Full GNN", "best_mlp": "Best MLP", "lgb_history": "LightGBM + history",
    "catboost": "CatBoost", "best_classical": "Best classical GNN", "legacy_temporal": "Previous temporal GNN",
    "matched_root": "Matched root", "matched_entity": "Matched entity", "matched_full": "Matched full GNN",
    "parameter_matched_root": "Size-matched root",
    "root": "Root-only", "entity": "Entity-only", "neighbor": "Neighbor-only", "hybrid": "Full GNN",
    "mlp_raw": "MLP (raw)", "mlp_embeddings": "MLP (embeddings)",
    "neighbor_depth_2_partial": "Neighbor-only, 2 hops",
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def serial(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return value


def array_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def stages(root):
    for stage in STAGES:
        if (root / stage).is_dir():
            yield stage, root / stage


def load_completed(root):
    for stage, location in stages(root):
        for path in sorted(location.rglob("research_summary.json")):
            relative = path.parent.relative_to(root)
            if {"interrupted", "failed"} & set(relative.parts):
                continue
            config = load_json(path.parent / "config.json")
            if config.get("study") != "architecture_search":
                raise ValueError(f"{path}: expected an architecture-search run")
            yield stage, path.parent, load_json(path), config, load_json(path.parent / "environment.json")


def incomplete(root):
    rows = []
    for stage, location in stages(root):
        for path in sorted(location.rglob("config.json")):
            run = path.parent
            if (run / "research_summary.json").is_file():
                continue
            config = load_json(path)
            progress = run / "completed_models.json"
            rows.append({"stage": stage, "run": str(run.relative_to(root)), "seed": config["seed"],
                         "expected_models": config["experiment"]["selected_models"],
                         "completed_models": sorted(load_json(progress)) if progress.is_file() else []})
    return rows


def verify_cohorts(run, metadata, budget, stage):
    with np.load(run / "transaction_ids.npz", allow_pickle=False) as archive:
        cohorts = {name: archive[name] for name in archive.files}
    if set(cohorts) != set(metadata):
        raise ValueError(f"{run}: saved ID names differ from the manifest")
    for name, ids in cohorts.items():
        expected = metadata[name]
        unique = np.unique(ids)
        if (len(unique) != len(ids) or len(ids) != expected["n_unique"]
                or array_hash(ids) != expected["sha256_ordered_ids_int64_le"]
                or array_hash(unique) != expected["sha256_sorted_ids_int64_le"]):
            raise ValueError(f"{run}: ID count or hash mismatch in {name}")
    a, b, union = (cohorts[name] for name in ("A", "B", "union"))
    if (len(a) != budget // 2 or len(b) != budget // 2 or len(union) != budget
            or np.intersect1d(a, b, assume_unique=True).size
            or not np.array_equal(union, np.concatenate((a, b)))
            or metadata["A"]["n_positive"] + metadata["B"]["n_positive"] != metadata["union"]["n_positive"]):
        raise ValueError(f"{run}: training IDs do not satisfy the exact A+B budget")
    evaluation = {"val", "checkpoint_val"} & cohorts.keys()
    if stage == "C":
        evaluation.update((*HOLDOUTS, "test"))
        windows = ("checkpoint_val", *HOLDOUTS)
        for first, second in combinations(windows, 2):
            if np.intersect1d(cohorts[first], cohorts[second], assume_unique=True).size:
                raise ValueError(f"{run}: checkpoint and holdout windows overlap")
        if any(not np.isin(cohorts[window], cohorts["val"], assume_unique=True).all() for window in windows):
            raise ValueError(f"{run}: the full validation cohort lacks checkpoint or holdout IDs")
        if np.intersect1d(cohorts["val"], cohorts["test"], assume_unique=True).size:
            raise ValueError(f"{run}: validation and test cohorts overlap")
    elif "test" in cohorts or any(run.glob("*_test_predictions.csv.gz")):
        raise ValueError(f"{run}: an architecture-search trial accessed the test set")
    if any(np.intersect1d(union, cohorts[name], assume_unique=True).size for name in evaluation):
        raise ValueError(f"{run}: training and evaluation cohorts overlap")
    return cohorts


def verify_predictions(run, results, split, ids, positives):
    common, scores, probabilities = None, {}, {}
    for name, result in results.items():
        file = run / f"{name}_{split}_predictions.csv.gz"
        frame = pd.read_csv(file, float_precision="round_trip")
        if not np.array_equal(frame.TransactionID.to_numpy(dtype="<i8"), ids):
            raise ValueError(f"{file}: predictions must follow the exact manifest ID order")
        metadata = frame[ID_COLUMNS]
        if common is None:
            common = metadata
            times = common.TransactionDT.to_numpy()
            labels = common.isFraud.to_numpy()
            if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
                raise ValueError(f"{file}: prediction times must be finite and chronological")
            if not np.isin(labels, (0, 1)).all() or labels.sum() != positives:
                raise ValueError(f"{file}: labels disagree with the manifest positive count")
        elif not metadata.equals(common):
            raise ValueError(f"{file}: transaction timestamps or labels differ between predictions")
        scores[name], probabilities[name] = frame.logit.to_numpy(), frame.probability.to_numpy()
        if (not np.isfinite(scores[name]).all() or not np.isfinite(probabilities[name]).all()
                or np.any((probabilities[name] < 0) | (probabilities[name] > 1))):
            raise ValueError(f"{file}: expected finite logits and probabilities in [0, 1]")
        computed = ranking(labels, scores[name])[AP]
        stored = result[split]["quality"][AP]
        if (result[split]["n"] != len(ids) or computed is None and stored is not None
                or computed is not None and (stored is None or not np.isclose(stored, computed, atol=1e-12, rtol=0))):
            raise ValueError(f"{file}: recorded AP disagrees with logits and labels")
    return common, scores, probabilities


def run_identity(root, stage, run, summary, config, environment):
    return {"stage": stage, "run": str(run.relative_to(root)), "seed": summary["seed"],
            "dataset": summary["dataset"], "budget": config["experiment"]["budget"],
            "commit": environment["commit"], "code_sha256": environment["code_sha256"], "gpu": environment["gpu"]}


def split_row(identity, name, config, summary, split, quality, timing=None):
    result = summary["models"][name]
    profile, spec = result["training"], config["experiment"]["models"][name]
    model = merge(config["model"], spec["model"])
    train = merge(config["train"], spec.get("train", {}))
    cohort = summary["cohorts"][split]
    use_graph = (model["name"] == "gnn" and (model.get("architecture") == "bipartite"
                 or model.get("temporal_depth") or model.get("embeddings"))) or profile.get("history_feature_s", 0)
    row = {**identity, "model": name, "search_role": spec.get("search_role"), "search_axis": spec.get("search_axis"),
           "search_value": serial(spec.get("search_value")), "search_parent": serial(spec.get("search_parent")),
           "family": result["group"], "architecture": model.get("architecture") if model["name"] == "gnn" else model["name"],
           "operator": model.get("operator") if model["name"] == "gnn" else None,
           "features": spec.get("features", "raw"), "configuration_sha256": hashlib.sha256(
               json.dumps({"model": model, "train": train, "features": spec.get("features", "raw")},
                          sort_keys=True).encode()).hexdigest(),
           "split": split, "test_status": ("exploratory_reused_ieee_cis" if summary["dataset"] == "ieee-cis"
                                          else "synthetic_smoke") if split == "test" else "",
           "targets": cohort["n_unique"], "positive": cohort["n_positive"],
           "cohort_sha256": cohort["sha256_ordered_ids_int64_le"],
           "training_cohort_sha256": summary["cohorts"]["union"]["sha256_ordered_ids_int64_le"],
           "training_labels": profile.get("training_labels"),
           "parameters": profile.get("parameters"), "trainable_parameters": profile.get("trainable_parameters"),
           "active_parameters": profile.get("active_parameters"), "active_parameter_epochs": profile.get("active_parameter_epochs"),
           "best_epoch": profile.get("best_epoch"), "epochs_completed": profile.get("epochs_completed"),
           "train_s": profile.get("total_train_s"), "graph_build_s": summary["graph_build_s"] if use_graph else 0,
           "history_feature_s": profile.get("history_feature_s"), "train_sampling_s": profile.get("training_sampling_s"),
           "model_peak_rss_bytes": profile.get("peak_rss_bytes"), "model_peak_gpu_bytes": profile.get("peak_gpu_allocated_bytes"),
           "run_peak_gpu_bytes": summary.get("peak_process_gpu_bytes"), "run_peak_rss_bytes": summary.get("peak_process_rss_bytes"),
           "hidden": model.get("hidden"), "temporal_depth": model.get("temporal_depth"),
           "depth_sharing": model.get("depth_sharing"), "neighbor_aggregation": model.get("neighbor_aggregation"),
           "temporal_fanout": serial(model.get("temporal_fanout")), "deeper_fanout": serial(model.get("temporal_deeper_fanout")),
           "relation_fanout": serial(model.get("temporal_relation_fanout")),
           "temporal_sampler": serial(model.get("temporal_sampler")), "time_encoding": model.get("time_encoding"),
           "decay": model.get("decay"), "embeddings": model.get("embeddings"), "entity_dim": model.get("entity_dim"),
           "entity_merge": model.get("entity_merge"), "entity_frequency": model.get("entity_frequency"),
           "relation_mix": model.get("relation_mix"), "relation_transform": model.get("relation_transform"),
           "root_fusion": model.get("root_fusion"), "residual": model.get("residual"),
           "normalization": model.get("normalization"), "dropout": model.get("dropout"),
           "optimizer": train.get("optimizer", "adamw"), "loss": train.get("loss", "bce"), "lr": train.get("lr"),
           "weight_decay": train.get("weight_decay"), "batch_size": train.get("batch_size"),
           "positive_weight_power": train.get("positive_weight_power"), "epoch_limit": train.get("epochs"),
           **{metric: quality.get(metric) for metric in QUALITY}, "f1": quality["at_validation_threshold"]["f1"]}
    for k, point in quality["top_k"].items():
        row[f"precision@{k}"] = point["precision"]
        row[f"recall@{k}"] = point["recall"]
    if timing is not None:
        row.update(inference_s=timing.get("pipeline_wall_s"), sampling_s=timing.get("sampling_s"),
                   forward_s=timing.get("forward_s"), throughput_per_s=timing.get("wall_throughput_per_s"),
                   feature_upload_s=timing.get("feature_upload_s"), maximum_batch_nodes=None,
                   maximum_batch_edges=None, sampled_edges_per_root=None)
        if sampling := timing.get("sampling"):
            row.update(maximum_batch_nodes=sampling.get("max_batch_nodes"), maximum_batch_edges=sampling.get("max_batch_edges"),
                       sampled_edges_per_root=sampling["sampled_edges"] / sampling["roots"])
    return row


def history_rows(identity, run, summary):
    for name, result in summary["models"].items():
        if not any((run / f"{name}{suffix}").is_file() for suffix in (".pt", ".pkl")):
            raise ValueError(f"{run}: checkpoint for {name} is missing")
        history = run / f"{name}_history.json"
        if not history.is_file():
            if result["group"] == "neural":
                raise ValueError(f"{run}: training history for {name} is missing")
            continue
        steps = load_json(history)
        if [step["epoch"] for step in steps] != list(range(1, result["training"]["epochs_completed"] + 1)):
            raise ValueError(f"{run}: saved history for {name} has missing or repeated epochs")
        for step in steps:
            validation = step["validation"] or {}
            yield {**identity, "model": name, "epoch": step["epoch"], "train_loss": step["loss"],
                   "val_loss": step.get("validation_loss"), "val_log_loss": step.get("validation_log_loss"),
                   "val_ap": validation.get(AP), "val_roc_auc": validation.get("roc_auc"),
                   "learning_rate": step["lr"], "epoch_train_s": step.get("training_s"),
                   "gradient_norm": step.get("gradient_norm_mean"), "best_epoch": result["training"].get("best_epoch")}


def pairs_for(names):
    requested = [
        ("neighbor_only", "matched_root"), ("neighbor_only", "root_only"), ("neighbor_only", "parameter_matched_root"),
        ("neighbor_only", "best_mlp"), ("neighbor_only", "lgb_history"), ("neighbor_only", "catboost"),
        ("neighbor_only", "legacy_temporal"), ("neighbor_only", "best_classical"),
        ("matched_full", "matched_entity"), ("matched_full", "neighbor_only"), ("full_gnn", "entity_only"),
        ("full_gnn", "neighbor_only"), ("full_gnn", "best_mlp"), ("full_gnn", "lgb_history"), ("full_gnn", "catboost"),
    ]
    return {(model, reference): ((model, 1), (reference, -1)) for model, reference in requested
            if {model, reference} <= names}


def primary_pair(names):
    root = "matched_root" if "matched_root" in names else "root_only"
    return ("neighbor_only", root)


def paired(identity, split, meta, scores, repeats):
    pairs = pairs_for(scores.keys())
    primary = primary_pair(scores.keys())
    labels, times = meta.isFraud.to_numpy(), meta.TransactionDT.to_numpy()
    points = {name: ranking(labels, values)[AP] for name, values in scores.items()}
    shared = {**identity, "split": split, "targets": len(meta), "positive": int(labels.sum())}
    differences = [
        {**shared, "model": model, "reference": reference, "comparison": "primary" if (model, reference) == primary
         else "secondary", "model_ap": points[model], "reference_ap": points[reference],
         "ap_delta": points[model] - points[reference] if points[model] is not None and points[reference] is not None else None}
        for model, reference in pairs
    ]
    intervals = []
    if repeats and labels.any() and pairs:
        for days in (0.5, 1, 2, 7):
            computed = paired_ap_effects(labels, scores, pairs, times, days * 86400, repeats, identity["seed"])
            rows = []
            for (model, reference), values in computed.items():
                low, high = values.pop("interval_95") or (None, None)
                rows.append({**shared, "model": model, "reference": reference, "block_days": days,
                             "lo_95": low, "hi_95": high, "kind": "primary" if (model, reference) == primary else "secondary",
                             **values})
            if days == 1:
                holm(rows)
            intervals.extend(rows)
    return differences, intervals


def validation_windows(meta, cohorts, summary):
    index = pd.Index(meta.TransactionID)
    times = meta.TransactionDT.to_numpy()
    masks = {}
    previous_max = -np.inf
    for name in ("checkpoint_val", *HOLDOUTS):
        positions = index.get_indexer(cohorts[name])
        selected = times[positions]
        if np.any(positions < 0) or not len(positions) or np.any(np.diff(selected) < 0) or selected[0] <= previous_max:
            raise ValueError(f"Validation window {name} has missing IDs, timestamp ties across windows, or wrong order")
        if int(meta.isFraud.to_numpy()[positions].sum()) != summary["cohorts"][name]["n_positive"]:
            raise ValueError(f"Validation window {name} has a different positive count than recorded")
        previous_max = selected[-1]
        masks[name] = positions
    return masks


def subgroup_rows(identity, config, summary, run, meta, scores, validation_ids):
    ids, times, labels = (meta[name].to_numpy() for name in ID_COLUMNS)
    reference = primary_pair(scores.keys())[1]
    names = summary["relations"]
    model = merge(config["model"], config["experiment"]["models"].get("neighbor_only", {}).get("model", {}))
    fanout = model.get("temporal_fanout", 5)
    caps = model.get("temporal_relation_fanout") or {}
    if caps:
        fanout = np.array([caps.get(relation, fanout) for relation in names])
    fanout_description = serial(dict(zip(names, map(int, fanout)))) if isinstance(fanout, np.ndarray) else fanout
    weeks = 1 + np.floor((times - times.min()) / (7 * 86400)).astype(int)
    with np.load(run / "history_slices.npz", allow_pickle=False) as data:
        if not np.array_equal(data["val_ids"], validation_ids):
            raise ValueError(f"{run}: validation history slices and fixed validation IDs do not align")
    for factor, level, mask, (lower, upper) in slice_groups(run, meta, names, weeks, fanout):
        if factor == "relation_recency" or factor == "relation_with_history" or not np.any(mask):
            continue
        subset_labels, subset_ids = labels[mask], ids[mask]
        reference_ap = ranking(subset_labels, scores[reference][mask])[AP] if reference in scores else None
        for model, values in scores.items():
            subset_scores = values[mask]
            row = {**identity, "split": "test", "factor": factor, "level": level, "model": model,
                   "degree_lower_exclusive": lower if level != "None" else None, "degree_upper_inclusive": upper,
                   "capping_fanout": fanout_description if factor == "degree_under_fanout" else None, "targets": len(subset_ids),
                   "positive": int(subset_labels.sum()), **ranking(subset_labels, subset_scores)}
            row.update(reference=reference,
                       ap_delta=None if row[AP] is None or reference_ap is None else row[AP] - reference_ap)
            ordered = ranked_indices(subset_scores, subset_ids)
            for k in config["evaluation"]["top_k"]:
                hits = int(subset_labels[ordered[:k]].sum())
                row[f"precision@{k}"] = hits / min(k, len(ordered))
                row[f"recall@{k}"] = hits / row["positive"] if row["positive"] else None
            yield row


def save_run_manifest(root, out, run, identity, summary):
    destination = out / "configs" / run.relative_to(root) / "config.yaml"
    destination.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(run / "config.yaml", destination)
    files = {path.name: file_hash(path) for path in sorted(run.iterdir()) if path.is_file()
             and path.name != "completed_models.json"}
    return {**identity, "data_sha256": summary["data_sha256"], "cohorts": summary["cohorts"],
            "time_bounds": summary["time_bounds"], "stage_fit_end": summary["stage_fit_end"],
            "files_sha256": files, "environment": load_json(run / "environment.json")}


def seed_means(rows, groups):
    if not rows:
        return []
    frame = pd.DataFrame(rows)
    if frame.duplicated([*groups, "seed"]).any():
        raise ValueError(f"Duplicate per-seed result for {groups}")
    fields = [name for name in frame.select_dtypes(include="number").columns if name not in {*groups, "seed"}]
    grouped = frame.groupby(groups, dropna=False, sort=False)
    data = grouped[fields].agg(["mean", "std"])
    data.columns = [f"{name}_{'sd' if stat == 'std' else stat}" for name, stat in data.columns]
    data["n_seeds"] = grouped.seed.nunique()
    data = data.reset_index()
    return data.astype(object).where(data.notna(), None).to_dict("records")


def registry_files(root):
    return {name: file_hash(root / name) for name in REGISTRIES if (root / name).is_file()}


def verify_registry(path, rows, expected_seeds):
    registry = load_json(path)
    if set(registry["scores"]) != set(registry["models"]):
        raise ValueError(f"{path}: candidate specifications and scores differ")
    frame = pd.DataFrame(rows)
    if frame.empty:
        return
    means = frame.groupby("model")[AP].mean()
    observed_seeds = frame.groupby("model").seed.agg(frozenset)
    for model, score in registry["scores"].items():
        if model in means and observed_seeds[model] == expected_seeds:
            if not np.isclose(means[model], score, atol=1e-12, rtol=0):
                raise ValueError(f"{path}: {model} disagrees with the verified mean validation AP")


def plot_label(text):
    if text in LABELS:
        return LABELS[text]
    return str(text or "").replace("_", " ")


def plot_panels(data, height=4.5):
    stages_present = sorted(data.stage.unique())
    fig, axes = plt.subplots(1, len(stages_present), figsize=(min(12, 6.5 * len(stages_present)), height),
                             layout="constrained", squeeze=False)
    return fig, zip(stages_present, axes[0])


def series_key(axis):
    fields = ["search_role", "search_parent"]
    if axis == "depth":
        fields.append("depth_sharing")
    return fields


def display_series(key):
    role, parent, *settings = key
    if pd.notna(parent) and pd.notna(role):
        parent = str(parent).removeprefix(f"{role}_")
        if parent.isdecimal():
            parent = None
    labels = [plot_label(part) for part in (role, parent, *settings) if pd.notna(part)]
    return " · ".join(labels) if labels else "Architecture"


def series_colors(labels):
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return {name: palette[i % len(palette)] for i, name in enumerate(sorted(set(labels)))}


def numeric_sweep(trials, axis, xlabel, out):
    data = trials.loc[trials.search_axis.eq(axis) & trials[AP].notna()].copy()
    data["level"] = pd.to_numeric(data.search_value, errors="coerce")
    data = data.loc[data.level.notna()]
    if data.empty:
        return
    colors = series_colors(display_series(key) for key, _ in data.groupby(series_key(axis), dropna=False))
    fig, panels = plot_panels(data)
    for stage, panel in panels:
        # The core table and the width sweep can repeat the very same configuration.
        # Prefer the named sweep so a repeated score cannot add a second line or seed.
        subset = data.loc[data.stage.eq(stage)].assign(sweep=lambda rows: rows.search_parent.notna())
        subset = subset.sort_values("sweep", ascending=False, kind="stable").drop_duplicates(
            ["seed", "level", "configuration_sha256"])
        for key, group in subset.groupby(series_key(axis), dropna=False, sort=False):
            aggregate = group.groupby("level")[AP].agg(["mean", "std"]).sort_index()
            label = display_series(key)
            panel.errorbar(aggregate.index, aggregate["mean"], aggregate["std"].fillna(0),
                           marker="o", markersize=4, capsize=2, linewidth=1.2, label=label, color=colors[label])
        ticks = sorted(subset.level.unique())
        if axis == "fanout":
            panel.set_xscale("log")
            panel.minorticks_off()
        panel.set(xticks=ticks, xticklabels=[f"{level:g}" for level in ticks],
                  title=f"Stage {stage} · {int(subset.budget.iloc[0]):,} labels", xlabel=xlabel, ylabel="Validation AP")
        panel.grid(alpha=0.2)
        panel.legend(fontsize=7)
    save(fig, out / axis)


def aggregation_plot(trials, out):
    data = trials.loc[trials.search_axis.eq("aggregation") & trials.search_value.notna() & trials[AP].notna()]
    if data.empty:
        return
    colors = series_colors(display_series(key) for key, _ in data.groupby(series_key("aggregation"), dropna=False))
    fig, panels = plot_panels(data, 4.8)
    for stage, panel in panels:
        subset = data.loc[data.stage.eq(stage)]
        values = sorted(subset.search_value.astype(str).unique())
        groups = list(subset.groupby(series_key("aggregation"), dropna=False))
        offsets = np.linspace(-0.2, 0.2, len(groups)) if len(groups) > 1 else [0]
        for offset, (key, group) in zip(offsets, groups):
            aggregate = group.assign(level=group.search_value.astype(str)).groupby("level")[AP].agg(["mean", "std"])
            cells = np.array([values.index(value) for value in aggregate.index])
            label = display_series(key)
            panel.errorbar(aggregate["mean"], cells + offset, xerr=aggregate["std"].fillna(0),
                           fmt="o", markersize=4, capsize=2, label=label, color=colors[label])
        panel.set(yticks=range(len(values)), yticklabels=[plot_label(value) for value in values],
                  title=f"Stage {stage} · {int(subset.budget.iloc[0]):,} labels", xlabel="Validation AP")
        panel.grid(axis="x", alpha=0.2)
        panel.legend(fontsize=7)
    save(fig, out / "aggregation")


def parameter_plot(trials, out):
    data = trials.loc[trials.trainable_parameters.notna() & trials[AP].notna()].copy()
    if data.empty:
        return
    data["label"] = data.search_role.fillna("Control").map(plot_label)
    colors = series_colors(data.label)
    fig, panels = plot_panels(data)
    for stage, panel in panels:
        subset = data.loc[data.stage.eq(stage)]
        for label, group in subset.groupby("label", sort=False):
            by_model = group.groupby("model")[[AP, "trainable_parameters"]].mean()
            panel.scatter(by_model.trainable_parameters, by_model[AP], s=20, alpha=0.72,
                          label=label, color=colors[label])
        panel.set(xscale="log", xlabel="Trainable coefficients excluding padding", ylabel="Validation AP",
                  title=f"Stage {stage} · {int(subset.budget.iloc[0]):,} labels")
        panel.grid(alpha=0.2)
        panel.legend(fontsize=7)
    save(fig, out / "parameter_count")


def pareto_plot(rows, out):
    data = pd.DataFrame(rows)
    if data.empty:
        return
    latest = "C" if data.stage.eq("C").any() else max(data.stage)
    split = "test" if latest == "C" else "val"
    points = data.loc[data.stage.eq(latest) & data.split.eq(split) & data[AP].notna() & data.inference_s.gt(0)]
    if points.empty:
        return
    seed_set = frozenset(points.seed.unique())
    equal_repeats = points.groupby("model").seed.agg(lambda seeds: frozenset(seeds) == seed_set)
    points = points.loc[points.model.isin(equal_repeats[equal_repeats].index)]
    if points.empty:
        return
    table = points.groupby("model").agg(ap=(AP, "mean"), ap_sd=(AP, "std"), seconds=("inference_s", "mean"),
                                      seconds_sd=("inference_s", "std"), seeds=("seed", "nunique"))
    table = table.sort_values(["seconds", "ap"], ascending=[True, False])
    table["frontier"] = table.ap > table.ap.cummax().shift(fill_value=-np.inf)
    table.insert(0, "stage", latest)
    table.insert(1, "split", split)
    table.to_csv(out / "pareto.csv")
    fig, panel = plt.subplots(figsize=(7.8, 4.6), layout="constrained")
    panel.scatter(table.seconds, table.ap, s=22, color="#768a98", alpha=0.75)
    frontier = table.loc[table.frontier]
    panel.step(frontier.seconds, frontier.ap, where="post", linewidth=1.4, color="#087e82")
    panel.scatter(frontier.seconds, frontier.ap, s=27, color="#087e82", zorder=3)
    for model, row in frontier.iterrows():
        align = "right" if row.seconds >= table.seconds.quantile(0.75) else "left"
        panel.annotate(plot_label(model), (row.seconds, row.ap), xytext=(-4 if align == "right" else 4, 5),
                       textcoords="offset points", ha=align, fontsize=8)
    panel.set(xscale="log", xlabel="Measured scoring pipeline (seconds)",
              ylabel="Exploratory test AP" if split == "test" else "Validation AP",
              title=f"Stage {latest} · same IDs and training seeds")
    panel.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    panel.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    panel.xaxis.set_minor_formatter(NullFormatter())
    panel.grid(alpha=0.2)
    panel.margins(0.1, 0.14)
    save(fig, out / "pareto")


def convergence_plot(curves, metrics, out):
    if not curves:
        return
    data, performance = map(pd.DataFrame, (curves, metrics))
    stage = max(data.stage)
    selected = performance.loc[performance.stage.eq(stage) & performance.split.eq("val") &
                               performance.model.isin(data.loc[data.stage.eq(stage), "model"])]
    if stage == "C":
        names = selected.loc[selected.model.isin({"root_only", "neighbor_only", "full_gnn", "best_mlp",
                                                 "best_classical", "legacy_temporal"}), "model"].unique()
    else:
        names = (selected.groupby(["search_role", "model"], dropna=False)[AP].mean().reset_index()
                 .sort_values(AP, ascending=False).drop_duplicates("search_role").head(6).model)
    data = data.loc[data.stage.eq(stage) & data.model.isin(names)]
    if data.empty:
        return
    fig, panels = plt.subplots(2, 2, figsize=(9.5, 6.3), layout="constrained")
    comparisons = (("train_loss", "Training objective"), ("val_ap", "Checkpoint-validation AP"),
                   ("val_log_loss", "Checkpoint-validation log loss"), ("learning_rate", "Learning rate"))
    for model, group in data.groupby("model", sort=False):
        for panel, (metric, label) in zip(panels.flat, comparisons):
            aggregate = group.groupby("epoch")[metric].agg(["mean", "std"]).dropna(subset="mean")
            if aggregate.empty:
                continue
            mean, sd = aggregate["mean"], aggregate["std"].fillna(0)
            line, = panel.plot(aggregate.index, mean, marker=".", linewidth=1.2, label=plot_label(model))
            panel.fill_between(aggregate.index, (mean - sd).clip(lower=0), mean + sd,
                               color=line.get_color(), alpha=0.12)
            panel.set(xlabel="Epoch", ylabel=label)
            panel.grid(alpha=0.2)
    panels[1, 1].set_yscale("log")
    fig.legend(*panels[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=8)
    fig.suptitle(f"Stage {stage} · mean and SD across available seeds at each epoch", fontsize=11)
    save(fig, out / "learning_curves")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-repeats", type=int, default=5000)
    args = parser.parse_args()
    if not args.runs.is_dir() or args.bootstrap_repeats < 0:
        parser.error("--runs must exist and --bootstrap-repeats cannot be negative")
    if args.out.resolve().is_relative_to(args.runs.resolve()):
        parser.error("--out must be outside the private run directory")
    args.out.mkdir(exist_ok=True, parents=True)
    lock_path = args.runs / "architecture_lock.json"
    lock = load_json(lock_path) if lock_path.is_file() else None
    registry_hashes = registry_files(args.runs)
    if lock and "refinement.json" in registry_hashes and lock["refinement_sha256"] != registry_hashes["refinement.json"]:
        raise ValueError("The finalist lock refers to a different architecture refinement registry")
    if lock and "refinement.json" in registry_hashes:
        refinement = load_json(args.runs / "refinement.json")
        if not set(lock["selected"].values()) <= refinement["models"].keys():
            raise ValueError("The architecture lock selects a variant absent from the refinement registry")
    trials, finalists, learning, differences, intervals, subgroups, manifest = [], [], [], [], [], [], []
    common_data, cohorts_by_stage, metadata_by_stage_split, expected_seeds = None, {}, {}, {}
    with threadpool_limits(limits=2):
        for stage, run, summary, config, environment in load_completed(args.runs):
            identity = run_identity(args.runs, stage, run, summary, config, environment)
            records = summary["models"]
            phase = {"A": "screening", "B": "refinement", "C": "final"}[stage]
            seeds = frozenset(config["architecture_search"][phase]["seeds"])
            if expected_seeds.setdefault(stage, seeds) != seeds:
                raise ValueError(f"{run}: planned seeds differ from other runs in stage {stage}")
            if int(config["seed"]) != summary["seed"] or list(records) != config["experiment"]["selected_models"]:
                raise ValueError(f"{run}: completed model list or seed differs from the configuration")
            if stage == "C":
                if lock is None or set(records) != set(lock["finalists"]) or any(
                        config["experiment"]["models"][name] != lock["finalists"][name] for name in records):
                    raise ValueError(f"{run}: final models differ from the validation lock")
            if any(row["training_cohort"] != "union" or row["training"]["training_labels"] != identity["budget"]
                   or ("test" in row) != (stage == "C") for row in records.values()):
                raise ValueError(f"{run}: inconsistent training budgets or exploratory test access")
            cohorts = verify_cohorts(run, summary["cohorts"], identity["budget"], stage)
            if stage not in cohorts_by_stage:
                cohorts_by_stage[stage] = cohorts
            else:
                counterpart = cohorts_by_stage[stage]
                if cohorts.keys() != counterpart.keys() or any(
                        not np.array_equal(ids, counterpart[name]) for name, ids in cohorts.items()):
                    raise ValueError(f"{run}: runs within a stage must use the same cohort IDs")
            data_id = (summary["dataset"], summary["data_sha256"])
            if common_data is None:
                common_data = data_id
            elif data_id != common_data:
                raise ValueError(f"{run}: source data differs between architecture-search runs")
            full_splits = ("val", "test") if stage == "C" else ("val",)
            for split in full_splits:
                meta, scores, probabilities = verify_predictions(
                    run, records, split, cohorts[split], summary["cohorts"][split]["n_positive"])
                snapshot = metadata_by_stage_split.setdefault((stage, split), meta)
                if not snapshot.equals(meta):
                    raise ValueError(f"{run}: times or labels differ across seeds for {split}")
                rows = finalists if stage == "C" else trials
                rows.extend(split_row(identity, name, config, summary, split, result[split]["quality"], result[split]["inference"])
                            for name, result in records.items())
                if stage != "C":
                    continue
                if split == "val":
                    for window, ix in validation_windows(meta, cohorts, summary).items():
                        window_meta = meta.iloc[ix]
                        window_scores = {name: values[ix] for name, values in scores.items()}
                        for name, values in window_scores.items():
                            metric = evaluate(window_meta.isFraud.to_numpy(), values, records[name]["val"]["threshold"],
                                              config["evaluation"]["top_k"], probabilities[name][ix],
                                              window_meta.TransactionID.to_numpy())
                            finalists.append(split_row(identity, name, config, summary, window, metric))
                        if window in HOLDOUTS:
                            point, block = paired(identity, window, window_meta, window_scores, args.bootstrap_repeats)
                            differences.extend(point)
                            intervals.extend(block)
                else:
                    point, block = paired(identity, split, meta, scores, args.bootstrap_repeats)
                    differences.extend(point)
                    intervals.extend(block)
                    subgroups.extend(subgroup_rows(identity, config, summary, run, meta, scores, cohorts["val"]))
            learning.extend(history_rows(identity, run, summary))
            manifest.append(save_run_manifest(args.runs, args.out, run, identity, summary))
    for smaller, larger in zip(sorted(cohorts_by_stage), sorted(cohorts_by_stage)[1:]):
        if any(not np.isin(cohorts_by_stage[smaller][key], cohorts_by_stage[larger][key]).all()
               for key in ("A", "B", "union")):
            raise ValueError(f"Training labels are not nested across stages {smaller} and {larger}")
    for stage, name in (("A", "screening_core.json"), ("A", "screening.json"), ("B", "refinement.json")):
        if name in registry_hashes:
            verify_registry(args.runs / name, [row for row in trials if row["stage"] == stage], expected_seeds.get(stage))
    csv_tables = {
        "trials": trials, "finalists": finalists, "learning_curves": learning, "paired_differences": differences,
        "block_intervals": intervals, "subgroups": subgroups,
        "seed_summary": seed_means(trials + finalists, [
            "stage", "model", "split", "cohort_sha256", "training_cohort_sha256", "configuration_sha256", "code_sha256",
        ]),
        "paired_seed_summary": seed_means(differences, ["stage", "split", "model", "reference"]),
    }
    for name, table in csv_tables.items():
        write_csv(args.out / f"{name}.csv", table)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for _, directory in stages(args.runs):
        for plan in directory.rglob("resolved_plan.yaml"):
            destination = args.out / "configs" / plan.relative_to(args.runs)
            destination.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(plan, destination)
    for name in registry_hashes:
        shutil.copyfile(args.runs / name, args.out / name)
    status = {"completed_runs": {stage: sum(run["stage"] == stage for run in manifest) for stage in STAGES},
              "incomplete_runs": incomplete(args.runs), "registries_sha256": registry_hashes,
              "bootstrap_repeats": args.bootstrap_repeats,
              "configured_seeds": {stage: sorted(seeds) for stage, seeds in expected_seeds.items()},
              "final_seeds": sorted({row["seed"] for row in finalists}),
              "test_status": next((row["test_status"] for row in finalists if row["split"] == "test"), None)}
    (args.out / "status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if trials:
        frame = pd.DataFrame(trials)
        numeric_sweep(frame, "width", "Hidden width", args.out)
        numeric_sweep(frame, "depth", "Temporal transaction-to-transaction hops", args.out)
        numeric_sweep(frame, "fanout", "First-hop neighbors per relation", args.out)
        aggregation_plot(frame, args.out)
        parameter_plot(frame, args.out)
    pareto_plot(finalists + trials, args.out)
    convergence_plot(learning, trials + finalists, args.out)
    print(f"Verified {len(manifest)} runs, {len(trials)} trial rows and {len(finalists)} final evaluations")


if __name__ == "__main__":
    main()
