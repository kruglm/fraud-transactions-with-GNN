"""Summarize width search and compare its frozen models on identical IEEE-CIS IDs."""
import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from confirmatory_report import aligned_predictions, load_runs, save_manifest, table_rows
from message_report import FACTORIAL, holm
from research_report import plt, save, write_csv
from fraudgnn.metrics import paired_ap_effects


AP = "average_precision"


def outputs(root):
    return [record for record in load_runs(root) if "interrupted" not in record[0].relative_to(root).parts]


def trial_rows(root, records):
    lookup = {str(path.relative_to(root)): (config, summary) for path, summary, config, _ in records}
    for row in table_rows(root, records):
        cfg, summary = lookup[row["run"]]
        experiment = cfg["experiment"]
        spec = experiment["models"][row["model"]]
        model = {**cfg["model"], **spec["model"]}
        train = {**cfg["train"], **spec.get("train", {})}
        architecture = model["architecture"] if model["name"] == "gnn" else model["name"]
        message_steps = None
        if architecture == "bipartite":
            message_steps = model["layers"]
        elif architecture == "temporal_relation":
            message_steps = model["temporal_depth"]
        yield {**row, "phase": experiment["capacity_stage"], "budget": experiment["budget"],
               "trial": spec.get("capacity_family", row["model"]), "architecture": architecture,
               "hidden_width": model["hidden"], "head_layers": model.get("head_layers", 1),
               "dropout": model["dropout"], "message_steps": message_steps, "decoder_embeddings": model.get("embedding_dim")
               if architecture == "mlp_embeddings" else None,
               "entity_embeddings": model["embeddings"] if architecture == "temporal_relation" else None,
               "temporal_fanout": model["temporal_fanout"] if architecture == "temporal_relation" else None,
               "trainable_parameters": summary["models"][row["model"]]["training"].get("trainable_parameters"),
               "lr": train["lr"], "weight_decay": train["weight_decay"], "epochs": train["epochs"],
               "test_status": "exploratory_reused_ieee_cis" if row["split"] == "test" else ""}


def cohorts(summary):
    return {name: data["sha256_ordered_ids_int64_le"] for name, data in summary["cohorts"].items()}


def compare_width32_screen(runs, reference):
    baseline = reference/"screening"/"seed_42"/"research_summary.json"
    repeated = runs/"width"/"w32"/"seed_42"/"research_summary.json"
    if not baseline.exists() or not repeated.exists():
        return []
    before, after = (json.loads(path.read_text()) for path in (baseline, repeated))
    if before["data_sha256"] != after["data_sha256"] or cohorts(before) != cohorts(after):
        raise ValueError("The width-32 screen and its reference do not share the validation cohorts")
    rows = []
    for model, result in after["models"].items():
        original = model.removeprefix("w32_")
        previous = before["models"][original]["val"]["quality"][AP]
        repeated_ap = result["val"]["quality"][AP]
        rows.append({"model": original, "validation_ap_original": previous, "validation_ap_repeated": repeated_ap,
                     "ap_delta": repeated_ap-previous, "parameters": result["training"]["parameters"]})
    return rows


def matched_results(reference, records, repetitions):
    repeats, value_rows, block_rows = [], [], []
    for path, current, cfg, _ in records:
        if cfg["experiment"]["capacity_stage"] != "final":
            continue
        seed = current["seed"]
        reference_path = reference/"final"/f"seed_{seed}"
        stored = json.loads((reference_path/"research_summary.json").read_text())
        fixed = json.loads((reference_path/"config.json").read_text())["experiment"]["selection_lock"]
        if current["data_sha256"] != stored["data_sha256"] or cohorts(current) != cohorts(stored):
            raise ValueError(f"{path}: original and capacity experiments have different cohorts or data")
        selected = {f"{role}_original": fixed[role]["winner"] for role in ("graph", "history")}
        selected.update(catboost_original="catboost_raw", mlp_history_original="mlp_history",
                        root_original="root_only", uniform_original="full")
        meta, score = aligned_predictions(path, list(current["models"]))
        ref_meta, ref_score = aligned_predictions(reference_path, list(dict.fromkeys(selected.values())))
        if not meta.equals(ref_meta):
            raise ValueError(f"{path}: the capacity test scores are not paired by ID, time, and label")
        score.update({label: ref_score[name] for label, name in selected.items()})
        labels, times = meta.isFraud.to_numpy(), meta.TransactionDT.to_numpy()
        repeats.append(seed)
        for label in score:
            model = stored["models"][selected[label]] if label in selected else current["models"][label]
            costs = model["training"]
            metrics = model["test"]["quality"]
            value_rows.append({"seed": seed, "model": label, "original_model": selected.get(label),
                               "budget": costs["training_labels"], "targets": len(meta),
                               **{name: metrics[name] for name in (AP, "roc_auc", "pr_auc_trapezoid", "brier", "ece")},
                               **{f"precision@{k}": value["precision"] for k, value in metrics["top_k"].items()},
                               **{f"recall@{k}": value["recall"] for k, value in metrics["top_k"].items()},
                               "parameters": costs.get("parameters"), "total_train_s": costs["total_train_s"],
                               "inference_s": model["test"]["inference"]["pipeline_wall_s"]})
        factorial_names = dict(zip(("root_only", "entity_only", "neighbors", "full"),
                                   ("matched_root", "matched_entities", "wide_neighbors", "wide_graph")))
        effects = {key: tuple((factorial_names[name], c) for name, c in terms) for key, terms in FACTORIAL.items()}
        effects.update({f"wide_graph_minus_{model}": (("wide_graph", 1), (model, -1)) for model in score
                        if model not in {"wide_graph", *factorial_names.values()}})
        effects["matched_mlp_history_minus_mlp_history_original"] = (
            ("matched_mlp_history", 1), ("mlp_history_original", -1))
        effects["tuned_mlp_minus_mlp_history_original"] = (("tuned_mlp", 1), ("mlp_history_original", -1))
        if repetitions:
            for period in (.5, 1, 2, 7):
                computed = paired_ap_effects(labels, score, effects, times, period*86400, repetitions, seed)
                rows = []
                for key, values in computed.items():
                    lo, hi = values.pop("interval_95") or (None, None)
                    rows.append({"seed": seed, "effect": key, "block_days": period, "lo_95": lo, "hi_95": hi,
                                 "kind": "primary" if key == "wide_graph_minus_graph_original" else "secondary", **values})
                if period == 1:
                    holm(rows)
                block_rows.extend(rows)
    if not repeats:
        raise ValueError("The frozen capacity series has no test results")
    if len(set(repeats)) != len(repeats):
        raise ValueError("A capacity test seed was included more than once")
    return value_rows, block_rows


def figures(trials, tests, destination):
    selected = trials.loc[trials.phase.isin(("width", "extension")) & trials.split.eq("val")]
    labels = {
        "root_only": "Root-only", "entity_only": "Entity embeddings", "neighbors": "Messages only",
        "full": "Embeddings + messages", "decay_relation_fixed": "Temporal decay", "mlp_raw": "MLP",
        "mlp_history": "MLP + history", "mlp_embeddings": "Categorical-embedding MLP",
        "sage": "GraphSAGE", "relational_sage": "Relational GraphSAGE",
    }
    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for model, series in selected.groupby("trial"):
        data = series.groupby("hidden_width")[AP].mean()
        axis.plot(data.index, data, marker="o", label=labels.get(model, model))
    axis.set(xlabel="Hidden width", ylabel="Validation average precision", xticks=sorted(selected.hidden_width.unique()))
    axis.grid(alpha=.22)
    axis.legend(fontsize=8, ncol=2)
    save(fig, destination/"capacity_width")

    frame = pd.DataFrame(tests)
    ordered = frame.groupby("model")[AP].mean().sort_values().index
    labels = {
        "catboost_original": "CatBoost", "history_original": "LightGBM + history",
        "wide_neighbors": "Wide messages only", "matched_root": "Wide root-only",
        "tuned_mlp": "Tuned MLP", "wide_graph": "Wide temporal GNN",
        "root_original": "Root-only (32)", "matched_entities": "Wide entity embeddings",
        "uniform_original": "Uniform temporal GNN (32)", "graph_original": "Selected temporal GNN (32)",
        "wide_bipartite": "Wide GraphSAGE", "mlp_history_original": "MLP + history (32)",
        "matched_mlp_history": "Matched MLP + history",
    }
    fig, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    for position, name in enumerate(ordered):
        points = frame.loc[frame.model.eq(name), AP]
        axis.scatter(points, [position]*len(points), color="#4d7b8d" if name.endswith("_original") else "#2a8779", zorder=3)
        axis.scatter(points.mean(), position, marker="|", color="#182e40", s=180, zorder=4)
    axis.set(xlabel="Exploratory test average precision", yticks=range(len(ordered)),
             yticklabels=[labels.get(name, name.replace("_", " ")) for name in ordered])
    axis.grid(axis="x", alpha=.22)
    save(fig, destination/"capacity_retest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-repeats", type=int, default=5000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = outputs(args.runs)
    lock = json.loads((args.runs/"capacity_selection.json").read_text())
    for path, summary, config, _ in records:
        experiment = config["experiment"]
        if experiment["capacity_stage"] == "final":
            if experiment["capacity_selection"] != lock or set(summary["models"]) != set(lock["final_trials"]):
                raise ValueError(f"{path}: the retest differs from the frozen capacity selection")
        elif any("test" in result for result in summary["models"].values()):
            raise ValueError(f"{path}: validation-only trials must not evaluate the test set")
    data = list(trial_rows(args.runs, records))
    write_csv(args.out/"trials.csv", data)
    table = pd.DataFrame(data)
    for (phase, split), rows in table.groupby(["phase", "split"]):
        if rows.cohort.nunique() != 1 or rows.training_labels.nunique() != 1:
            raise ValueError(f"{phase}, {split}: different scoring cohorts or label budgets")
    save_manifest(args.runs, records, args.out)
    write_csv(args.out/"width32_replay.csv", compare_width32_screen(args.runs, args.reference))
    with threadpool_limits(limits=2):
        test, blocks = matched_results(args.reference, records, args.bootstrap_repeats)
    write_csv(args.out/"matched_test.csv", test)
    write_csv(args.out/"block_intervals.csv", [row for row in blocks if row["block_days"] != 7])
    write_csv(args.out/"seven_day_intervals.csv", [row for row in blocks if row["block_days"] == 7])
    result = pd.DataFrame(test)
    average = result.groupby("model").agg(ap_mean=(AP, "mean"), ap_sd=(AP, "std"),
        seeds=("seed", "nunique"), parameters=("parameters", "mean"), train_s=("total_train_s", "mean"),
        inference_s=("inference_s", "mean"))
    average.to_csv(args.out/"matched_test_summary.csv")
    figures(table, test, args.out)
    for name in ("width_scores.json", "capacity_selection.json"):
        (args.out/name).write_bytes((args.runs/name).read_bytes())


if __name__ == "__main__":
    main()
