"""Publish paired temporal-message study summaries from private run artifacts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from confirmatory_report import aligned_predictions, load_runs, save_manifest, table_rows
from research_report import plt, save, write_csv
from fraudgnn.metrics import paired_ap_effects, ranked_indices, ranking
from fraudgnn.research_analysis import error_overlap


FACTORIAL = {
    "entity_without_messages": (("entity_only", 1), ("root_only", -1)),
    "messages_without_entities": (("neighbors", 1), ("root_only", -1)),
    "entity_with_messages": (("full", 1), ("neighbors", -1)),
    "messages_with_entities": (("full", 1), ("entity_only", -1)),
    "interaction": (("full", 1), ("neighbors", -1), ("entity_only", -1), ("root_only", 1)),
}
FACTOR_NAMES = ("root_only", "entity_only", "neighbors", "full")
ALERT_BUDGETS = (100, 500, 1000)
AP = "average_precision"
MODEL_LABELS = {
    "root_only": "A. Только признаки корня", "entity_only": "B. Эмбеддинги сущностей",
    "neighbors": "C. Сообщения соседей", "full": "D. Эмбеддинги и сообщения",
    "sage": "GraphSAGE", "relational_sage": "Relational GraphSAGE",
    "decay_relation_fixed": "Temporal GNN, масштабы по отношениям",
    "lightgbm_history": "LightGBM, прежняя история", "lightgbm_raw": "LightGBM, исходные поля",
    "lightgbm_compact": "LightGBM, компактная история", "lightgbm_extended": "LightGBM, расширенная история",
    "catboost_raw": "CatBoost, исходные поля", "mlp_gate": "MLP, входы gate",
    "temporal_gate": "Temporal GNN с gate", "mlp_history": "MLP, расширенная история",
    "mlp_raw": "MLP, исходные поля", "mlp_embeddings": "MLP, категориальные эмбеддинги",
    "hybrid_sage": r"GraphSAGE $\to$ LightGBM", "hybrid_mlp": r"MLP $\to$ LightGBM",
    "hybrid_entities": r"Эмбеддинги сущностей $\to$ LightGBM",
    "selected_temporal_hybrid": r"Temporal GNN и история $\to$ LightGBM",
}


def choices(config):
    lock = config["experiment"].get("selection_lock") or {}
    return tuple(lock.get(role, {}).get("winner") for role in ("graph", "history"))


def run_fields(path, summary, config):
    phase = config["experiment"]["phase"]
    return {"series": path.parent.name, "phase": phase, "dataset": summary["dataset"],
            "budget": config["experiment"]["budget"], "seed": summary["seed"],
            "selection_graph": choices(config)[0], "selection_history": choices(config)[1]}


def measurements(root, records):
    lookup = {str(run.relative_to(root)): (run, data, config) for run, data, config, _ in records}
    for record in table_rows(root, records):
        path, data, cfg = lookup[record["run"]]
        name, split = record["model"], record["split"]
        result = data["models"][name]
        timing, cost = result[split]["inference"], result["training"]
        variant = cfg["experiment"]["models"][name]
        model = {**cfg["model"], **variant["model"]}
        history_s = cost.get("history_feature_s", 0.)
        graph_required = model["name"] == "gnn" and (model["architecture"] == "bipartite"
                         or model["temporal_depth"] or model["embeddings"])
        graph_s = data["graph_build_s"] if graph_required or history_s else 0.
        stages = ("stage_a", "stage_b") if result["group"] == "hybrid" else ("stage_b",)
        preprocess_s = sum(data["preprocessing"][stage]["preprocessing_s"] for stage in stages)
        full_inference = record["inference_s"]+graph_s+history_s
        yield {
            **record, **run_fields(path, data, cfg), "family": result["group"],
            "test_status": ("exploratory_reused_ieee_cis" if data["dataset"] == "ieee-cis"
                            else "independent_simulated_test") if split == "test" else "",
            "fit_and_prepare_s": record["train_s"]+graph_s+preprocess_s,
            "graph_build_s": graph_s, "history_build_s": history_s, "preprocessing_s": preprocess_s,
            "preprocessing_cache_hit": all(data["preprocessing"][stage]["cache_hit"] for stage in stages),
            "inference_with_graph_and_history_s": full_inference,
            "inference_with_preprocessing_s": full_inference+preprocess_s,
            "throughput_per_s": timing["wall_throughput_per_s"],
            "throughput_with_graph_and_history_per_s": record["targets"]/full_inference,
            "model_peak_training_rss_bytes": cost.get("peak_rss_bytes"),
            "model_peak_training_gpu_allocated_bytes": cost.get("peak_gpu_allocated_bytes"),
            "run_peak_rss_bytes": data.get("peak_process_rss_bytes"), "run_peak_gpu_bytes": data.get("peak_process_gpu_bytes"),
            "sampling_s": timing.get("sampling_s"), "embedding_extraction_train_s": cost.get("embedding_extraction_train_s"),
            "embedding_extraction_s": timing.get("embedding_extraction_s"),
            "trainable_parameters": cost.get("trainable_parameters"),
            "tau_hours": json.dumps(cost.get("tau_hours")) if "tau_hours" in cost else None,
            "tree_leaves": cost.get("leaves", cost.get("fitted_tree_leaves")),
        }


def summary(rows):
    frame = pd.DataFrame(rows)
    groups = ["series", "phase", "dataset", "budget", "model", "split", "cohort", "configuration", "commit"]
    if frame.duplicated([*groups, "seed"]).any():
        raise ValueError("Duplicate seed for the same model, version, configuration, and cohort")
    metrics = [name for name in frame.select_dtypes(include="number").columns
               if name not in {*groups, "seed"}]
    aggregated = frame.groupby(groups, dropna=False)[metrics].agg(["mean", "std"])
    aggregated.columns = [f"{name}_{'sd' if stat == 'std' else stat}" for name, stat in aggregated.columns]
    aggregated["n_seeds"] = frame.groupby(groups, dropna=False).seed.nunique()
    return aggregated.reset_index()


def holm(rows):
    eligible = sorted((row for row in rows if row["kind"] != "primary" and "p_value_block" in row),
                      key=lambda row: row["p_value_block"])
    largest = 0.
    for index, row in enumerate(eligible):
        largest = max(largest, min(1., (len(eligible)-index)*row["p_value_block"]))
        row["p_value_holm"] = largest


def block_inference(fields, scores, labels, times, repeats):
    graph, reference = fields["selection_graph"], fields["selection_history"]
    effects = dict(FACTORIAL)
    effects["locked_primary"] = ((graph, 1), (reference, -1))
    effects.update({f"{name}_vs_history": ((name, 1), (reference, -1))
                    for name in scores if name not in {graph, reference}})
    best_tabular = fields["screening_best_tabular"]
    if best_tabular in scores and best_tabular != reference:
        effects.update({f"{name}_vs_best_tabular": ((name, 1), (best_tabular, -1))
                        for name in scores if name != best_tabular})
    if {"temporal_gate", "mlp_gate"} <= scores.keys():
        effects["gate_vs_equal_input_mlp"] = (("temporal_gate", 1), ("mlp_gate", -1))
    for days in (.5, 1., 2., 7.):
        result = paired_ap_effects(labels, scores, effects, times, days*86400, repeats, fields["seed"])
        rows = []
        for contrast, values in result.items():
            low, high = values.pop("interval_95") or (None, None)
            rows.append({**fields, "effect": contrast, "kind": "primary" if contrast == "locked_primary" else "secondary",
                         "block_days": days, "lo_95": low, "hi_95": high, **values})
        if days == 1:
            holm(rows)
        yield from rows


def degree_groups(name, validation, degree):
    observed = validation[validation > 0]
    bounds = np.quantile(observed, [1/3, 2/3]) if len(observed) else (0, 0)
    level = np.searchsorted(bounds, degree, side="left")
    yield name, "None", degree == 0, (0, 0)
    limits = ((0, bounds[0]), (bounds[0], bounds[1]), (bounds[1], None))
    for code, label in enumerate(("Low", "Medium", "High")):
        yield name, label, (degree > 0) & (level == code), limits[code]


def recency_groups(factor, ages, prefix=""):
    intervals = (
        ("Within 1 hour", ages <= 1),
        ("1–24 hours", (ages > 1) & (ages <= 24)),
        ("1–7 days", (ages > 24) & (ages <= 168)),
        ("Older than 7 days", np.isfinite(ages) & (ages > 168)),
        ("No history", ~np.isfinite(ages)),
    )
    for label, mask in intervals:
        yield factor, prefix+label, mask, (None, None)


def slice_groups(path, meta, relations, periods, fanout):
    with np.load(path/"history_slices.npz", allow_pickle=False) as data:
        if "test_ids" in data and not np.array_equal(data["test_ids"], meta.TransactionID):
            raise ValueError(f"{path}: history slices do not match test IDs")
        validation, test = data["val_history"], data["test_history"]
        yield from degree_groups("degree", validation.sum(axis=1), test.sum(axis=1))
        yield from degree_groups("degree_under_fanout", np.minimum(validation, fanout).sum(axis=1),
                                 np.minimum(test, fanout).sum(axis=1))
        ages = data["test_age_hours"]
        yield from recency_groups("recency", ages.min(axis=1))
        for index, name in enumerate(relations):
            yield from recency_groups("relation_recency", ages[:, index], f"{name} · ")
        novel = data["test_novel"]
        # Earlier validation-only artifacts omit availability; full runs supply it.
        available = data["test_available"] if "test_available" in data else (data["test_history"] > 0) | novel
        yield "novelty", "All observed values seen", (available.any(axis=1)) & ~novel.any(axis=1), (None, None)
        yield "novelty", "Some observed values new", novel.any(axis=1) & (available & ~novel).any(axis=1), (None, None)
        yield "novelty", "Every observed value new", novel.any(axis=1) & ~(available & ~novel).any(axis=1), (None, None)
        if "test_pair_novel" in data:
            pair, present = data["test_pair_novel"], data["test_pair_available"]
            names = ("CUSTOMER_ID", "TERMINAL_ID") if "CUSTOMER_ID" in relations else ("card1", "P_emaildomain")
            pair_value_new = novel[:, [relations.index(name) for name in names]].any(axis=1)
            yield "pair", "Previously observed pair", present & ~pair, (None, None)
            yield "pair", "New pair with familiar values", present & pair & ~pair_value_new, (None, None)
            yield "pair", "New pair with a new value", present & pair & pair_value_new, (None, None)
        for index, name in enumerate(relations):
            yield "relation_with_history", name, data["test_history"][:, index] > 0, (None, None)
    for week in np.unique(periods):
        yield "week", str(week), periods == week, (None, None)


def slices_and_alerts(path, data, fields, scores, meta, fanout):
    ids, labels, times = (meta[name].to_numpy() for name in ("TransactionID", "isFraud", "TransactionDT"))
    periods = 1+((times-times.min())//(7*86400)).astype(int)
    reference, graph = fields["selection_history"], fields["selection_graph"]
    methods = tuple(dict.fromkeys((*FACTOR_NAMES, graph, reference, "catboost_raw", "lightgbm_raw", "selected_temporal_hybrid")))
    methods = [name for name in methods if name in scores]
    global_alerts = {model: ranked_indices(scores[model], ids)[:max(ALERT_BUDGETS)] for model in methods}
    for family, group, mask, (lower, upper) in slice_groups(path, meta, data["relations"], periods, fanout):
        if not mask.any() and family not in {"degree", "degree_under_fanout"}:
            continue
        indices = np.flatnonzero(mask)
        for model in methods:
            row = {**fields, "factor": family, "group": group, "model": model,
                   "degree_lower_exclusive": lower if group != "None" else None, "degree_upper_inclusive": upper,
                   "targets": len(indices), "positive": int(labels[indices].sum()),
                   **ranking(labels[indices], scores[model][indices])}
            ranked = indices[ranked_indices(scores[model][indices], ids[indices])]
            for budget in ALERT_BUDGETS:
                count = min(len(indices), budget)
                row[f"precision@{budget}"] = labels[ranked[:count]].mean() if count else None
                if family == "week":
                    flagged = global_alerts[model][:budget]
                    alerts = flagged[periods[flagged] == int(group)]
                    row[f"global_alerts@{budget}"] = len(alerts)
                    row[f"global_alert_hits@{budget}"] = int(labels[alerts].sum())
            yield "subgroups", row
    for tabular in dict.fromkeys((reference, "catboost_raw")):
        if tabular in scores:
            for comparison in dict.fromkeys((graph, "selected_temporal_hybrid", "full", "entity_only")):
                if comparison not in scores or comparison == tabular:
                    continue
                for budget in ALERT_BUDGETS:
                    yield "alert_overlap", {**fields, "reference": tabular, "model": comparison,
                                            **error_overlap(labels, scores[tabular], scores[comparison], budget, ids)}


def secondary_tables(records, repeats, best_tabular):
    tables = {name: [] for name in ("factorial", "subgroups", "alert_overlap", "blocks_primary_secondary",
                                    "blocks_seven_days", "sampling", "relation_removal")}
    for path, data, config, _ in records:
        fields = {**run_fields(path, data, config), "screening_best_tabular": best_tabular}
        by_split = {}
        for model, result in data["models"].items():
            for split in ("val", "test"):
                if split not in result:
                    continue
                evaluation = result[split]
                by_split.setdefault(split, {})[model] = evaluation["quality"][AP]
                sampling = evaluation["inference"].get("sampling")
                if sampling:
                    by_relation = sampling["historical_edges_by_relation"]
                    totals = {key: value for key, value in sampling.items() if not isinstance(value, dict)}
                    for relation, count in by_relation.items():
                        tables["sampling"].append({**fields, "model": model, "split": split, "relation": relation,
                                                   "historical_edges": count, "edges_per_root": count/totals["roots"],
                                                   "selected": sampling["selected_relations"][relation], **totals})
        for split, aps in by_split.items():
            if set(FACTOR_NAMES) <= aps.keys() and all(aps[name] is not None for name in FACTOR_NAMES):
                effects = {label: sum(c*aps[name] for name, c in terms) for label, terms in FACTORIAL.items()}
                tables["factorial"].append({**fields, "split": split, **{name: aps[name] for name in FACTOR_NAMES}, **effects})
        graph, reference = choices(config)
        if fields["phase"] in {"final", "external"} and graph in by_split.get("test", {}) and reference in by_split["test"]:
            meta, scores = aligned_predictions(path, list(by_split["test"]))
            graph_options = config["experiment"]["models"][graph]["model"]
            fanout = graph_options.get("temporal_fanout", config["model"]["temporal_fanout"])
            for table, row in slices_and_alerts(path, data, fields, scores, meta, fanout):
                tables[table].append(row)
            if repeats:
                for row in block_inference(fields, scores, meta.isFraud.to_numpy(), meta.TransactionDT.to_numpy(), repeats):
                    table = "blocks_seven_days" if row["block_days"] == 7 else "blocks_primary_secondary"
                    tables[table].append(row)
        removal = path/"relation_removal_validation.json"
        if removal.is_file():
            for group, values in json.loads(removal.read_text()).items():
                tables["relation_removal"].append({**fields, "relation_group": group,
                    "relations": " ".join(values["relations"]), "masked_ap": values[AP], "intact_ap": by_split["val"][graph],
                    "ap_loss": by_split["val"][graph]-values[AP]})
    return tables


def plotted_series(frame, column, x_axis, label_map):
    fig, axis = plt.subplots(figsize=(7.1, 3.8), layout="constrained")
    for model, label in label_map.items():
        subset = frame.loc[frame.model.eq(model)].sort_values(x_axis)
        if not subset.empty:
            axis.errorbar(subset[x_axis], subset[f"{column}_mean"], yerr=subset[f"{column}_sd"].fillna(0.),
                          marker="o", capsize=3, label=label)
    axis.set_ylabel("Average precision")
    axis.grid(alpha=.22)
    axis.legend(fontsize=8, loc="best")
    return fig, axis


def paper_table(aggregate, output):
    final = aggregate.loc[aggregate.phase.eq("final") & aggregate.split.eq("test")]
    if final.empty:
        return
    header = r"""\newcommand{\MessageModelTable}{%
\small
\begin{tabularx}{\linewidth}{@{}Xrrrr@{}}
\toprule
Модель & AP & SD & История, с & Инференс, с \\
\midrule
"""
    rows = []
    for _, row in final.sort_values(AP+"_mean", ascending=False).iterrows():
        label = MODEL_LABELS.get(row.model, row.model.replace("_", r"\_"))
        sd = "--" if pd.isna(row[AP+"_sd"]) else f"{row[AP+'_sd']:.4f}"
        rows.append(f"{label} & {row[AP+'_mean']:.4f} & {sd} & {row.history_build_s_mean:.2f} "
                    f"& {row.inference_s_mean:.2f} "+r"\\")
    output.write_text(header+"\n".join(rows)+"\n\\bottomrule\n\\end{tabularx}}\n", encoding="utf-8")


def plots(out, aggregate, tables, curves):
    testing = aggregate.loc[aggregate.split.eq("test") & aggregate.dataset.eq("ieee-cis")]
    final = testing.loc[testing.phase.eq("final")]
    if final.empty:
        final = aggregate.loc[aggregate.split.eq("test") & aggregate.phase.eq("final")]
    if not final.empty:
        matching = tables["factorial"]
        sample = next((row for row in matching if row["phase"] == "final" and row["split"] == "test"), None)
        if sample is None:
            raise ValueError("The final phase must provide all four factorial groups")
        graph, reference = sample["selection_graph"], sample["selection_history"]
        labels = {reference: "Locked tabular history", "root_only": "A · Root features", "entity_only": "B · Entity embeddings",
                  "neighbors": "C · Historical messages", "full": "D · Embeddings + messages"}
        labels.setdefault(graph, "Locked temporal GNN")
        fig, axis = plotted_series(curves, AP, "budget", labels)
        budgets = sorted(curves.budget.unique())
        axis.set(xlabel="Labeled training transactions", xscale="log", xticks=budgets,
                 xticklabels=[f"{n:,}" for n in budgets])
        axis.minorticks_off()
        save(fig, out/"label_budget")

        rows = [row for row in matching if row["phase"] == "final" and row["split"] == "test"]
        fig, axis = plt.subplots(figsize=(7.1, 3.5), layout="constrained")
        titles = ["Entity\n(no messages)", "Messages\n(no entities)", "Entity\n(with messages)",
                  "Messages\n(with entities)", "Interaction"]
        for index, name in enumerate(FACTORIAL):
            values = np.array([row[name] for row in rows])
            axis.bar(index, values.mean(), color="#2a7481" if values.mean() >= 0 else "#b35b47")
            axis.scatter(index+np.linspace(-.11, .11, len(values)), values, s=14, color="#193441", zorder=5)
        axis.set(ylabel="Paired test AP difference", xticks=range(len(titles)), xticklabels=titles)
        axis.axhline(0, color="#657479", linewidth=.8)
        save(fig, out/"factorial_effects")

        fig, axis = plt.subplots(figsize=(7.1, 4.1), layout="constrained")
        x = "inference_with_graph_and_history_s_mean"
        ordered = final.sort_values(x)
        best = ordered[AP+"_mean"].cummax().shift(fill_value=-np.inf)
        frontier = ordered.loc[ordered[AP+"_mean"] > best]
        axis.plot(frontier[x], frontier[AP+"_mean"], color="#176d76", linewidth=1.6, marker="o", label="Pareto frontier")
        axis.scatter(ordered[x], ordered[AP+"_mean"], color="#526a7c", s=23, alpha=.7, label="Main-budget models")
        annotations = {
            graph: "Temporal GNN", reference: "LightGBM + history", "catboost_raw": "CatBoost",
            "hybrid_sage": "GraphSAGE hybrid", "mlp_history": "MLP + history",
        }
        for model, label in annotations.items():
            for _, point in ordered.loc[ordered.model.eq(model)].iterrows():
                edge = point[x] > ordered[x].max()*.65
                axis.annotate(label, (point[x], point[AP+"_mean"]), xytext=(-4 if edge else 4, 5),
                              ha="right" if edge else "left", textcoords="offset points", fontsize=7)
        axis.set(xlabel="Test pipeline + graph and feature preparation (s)", ylabel="Average precision", xscale="log")
        axis.legend(fontsize=8, loc="best")
        save(fig, out/"pareto")

        data = pd.DataFrame(tables["subgroups"])
        if not data.empty:
            for factor, order, xlabel, filename in (
                ("degree", ("None", "Low", "Medium", "High"), "Validation-defined degree", "by_degree"),
                ("week", None, "Test week", "by_week")):
                subset = data.loc[data.phase.eq("final") & data.factor.eq(factor)].copy()
                if subset.empty:
                    continue
                groups = list(order) if order else sorted(subset.group.unique(), key=int)
                subset["position"] = subset.group.map(dict(zip(groups, range(len(groups)))))
                means = subset.groupby(["model", "position"])[AP].agg(["mean", "std"]).reset_index()
                means = means.rename(columns={"mean": AP+"_mean", "std": AP+"_sd"})
                fig, axis = plotted_series(means, AP, "position", {name: labels[name] for name in dict.fromkeys((graph, reference, "entity_only"))})
                axis.set(xlabel=xlabel, xticks=range(len(groups)), xticklabels=groups)
                save(fig, out/filename)

        comparisons = pd.DataFrame(tables["alert_overlap"])
        if not comparisons.empty:
            comparison = comparisons.loc[comparisons.phase.eq("final") & comparisons.model.eq(graph)]
            if not comparison.empty:
                references = list(dict.fromkeys(comparison.reference))
                fig, axes = plt.subplots(1, len(references), squeeze=False, figsize=(7.1, 3.8),
                                         sharey=True, layout="constrained")
                for tabular, axis in zip(references, axes[0]):
                    data = comparison.loc[comparison.reference.eq(tabular)].groupby("budget")[
                        ["both", "boost_only", "gnn_only"]].mean()
                    data.rename(columns={"both": "Both", "boost_only": "Tabular only", "gnn_only": "Temporal only"}).plot.bar(
                        ax=axis, color=["#8496a6", "#296697", "#1a8179"], rot=0, legend=False)
                    titles = {"catboost_raw": "CatBoost", "lightgbm_history": "LightGBM + history"}
                    axis.set(title=titles.get(tabular, tabular.replace("_", " ")), xlabel="Alert budget")
                axes[0, 0].set_ylabel("Mean true positives")
                fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=8)
                save(fig, out/"alert_overlap")

    screen = aggregate.loc[aggregate.phase.eq("screening") & aggregate.split.eq("val")]
    horizons = (("1 h", "1h"), ("24 h", "24h"), ("7 d", "7d"), ("30 d", "30d"), ("Full", None))
    if not screen.empty and screen.model.eq("full").any():
        fig, axis = plt.subplots(figsize=(7.1, 3.8), layout="constrained")
        for prefix, label in (("decay", "Exponential decay"), ("window", "Hard window")):
            models = [f"{prefix}_{name}" if name else "full" for _, name in horizons]
            values = screen.drop_duplicates("model").set_index("model").reindex(models)[AP+"_mean"]
            axis.plot(range(len(horizons)), values, marker="o", label=label)
        axis.set(ylabel="Validation average precision", xlabel="Time scale or window",
                 xticks=range(len(horizons)), xticklabels=[label for label, _ in horizons])
        axis.legend()
        axis.grid(alpha=.22)
        save(fig, out/"time_scales")

    blocks = pd.DataFrame(tables["blocks_primary_secondary"])
    if not blocks.empty:
        primary = blocks.loc[blocks.kind.eq("primary") & blocks.phase.eq("final")]
        fig, axis = plt.subplots(figsize=(7.1, 3.8), layout="constrained")
        for offset, days, color in zip((-.2, 0, .2), (.5, 1, 2), ("#2a5983", "#1b827b", "#9d583e")):
            rows = primary.loc[primary.block_days.eq(days)].dropna(subset=["lo_95", "hi_95"])
            axis.hlines(rows.seed+offset, rows.lo_95, rows.hi_95, color=color, label=f"{days:g} days")
        estimate = primary.drop_duplicates("seed")
        axis.scatter(estimate.ap_delta, estimate.seed, color="#243b43", zorder=3)
        axis.axvline(0, color="#7b7f81", linewidth=.9)
        axis.set(xlabel="Test AP difference, temporal GNN minus tabular history", ylabel="Seed", yticks=sorted(primary.seed.unique()))
        axis.legend(fontsize=8)
        save(fig, out/"primary_intervals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-repeats", type=int, default=5000)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    records = [record for record in load_runs(args.runs) if record[2].get("study") == "temporal_message_passing"
               and "interrupted" not in record[0].relative_to(args.runs).parts]
    if not records:
        raise ValueError(f"No completed temporal runs in {args.runs}")
    rows = list(measurements(args.runs, records))
    write_csv(args.out/"metrics.csv", rows)
    frame = pd.DataFrame(rows)
    aggregate = summary(rows)
    aggregate.to_csv(args.out/"seed_summary.csv", index=False)
    test = aggregate.loc[aggregate.split.eq("test")]
    curve_models = set(FACTOR_NAMES) | set(frame.selection_graph.dropna()) | set(frame.selection_history.dropna())
    curve = test.loc[test.phase.isin(("curve", "final")) & test.model.isin(curve_models)]
    curve.to_csv(args.out/"label_curves.csv", index=False)
    test_seeds = frame.loc[frame.split.eq("test") & frame.phase.isin(("curve", "final")) & frame.model.isin(curve_models)]
    labels = test_seeds.groupby("budget").seed.agg(set).tolist()
    common = set.intersection(*labels) if labels else set()
    matched_curves = test_seeds.loc[test_seeds.seed.isin(common)].groupby(["model", "budget"])[AP].agg(["mean", "std", "size"])
    matched_curves = matched_curves.rename(columns={"mean": AP+"_mean", "std": AP+"_sd", "size": "n_seeds"}).reset_index()
    matched_curves.to_csv(args.out/"label_curves_common_seeds.csv", index=False)
    test.loc[test.phase.eq("walk")].to_csv(args.out/"walk_forward.csv", index=False)
    test.loc[test.phase.eq("external")].to_csv(args.out/"external_validation.csv", index=False)
    screening = aggregate.loc[aggregate.series.eq("screening") & aggregate.split.eq("val")].copy()
    if screening.empty:
        screening = aggregate.loc[aggregate.phase.eq("screening") & aggregate.split.eq("val")]
    tabular = screening.loc[screening.model.str.startswith(("catboost_", "lightgbm_", "mlp_"))]
    best_tabular = None if tabular.empty else tabular.sort_values(AP+"_mean", ascending=False).iloc[0].model
    screening.to_csv(args.out/"screening_validation.csv", index=False)
    screening.loc[screening.model.str.match(r"^(full$|decay_|window_|temporal_gate$)")].to_csv(
        args.out/"temporal_scales.csv", index=False)
    screening.loc[screening.model.isin(("full", "temporal_sum", "temporal_mean", "temporal_gate", "mlp_gate"))].to_csv(
        args.out/"relation_aggregation.csv", index=False)
    cost_columns = ["series", "phase", "dataset", "budget", "model", "split", "seed", "family", AP]
    cost_columns.extend(name for name in rows[0] if name.endswith(("_s", "_bytes", "_per_s")) or name in {
        "parameters", "trainable_parameters", "trees", "tree_leaves", "preprocessing_cache_hit"})
    frame[cost_columns].to_csv(args.out/"cost.csv", index=False)
    write_csv(args.out/"run_cost.csv", [
        {**run_fields(path, values, config),
         "elapsed_after_preprocessing_s": values["elapsed_s"],
         "preprocessing_s": sum(stage["preprocessing_s"] for stage in values["preprocessing"].values()),
         "graph_build_s": values["graph_build_s"],
         "extended_history_s": values["history_build_s"].get("extended"),
         "second_order_with_extended_history_s": values["history_build_s"].get("second_order"),
         "peak_rss_bytes": values["peak_process_rss_bytes"],
         "peak_gpu_bytes": values["peak_process_gpu_bytes"], "gpu": environment["gpu"]}
        for path, values, config, environment in records
    ])
    save_manifest(args.runs, records, args.out)
    with threadpool_limits(limits=2):
        tables = secondary_tables(records, args.bootstrap_repeats, best_tabular)
    for name, entries in tables.items():
        write_csv(args.out/f"{name}.csv", entries)
    plots(args.out, aggregate, tables, matched_curves)
    paper_table(aggregate, args.out/"paper_tables.tex")
    for name, source in (("selection.json", args.runs/"screening"/"selection.json"),
                         ("handbook_source.json", args.runs/"handbook_source.json")):
        if source.is_file():
            (args.out/name).write_bytes(source.read_bytes())


if __name__ == "__main__":
    main()
