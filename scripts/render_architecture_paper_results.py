"""Render the final architecture-search article section from verified IEEE-CIS aggregates."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/architecture_search"
SEEDS = (42, 43, 44, 45, 46)
SPLITS = ("val", "checkpoint_val", "val_holdout_early", "val_holdout_late", "test")
REPORT_SPLITS = SPLITS[2:]
TEST_STATUS = "exploratory_reused_ieee_cis"
AP = "average_precision"
COMPARISON = ("neighbor_only", "matched_root")
LABELS = {
    "neighbor_only": "Neighbor-only", "matched_root": "Matched Root-only",
    "matched_entity": "Matched Entity-only", "matched_full": "Matched Full GNN",
    "root_only": "Tuned Root-only", "entity_only": "Tuned Entity-only",
    "full_gnn": "Tuned Full GNN", "best_classical": "Relational GraphConv",
    "legacy_temporal": "Legacy TemporalRelationNet", "best_mlp": "MLP",
    "parameter_matched_root": "Size-matched Root-only", "lgb_history": "LightGBM + history",
    "catboost": "CatBoost",
}
WINDOW_LABELS = {
    "val_holdout_early": "Holdout 1", "val_holdout_late": "Holdout 2", "test": "Test",
}
SUBGROUP_LABELS = {
    ("degree", "None"): "No matching history",
    ("degree", "Low"): "Low historical degree",
    ("degree", "Medium"): "Medium historical degree",
    ("degree", "High"): "High historical degree",
    ("degree_under_fanout", "Low"): "Low degree under fanout cap",
    ("degree_under_fanout", "Medium"): "Medium degree under fanout cap",
    ("degree_under_fanout", "High"): "High degree under fanout cap",
    ("recency", "Within 1 hour"): "Nearest event within 1 hour",
    ("recency", "1–24 hours"): "Nearest event 1--24 hours ago",
    ("recency", "1–7 days"): "Nearest event 1--7 days ago",
    ("recency", "Older than 7 days"): "Nearest event over 7 days ago",
    ("pair", "Previously observed pair"): "Previously observed pair",
    ("pair", "New pair with familiar values"): "New pair of known values",
    ("pair", "New pair with a new value"): "New pair with an unseen value",
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def real(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Expected a finite measured value, got {value!r}")
    return result


def validate_final(source):
    status = load_json(source / "status.json")
    if (status["final_seeds"] != list(SEEDS) or status["configured_seeds"].get("C") != list(SEEDS)
            or status["completed_runs"].get("C") != len(SEEDS) or status.get("test_status") != TEST_STATUS):
        raise ValueError("the final section requires five verified IEEE-CIS C runs, with seeds 42–46")
    if status["bootstrap_repeats"] < 1:
        raise ValueError("the final section requires a paired block bootstrap report")
    lock_file = source / "architecture_lock.json"
    lock_hash = hashlib.sha256(lock_file.read_bytes()).hexdigest()
    if status["registries_sha256"].get(lock_file.name) != lock_hash:
        raise ValueError("the finalist lock differs from the verified report")
    lock = load_json(lock_file)
    models = lock["finalists"].keys()
    if set(LABELS) - {"parameter_matched_root"} - models or models - LABELS.keys():
        raise ValueError("the locked list differs from the article's comparison set")
    records = [row for row in load_json(source / "manifest.json") if row["stage"] == "C"]
    manifests = {row["seed"]: row for row in records}
    if len(records) != len(SEEDS) or set(manifests) != set(SEEDS):
        raise ValueError("the manifest must contain exactly one complete C run for each required seed")

    reference = manifests[SEEDS[0]]
    for seed, row in manifests.items():
        if (row["dataset"] != "ieee-cis" or row["budget"] != 65_536 or "T4" not in (row["gpu"] or "")
                or row["environment"]["dirty"] or row["data_sha256"] != reference["data_sha256"]
                or row["cohorts"] != reference["cohorts"]):
            raise ValueError(f"C/seed_{seed} must use a clean T4 run and the common IEEE-CIS data, budget and cohorts")

    values = {}
    for row in load_csv(source / "finalists.csv"):
        model, seed, split = key = (row["model"], int(row["seed"]), row["split"])
        if key in values or model not in models or seed not in manifests or split not in SPLITS:
            raise ValueError(f"duplicate or unexpected finalist row {key}")
        run = manifests[seed]
        cohort = run["cohorts"][split]
        if (row["stage"] != "C" or row["run"] != run["run"] or row["code_sha256"] != run["code_sha256"]
                or row["cohort_sha256"] != cohort["sha256_ordered_ids_int64_le"]
                or row["training_cohort_sha256"] != run["cohorts"]["union"]["sha256_ordered_ids_int64_le"]
                or int(row["targets"]) != cohort["n_unique"] or int(row["positive"]) != cohort["n_positive"]
                or int(row["training_labels"]) != run["budget"] or split == "test" and row["test_status"] != TEST_STATUS):
            raise ValueError(f"cohort or provenance mismatch for {key}")
        values[key] = row
    expected = set(product(models, SEEDS, SPLITS))
    if values.keys() != expected:
        raise ValueError(f"missing C evaluations: {sorted(expected - values.keys())}")
    for model in models:
        hashes = {values[model, seed, split]["configuration_sha256"] for seed, split in product(SEEDS, SPLITS)}
        if len(hashes) != 1 or "" in hashes:
            raise ValueError(f"effective options changed between runs for {model}")
    return values, reference["cohorts"], manifests, lock["finalists"]


def verified_pairs(source, values):
    model, control = COMPARISON
    paired = {}
    for row in load_csv(source / "paired_differences.csv"):
        if (row["model"], row["reference"]) != COMPARISON or row["split"] not in REPORT_SPLITS:
            continue
        seed, split = key = (int(row["seed"]), row["split"])
        if key in paired or seed not in SEEDS or row["stage"] != "C" or row["comparison"] != "primary":
            raise ValueError(f"unexpected primary paired difference {key}")
        model_ap, control_ap = [real(values[name, seed, split][AP]) for name in COMPARISON]
        delta = real(row["ap_delta"])
        compare = ((model_ap, real(row["model_ap"])), (control_ap, real(row["reference_ap"])), (model_ap - control_ap, delta))
        if not all(math.isclose(expected, actual, abs_tol=1e-12, rel_tol=0) for expected, actual in compare):
            raise ValueError(f"the primary paired scores disagree with the finalists for {key}")
        paired[key] = delta
    intervals = {}
    for row in load_csv(source / "block_intervals.csv"):
        if ((row["model"], row["reference"]) != COMPARISON or row["split"] not in REPORT_SPLITS
                or real(row["block_days"]) != 1):
            continue
        key = (int(row["seed"]), row["split"])
        if (key in intervals or key not in paired or row["stage"] != "C" or row["kind"] != "primary"
                or int(row["blocks"]) < 2 or int(row["replicates"]) < 1
                or not math.isclose(real(row["ap_delta"]), paired[key], abs_tol=1e-12, rel_tol=0)):
            raise ValueError(f"invalid one-day primary interval for {key}")
        bounds = tuple(real(row[field]) for field in ("lo_95", "hi_95"))
        if bounds[0] > bounds[1]:
            raise ValueError(f"reversed primary interval for {key}")
        intervals[key] = bounds
    expected = set(product(SEEDS, REPORT_SPLITS))
    if paired.keys() != expected or intervals.keys() != expected:
        raise ValueError("every reporting window needs one-day primary intervals and paired differences for all five seeds")
    return paired, intervals


def decimal(value, digits=4):
    rounded = round(value, digits) or 0
    return f"{rounded:.{digits}f}"


def count(value):
    return f"{round(value):,}".replace(",", r"\,")


def has_final_seeds(source):
    status = load_json(source / "status.json")
    return status["final_seeds"] == list(SEEDS) and status["bootstrap_repeats"] > 0


def with_sd(samples, digits=4):
    return rf"\({decimal(statistics.mean(samples), digits)}\pm{decimal(statistics.stdev(samples), digits)}\)"


def tex_text(text):
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(char, char) for char in text)


def table(columns, headings, rows, caption, label):
    result = [r"\begin{table}[htbp]", r"\centering", r"\small",
              rf"\caption{{{caption}}}", rf"\label{{{label}}}",
              rf"\begin{{tabular}}{{{columns}}}", r"\toprule", " & ".join(headings) + r" \\", r"\midrule"]
    result.extend(" & ".join(row) + r" \\" for row in rows)
    result.extend((r"\bottomrule", r"\end{tabular}", r"\end{table}"))
    return "\n".join(result)


def summaries(values, metric, split, model):
    return [real(values[model, seed, split][metric]) for seed in SEEDS]


def ap_table(values):
    rows = []
    for model, label in LABELS.items():
        if (model, SEEDS[0], "test") in values:
            rows.append((label, *(with_sd(summaries(values, AP, split, model)) for split in REPORT_SPLITS)))
    return table("lrrr", ("Model", "Holdout 1", "Holdout 2", "Exploratory test"), rows,
                 "Mean AP and sample standard deviation over five seeds. "
                 "All models use the same labels and ordered transactions within each window.",
                 "tab:arch-final-ap")


def effect_table(paired, intervals):
    rows = []
    for seed in SEEDS:
        cells = []
        for split in REPORT_SPLITS:
            low, high = intervals[seed, split]
            cells.append(rf"\({decimal(paired[seed, split])}\;[{decimal(low)};\,{decimal(high)}]\)")
        rows.append((str(seed), *cells))
    return table("rrrr", ("Seed", "Holdout 1", "Holdout 2", "Exploratory test"), rows,
                 "Paired AP difference, Neighbor-only minus matched Root-only. "
                 "Brackets give 95\\% intervals from a paired one-day block bootstrap.",
                 "tab:arch-final-pairs")


def effect_text(values, paired, intervals):
    passages = []
    for split in REPORT_SPLITS:
        differences = [paired[seed, split] for seed in SEEDS]
        positive = sum(diff > 0 for diff in differences)
        negative = sum(diff < 0 for diff in differences)
        positive_ci = sum(intervals[seed, split][0] > 0 for seed in SEEDS)
        negative_ci = sum(intervals[seed, split][1] < 0 for seed in SEEDS)
        passages.append(
            rf"{WINDOW_LABELS[split]} produced a mean \(\Delta \mathrm{{AP}}={decimal(statistics.mean(differences))}\). "
            rf"Paired differences were positive in {positive} seeds and negative in {negative}. "
            rf"The one-day interval was entirely above zero in {positive_ci} seeds and entirely below zero in {negative_ci}."
        )
    other, entity = ("matched_full", "matched_entity")
    changes = []
    for split in REPORT_SPLITS:
        full = summaries(values, AP, split, other)
        base = summaries(values, AP, split, entity)
        changes.append(decimal(statistics.mean(a - b for a, b in zip(full, base))))
    passages.append(r"In the matched pair with embeddings and historical counts, adding messages changed AP by "
                    rf"\({changes[0]}\), \({changes[1]}\) and \({changes[2]}\) "
                    r"in the first holdout, second holdout and exploratory test, respectively.")
    return " ".join(passages)


def baseline_text(values):
    models = ("best_mlp", "lgb_history", "catboost")
    ap = summaries(values, AP, "test", COMPARISON[0])
    deltas_by_control = []
    for name in models:
        deltas = [graph - baseline for graph, baseline in zip(ap, summaries(values, AP, "test", name))]
        deltas_by_control.append((decimal(statistics.mean(deltas)), sum(delta > 0 for delta in deltas)))
    ((mlp, n_mlp), (lgb, n_lgb), (cat, n_cat)) = deltas_by_control
    return (
        rf"On the exploratory test, the mean AP difference of Neighbor-only was \({mlp}\) against MLP, "
        rf"\({lgb}\) against LightGBM with history and \({cat}\) against CatBoost. "
        rf"Positive differences occurred for {n_mlp}, {n_lgb} and {n_cat} of the five seeds, respectively."
    )


def costs_table(values):
    rows = []
    for name in ("neighbor_only", "matched_root", "parameter_matched_root", "full_gnn", "legacy_temporal",
                 "best_classical", "best_mlp", "lgb_history", "catboost"):
        if (name, SEEDS[0], "test") not in values:
            continue
        coefficients = []
        for metric in ("parameters", "trainable_parameters", "active_parameters"):
            cells = [values[name, seed, "test"].get(metric) for seed in SEEDS]
            coefficients.append(count(statistics.mean(map(real, cells))) if all(cells) else "---")
        costs = [with_sd(summaries(values, metric, "test", name), 2) for metric in ("train_s", "inference_s")]
        rows.append((LABELS[name], *coefficients, *costs))
    return table("lrrrrr", ("Model", "Total", "Trainable", "Active", "Fit (s)", "Score (s)"), rows,
                 "Mean sizes and mean times with sample standard deviations over five seeds in the Colab T4 environment. "
                 "Trees run on CPU. "
                 "Trainable counts exclude padding. Active coordinates received a nonzero gradient during the first epoch. "
                 "Scoring covers the complete test window.", "tab:arch-final-costs")


def detailed_tables(values):
    models = ("neighbor_only", "matched_root", "matched_full", "best_mlp", "lgb_history", "catboost")
    metrics = ("pr_auc_trapezoid", "roc_auc", "precision@100", "recall@100", "brier", "ece")
    timings = ("graph_build_s", "history_feature_s", "sampling_s", "forward_s", "throughput_per_s")

    def average(name, column, digits=2):
        readings = [values[name, seed, "test"].get(column) for seed in SEEDS]
        return decimal(statistics.mean(map(real, readings)), digits) if all(readings) else "---"

    def memory(name, column):
        readings = [values[name, seed, "test"].get(column) for seed in SEEDS]
        return decimal(max(map(real, readings)) / 1024**3, 2) if all(readings) else "---"

    yield table("@{}lrrrrrr@{}", ("Model", "PR-AUC", "ROC-AUC", "P@100", "R@100", "Brier", "ECE"),
                [(LABELS[name], *(average(name, m, 3) for m in metrics)) for name in models],
                "Secondary exploratory test metrics, averaged over five seeds. AP and its variation are in "
                r"Table~\ref{tab:arch-final-ap}. Probabilities for Brier and ECE use the early calibration window.",
                "tab:arch-final-metrics")
    yield table("@{}lrrrrrrr@{}",
                ("Model", "Graph", "Hist.", "Sample", "Fwd.", "tx/s", "RAM", "GPU"),
                [(LABELS[name], *(average(name, m, 0 if m == "throughput_per_s" else 2) for m in timings),
                  memory(name, "model_peak_rss_bytes"), memory(name, "model_peak_gpu_bytes")) for name in models],
                "Seconds for graph indexing, historical features, test sampling and forward scoring, "
                "with mean test throughput in transactions per second. Memory is the maximum of recorded "
                "model peaks over five seeds, in GiB. Graph indexing is shared and may remain in memory "
                "for models that use no messages. A dash indicates a missing measurement.",
                "tab:arch-final-timing")


def subgroups(source):
    groups = {}
    for row in load_csv(source / "subgroups.csv"):
        key = (row["factor"], row["level"])
        if ((row["model"], row["reference"]) != COMPARISON or row["split"] != "test" or key not in SUBGROUP_LABELS
                or int(row["positive"]) < 30):
            continue
        seed = int(row["seed"])
        group = groups.setdefault(key, {})
        if seed in group:
            raise ValueError(f"duplicate subgroup {key} for seed {seed}")
        group[seed] = (int(row["targets"]), int(row["positive"]), real(row["ap_delta"]))
    rows = []
    for key, label in SUBGROUP_LABELS.items():
        if key not in groups:
            continue
        group = groups[key]
        populations = {values[:2] for values in group.values()}
        if len(populations) != 1 or set(group) != set(SEEDS):
            raise ValueError(f"subgroup {key} is inconsistent across the five seeds")
        targets, positive = populations.pop()
        rows.append((label, count(targets), count(positive), with_sd([values[2] for values in group.values()])))
    return table("lrrr", ("Test subgroup", "Transactions", "Fraud", r"\(\Delta \mathrm{AP}\)"), rows,
                 "Neighbor-only minus matched Root-only, mean and sample standard deviation. "
                 "Groups have at least 30 positive examples. Historical degree sums matches "
                 "over relations. The capped degree is an upper bound on the number of messages under the selected fanout.",
                 "tab:arch-final-slices") if rows else ""


def relation_text(source, path, manifests):
    if path is None:
        path = next((source / name for name in ("relation_sensitivity.json", "relation_audit.json", "relation_ablation.json")
                     if (source / name).is_file()), None)
    if path is None:
        return ""
    data = load_json(path)
    run = manifests.get(data["seed"])
    if (data["model"] != COMPARISON[0] or run is None or data["data_sha256"] != run["data_sha256"]
            or data["cohorts"] != {split: run["cohorts"][split] for split in REPORT_SPLITS[:2]}):
        raise ValueError("relation audit must use the final Neighbor-only checkpoint and both verified holdouts")
    ranking = [row for row in data["results"] if row["window"] == "both_holdouts" and len(row["removed"]) == 1
               and row["ap_drop"] is not None]
    if not ranking:
        return ""
    ranked = sorted(ranking, key=lambda row: real(row["ap_drop"]), reverse=True)[:3]
    findings = ", ".join(rf"\texttt{{{tex_text(row['probe'])}}} \( {decimal(real(row['ap_drop']))} \)" for row in ranked)
    return (rf"For seed {data['seed']}, we masked messages from one relation at a time on the two holdouts. "
            rf"The largest differences between original and masked AP were {findings}. "
            r"The fixed model makes this a sensitivity check of one checkpoint.")


def figures(source):
    pareto = source / "pareto.csv"
    curves = source / "learning_curves.csv"
    pareto_rows = load_csv(pareto) if pareto.is_file() else []
    final_pareto = pareto_rows and all(row["stage"] == "C" and row["split"] == "test" and int(row["seeds"]) == len(SEEDS)
                                      for row in pareto_rows)
    learning_seeds = {int(row["seed"]) for row in load_csv(curves)
                      if row["stage"] == "C" and row["model"] == COMPARISON[0]} if curves.is_file() else set()
    candidates = (
        (final_pareto, "pareto.pdf", "Mean test AP and total scoring time over five seeds on the exploratory window. The nondominated points trade quality for latency", "fig:arch-final-pareto"),
        (learning_seeds == set(SEEDS), "learning_curves.pdf",
         "Epoch traces for the finalists. Training loss is specific to the objective. Checkpoint AP uses the common early window", "fig:arch-final-training"),
    )
    for verified, name, caption, label in candidates:
        if verified and (source / name).is_file():
            path = f"../results/architecture_search/{name}"
            yield "\n".join((r"\begin{figure}[htbp]", r"\centering",
                             rf"\includegraphics[width=0.93\linewidth]{{{path}}}",
                             rf"\caption{{{caption}.}}", rf"\label{{{label}}}", r"\end{figure}"))


def neighbor_description(spec):
    model, training = spec["model"], spec.get("train", {})
    aggregator = {"mean": "mean", "sum": "sum", "attention": "attention", "gru": "GRU",
                  "transformer": "Transformer"}[model["neighbor_aggregation"]]
    if model["decay"] != "uniform":
        aggregator += " with time decay"
    loss = {"bce": "BCE", "focal": "Focal Loss", "pairwise": "a pairwise objective"}[training.get("loss", "bce")]
    weight = training.get("positive_weight_power", 1)
    if loss == "BCE" and weight == 0:
        loss = "unweighted BCE"
    return (rf"The tuned Neighbor-only uses hidden width {model['hidden']} and {model['temporal_depth']} hop. "
            rf"Aggregation uses {aggregator}. The objective is {loss}.")


def render(source, values, cohorts, manifests, specs, paired, intervals, relation):
    targets = ", ".join(rf"\({count(cohorts[split]['n_unique'])}\) (\({count(cohorts[split]['n_positive'])}\) fraud)"
                        for split in REPORT_SPLITS)
    alert_rows = ["neighbor_only", "matched_root", "lgb_history", "catboost"]
    first_budget = ", ".join(
        rf"{LABELS[name]} \( {decimal(statistics.mean(summaries(values, 'precision@100', 'test', name)), 3)} \)"
        for name in alert_rows
    )
    paragraph = (
        r"All finalists use the same 65\,536 training labels in each of the five repeats. "
        r"The holdouts follow the epoch-selection and calibration window. "
        rf"The two holdouts and the exploratory test have {targets} transactions, respectively. "
        r"Table~\ref{tab:arch-final-ap} reports mean AP and variation across seeds. "
        + neighbor_description(specs["neighbor_only"]) + " "
        r"The primary contrast compares this model against matched Root-only "
        r"under the same root inputs and training settings."
    )
    sections = [
        "% Generated from verified architecture-search aggregates. Do not edit by hand.",
        r"\subsection{Evaluation on Held-Out Time Windows}\label{sec:holdouts}",
        paragraph, ap_table(values), effect_text(values, paired, intervals), effect_table(paired, intervals),
        baseline_text(values),
        rf"At an exploratory test budget of 100 alerts, mean precision was "
        rf"{first_budget}. Subgroups are matched by transaction ID "
        r"and defined by history density, recency and pair novelty.",
        subgroups(source), costs_table(values), *detailed_tables(values),
        relation_text(source, relation, manifests), *figures(source),
    ]
    return "\n\n".join(filter(None, sections)) + "\n"


def screening_table(source):
    grouped = {}
    for row in load_csv(source / "trials.csv"):
        if row["stage"] == "B" and row["split"] == "val":
            grouped.setdefault(row["model"], []).append(row)
    if len(grouped) != 34 or any(sorted(int(row["seed"]) for row in rows) != [42, 43, 44]
                                 for rows in grouped.values()):
        raise ValueError("the refinement table requires all 34 configurations on the three fixed B seeds")
    variants = (
        ("Neighbor-only, decay", "neighbor_weighted_mean"),
        ("Neighbor-only, width 256", "neighbor_width_256"),
        ("Neighbor-only, attention", "neighbor_attention"),
        ("Neighbor-only, Transformer", "neighbor_transformer"),
        ("Neighbor-only, unweighted BCE", "opt_weight_0"),
        ("Neighbor-only, 1 hop, paired setting", "neighbor_depth_1_shared"),
        ("Neighbor-only, 2 hops, shared", "neighbor_depth_2_shared"),
        ("Neighbor-only, 2 hops, partial", "neighbor_depth_2_partial"),
        ("Neighbor-only, 2 hops, independent", "neighbor_depth_2_independent"),
        ("Neighbor-only, 2 hops, width 128", "neighbor_wider_deep"),
        ("Full GNN, width 96", "hybrid_width_96"),
        ("Full GNN, width 256", "hybrid_width_256"),
        ("MLP, selected", "mlp_optimized"),
    )
    rows = []
    for label, name in variants:
        runs = grouped[name]
        scores = [real(row[AP]) for row in runs]
        fit = [real(row["train_s"]) for row in runs]
        rows.append((label, with_sd(scores), count(int(runs[0]["trainable_parameters"])),
                     rf"\({decimal(statistics.mean(fit), 2)}\pm{decimal(statistics.stdev(fit), 2)}\)"))
    return table("@{}lrrr@{}", ("Refinement candidate", "Early AP", "Trainable", "Fit (s)"), rows,
                 "Selected Stage B architecture and optimization comparisons on the early window. "
                 "AP and fit time are means and sample standard deviations across seeds 42--44. "
                 "Width, aggregation and loss rows use the shared single-hop anchor where applicable. "
                 "The four depth rows at width 64 share batch size 128.",
                 "tab:arch-stage-b") + "\n"


def rendering_summary(values, paired):
    models = {model for model, _, _ in values}
    test_means = {model: statistics.mean(summaries(values, AP, "test", model)) for model in models}
    deltas = {split: statistics.mean(paired[seed, split] for seed in SEEDS) for split in REPORT_SPLITS}
    winner = max(sorted(models), key=test_means.get)
    holdout_means = " and ".join(decimal(deltas[split], 3) for split in REPORT_SPLITS[:2])
    test_difference = decimal(deltas["test"], 3)
    graph_wins = sum(deltas[split] > 0 for split in REPORT_SPLITS[:2])
    if graph_wins == 0:
        holdout_claim = "The compact message model finished behind its matched root on both holdouts."
        conclusion = "Selecting a compact temporal encoder on early validation did not lead to an average AP gain over its matched root on the two later windows."
    elif graph_wins == 1:
        holdout_claim = "The sign of the message contribution changed across the two holdouts."
        conclusion = "The mean AP contribution of the compact temporal encoder was positive on one holdout and unstable across windows."
    else:
        holdout_claim = "The compact message model finished ahead of its matched root on both holdouts."
        conclusion = "The compact temporal encoder improved mean AP over its matched root on both holdouts under this protocol."
    return {
        "FinalAbstract": (
            f"Relative to the matched root model, the tuned neighbor model changed mean average precision by "
            f"{holdout_means} on the holdouts. "
            f"{LABELS[winner]} led the exploratory test with mean average precision {decimal(test_means[winner], 3)}. "
            "The controlled comparison separates the message contribution from architecture selection."
        ),
        "FinalDiscussion": (
            f"{holdout_claim} The corresponding exploratory-test change was {test_difference} AP. "
            "Looking jointly at the paired intervals and subgroup distributions shows how changes in the event mix "
            "can alter the value of the message channel. The reported intervals quantify temporal sampling "
            "variation for individual model pairs on a fixed split."
        ),
        "FinalConclusion": (
            f"{conclusion} Choosing a larger encoder requires a separately measured accuracy gain, "
            "given the observed training and scoring costs. Future work can test whether stronger event "
            "features or explicit adaptation to drift improve the matched contrast on independent data."
        ),
    }


def report_markdown(values, cohorts, paired, intervals):
    lines = [
        "# Locked architecture evaluation",
        "",
        "Generated from the validated Stage C score, provenance, cohort and one-day bootstrap tables.",
        "AP is the mean and sample standard deviation over seeds 42–46. The reused test is exploratory.",
        "",
        "| Window | Rows | Fraud labels | Mean paired AP change | Positive seeds | Intervals below zero |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in REPORT_SPLITS:
        deltas = [paired[seed, split] for seed in SEEDS]
        negative_intervals = sum(intervals[seed, split][1] < 0 for seed in SEEDS)
        lines.append(f"| {WINDOW_LABELS[split]} | {cohorts[split]['n_unique']:,} | "
                     f"{cohorts[split]['n_positive']:,} | {decimal(statistics.mean(deltas))} | "
                     f"{sum(x > 0 for x in deltas)}/5 | {negative_intervals}/5 |")
    lines.extend(["", "The primary pair is Neighbor-only minus matched Root-only, using common transaction IDs.",
                  "", "| Model | Holdout 1 AP | Holdout 2 AP | Exploratory test AP | Fit (s) | Score (s) |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for model, label in LABELS.items():
        if (model, SEEDS[0], "test") not in values:
            continue
        columns = []
        for split in REPORT_SPLITS:
            scores = summaries(values, AP, split, model)
            columns.append(f"{decimal(statistics.mean(scores))} ± {decimal(statistics.stdev(scores))}")
        columns.extend(decimal(statistics.mean(summaries(values, name, "test", model)), 2)
                       for name in ("train_s", "inference_s"))
        lines.append(f"| {label} | {' | '.join(columns)} |")
    lines.extend(["", "Time columns are means over the five seeds. The test-scoring time covers the full window.",
                  "", "[Finalist metrics](finalists.csv) · [Paired changes](paired_differences.csv) · "
                  "[Block intervals](block_intervals.csv) · [Error subgroups](subgroups.csv) · [Cohort provenance](manifest.json)"])
    return "\n".join(lines) + "\n"


def write_atomic(output, contents):
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(contents, encoding="utf-8")
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--relation-audit", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--screening", action="store_true", help="render the verified Stage B comparison")
    mode.add_argument("--if-complete", action="store_true", help="skip final rendering before Stage C is complete")
    mode.add_argument("--figure-mode", action="store_true", help="print the verified-stage option for the figure CLI")
    args = parser.parse_args()
    try:
        if args.figure_mode:
            if has_final_seeds(args.results):
                print("--final")
            return
        if args.if_complete and not has_final_seeds(args.results):
            return
        if args.screening:
            output = args.out or args.results / "paper_screening.tex"
            write_atomic(output, screening_table(args.results))
            print(f"Wrote {output} from the complete refinement comparison")
            return
        values, cohorts, manifests, specs = validate_final(args.results)
        pairs, intervals = verified_pairs(args.results, values)
        contents = render(args.results, values, cohorts, manifests, specs, pairs, intervals, args.relation_audit)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"Final article section unavailable: {error}\n")
    output = args.out or args.results / "paper_final_results.tex"
    write_atomic(output, contents)
    macros = rendering_summary(values, pairs)
    write_atomic(output.with_name("paper_summary.tex"),
                 "% Generated from verified Stage C aggregates.\n"
                 + "".join(rf"\newcommand{{\{name}}}{{{value}}}" + "\n" for name, value in macros.items()))
    write_atomic(output.with_name("report.md"), report_markdown(values, cohorts, pairs, intervals))
    print(f"Wrote {output} from {len(values)} verified C model/seed/split rows")


if __name__ == "__main__":
    main()
