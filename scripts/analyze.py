"""Create shareable data and graph reports without training a model."""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fraudgnn.analysis import data_statistics, graph_statistics
from fraudgnn.config import load_config, merge
from fraudgnn.data import FILES, prepare
from fraudgnn.graph import TransactionGraph
from fraudgnn.synthetic import generate
from fraudgnn.artifacts import json_write


def plot_data(report, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    bins = [row for row in report["time_bins"] if row["n"]]
    days = [(row["start"]+row["end"])/172800 for row in bins]
    axes[0, 0].plot(days, [row["fraud_rate"]*100 for row in bins], marker="o", markersize=3)
    axes[0, 0].set(xlabel="TransactionDT (days)", ylabel="Fraud (%)", title="Fraud prevalence over time")
    splits = report["splits"]
    axes[0, 1].bar(list(splits), [row["fraud_rate"]*100 for row in splits.values()])
    axes[0, 1].set(ylabel="Fraud (%)", title="Fraud prevalence by split")
    statistics = {**report["numeric"], **report["categorical"]}
    names = sorted(statistics, key=lambda x: statistics[x]["missing_fraction"])[-14:]
    axes[1, 0].barh(names, [statistics[x]["missing_fraction"]*100 for x in names])
    axes[1, 0].set(xlabel="Missing (%)", title="Features with most missing values")
    categories = report["categorical"]
    fields = sorted(categories, key=lambda x: categories[x]["novel"]["test"]["fraction_among_observed"] or 0)[-12:]
    positions = range(len(fields))
    for split, offset in (("val", -0.18), ("test", 0.18)):
        axes[1, 1].barh(
            [x+offset for x in positions],
            [(categories[name]["novel"][split]["fraction_among_observed"] or 0)*100 for name in fields],
            height=.32, label=split,
        )
    axes[1, 1].set_yticks(positions, fields)
    axes[1, 1].set(xlabel="Unseen among observed values (%)", title="New categories relative to training")
    axes[1, 1].legend()
    fig.savefig(output, dpi=145)
    plt.close(fig)


def plot_graph(variants, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for policy, report in variants.items():
        train = report["train"]
        histogram = train["transaction_degree_one_direction"]
        axes[0].plot([int(k) for k in histogram], list(histogram.values()), marker=".", label=policy)
        projection = train["projected_union_neighbors"]
        histogram = projection["histogram"]
        counts = sorted(map(int, histogram))
        share = [100 * value / max(1, train["transactions"]-1) for value in counts]
        cumulative = np.cumsum([histogram[str(value)] for value in counts]) / projection["anchors"]
        axes[1].step(share, cumulative, where="post", label=policy)
        relations = train["relations"]
        labels = [r for r in relations if relations[r]["label_agreement"]["p_neighbor_fraud_given_fraud"] is not None]
        axes[2].plot(
            [relations[r]["label_agreement"]["p_neighbor_fraud_given_fraud"]*100 for r in labels],
            labels, "o", label=policy,
        )
    axes[0].set(xlabel="Incident relations", ylabel="Transactions", title="Training degree")
    axes[0].set_yscale("log")
    axes[1].set(xlabel="Linked training transactions (%)", ylabel="Cumulative fraction of roots",
                title="Distinct neighbors via shared values", ylim=(0, 1.03))
    axes[2].set(xlabel="Fraud among neighbors of fraud (%)", title="Training label agreement")
    for ax in axes:
        ax.legend()
    fig.savefig(output, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/analysis")
    parser.add_argument("--anchors", type=int, default=256)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    raw = Path(config["data"]["path"])
    if config["data"]["name"] == "synthetic" and not any((raw / file).exists() for file in FILES):
        generate(raw)
    dataset, timings = prepare(config)
    data = data_statistics(dataset)
    variants = {}
    for missing in ("drop", "node"):
        graph_config = merge(config, {"graph": {"missing": missing}})
        start = time.perf_counter()
        graph = TransactionGraph(dataset, graph_config)
        build = time.perf_counter() - start
        variants[missing] = {
            "graph_build_s": build, **{
                scope: graph_statistics(dataset, graph, scope, args.anchors, config["seed"])
                for scope in ("train", "all")
            },
        }
        del graph
    json_write(args.out / "data_statistics.json", {**data, **timings})
    json_write(args.out / "graph_statistics.json", variants)
    plot_data(data, args.out / "data_statistics.png")
    plot_graph(variants, args.out / "graph_statistics.png")
    print(args.out)


if __name__ == "__main__":
    main()
