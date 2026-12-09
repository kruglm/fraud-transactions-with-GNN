"""Run one experiment, a group, or a YAML grid from the repository root."""
import argparse
import itertools
import json
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))

import yaml

from fraudgnn.artifacts import PeakMemory, json_write
from fraudgnn.config import load_config, merge, relations
from fraudgnn.data import FILES, prepare, validate_protocol
from fraudgnn.graph import TransactionGraph
from fraudgnn.synthetic import generate
from fraudgnn.training import run_one


def assignments(values):
    result = {}
    for entry in values:
        name, sep, value = entry.partition("=")
        if not sep or not all(name.split(".")):
            raise ValueError(f"Expected dotted.key=value: {entry}")
        override = yaml.safe_load(value)
        for key in reversed(name.split(".")):
            override = {key: override}
        result = merge(result, override)
    return result


def variants(args):
    if args.config:
        for path in args.config:
            yield load_config(path)
        return
    path = Path(args.plan)
    plan = load_config(path)
    base = load_config(path.parent / plan["base"])
    if "study" in plan:
        base["study"] = plan["study"]
    if "grid" in plan:
        keys = list(plan["grid"])
        for values in itertools.product(*(plan["grid"][key] for key in keys)):
            point = [f"{key}={json.dumps(value)}" for key, value in zip(keys, values)]
            yield merge(base, assignments(point))
    for variant in plan.get("runs", []):
        yield merge(base, variant)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, nargs="+")
    source.add_argument("--plan", type=Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    overrides = assignments(args.overrides)
    datasets, graphs = {}, {}
    failed = []
    for template in variants(args):
        template = merge(template, overrides)
        for seed in args.seeds or [template["seed"]]:
            config = merge(template, {"seed": seed})
            kind = config["model"]["name"]
            if kind == "gnn":
                model = config["model"]
                name = config.get("name", f"{model['mode']}_{model['operator']}")
            else:
                name = config.get("name", kind)
            config["name"] = name
            output = args.output or Path(config["output"])
            config["output"] = str(output)
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name)
            tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            directory = output / f"{tag}_{slug}_s{seed}"
            try:
                validate_protocol(config)
                raw = Path(config["data"]["path"])
                if config["data"]["name"] == "synthetic" and not any((raw / file).exists() for file in FILES):
                    generate(raw)
                rels = relations(config)
                data_key = json.dumps([config["data"], [(name, cols) for name, cols, _ in rels]], sort_keys=True)
                reused = data_key in datasets
                if not reused:
                    datasets.clear()
                    graphs.clear()
                    with PeakMemory() as data_memory:
                        dataset, timings = prepare(config)
                    datasets[data_key] = dataset, {**timings, "peak_preprocessing_rss_bytes": data_memory.rss}
                dataset, prep = datasets[data_key]
                prep = {**prep, "prepared_data_reused_in_process": reused}
                if reused:
                    prep["preprocessing_s"] = 0.0
                    prep["peak_preprocessing_rss_bytes"] = None
                graph, graph_time, graph_peak = None, 0.0, None
                graph_key = (data_key, tuple(rels))
                if kind in {"gnn", "history_boost"}:
                    if graph_key not in graphs:
                        tick = time.perf_counter()
                        with PeakMemory() as graph_memory:
                            graphs[graph_key] = TransactionGraph(dataset, config)
                        graph_peak = graph_memory.rss
                        graph_time = time.perf_counter() - tick
                    graph = graphs[graph_key]
                prep["graph_build_s"] = graph_time
                prep["peak_graph_rss_bytes"] = graph_peak
                print(f"{config['data']['name']} {config['protocol']} {name} seed={seed} → {directory}", flush=True)
                summary = run_one(config, dataset, graph, prep, directory)
                result = summary["splits"]["val"]["quality"]["average_precision"]
                print(f"  validation AP={result:.6f}" if result is not None else "  validation AP undefined", flush=True)
            except Exception:
                detail = traceback.format_exc()
                failed.append(name)
                directory.mkdir(exist_ok=True, parents=True)
                json_write(directory / "failure.json", {"traceback": detail, "config": config})
                print(detail, file=sys.stderr, flush=True)
    if failed:
        print(f"Failed runs: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
