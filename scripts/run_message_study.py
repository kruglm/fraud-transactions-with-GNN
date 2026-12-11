"""Run one stage of the temporal message-passing study."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "code")]

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fraudgnn.artifacts import PeakMemory, json_write, sample_manifest
from fraudgnn.config import load_config, merge
from fraudgnn.data import FILES
from fraudgnn.hybrids import HybridStudy, prepare_stages
from fraudgnn.message_study import assign_budget, extend_views, history_views, run_models
from fraudgnn.synthetic import generate
from fraudgnn.training import (_target_rows, checkpoint_validation_rows, run_environment, time_bounds,
                               validation_window_rows, write_run_metadata)
from run import assignments


def selection(config, summaries):
    models = config["experiment"]
    locked = {}
    for role, candidates in (("graph", models["graph_candidates"]), ("history", models["history_candidates"])):
        scores = {name: float(np.mean([run["models"][name]["val"]["quality"]["average_precision"] for run in summaries]))
                  for name in candidates}
        locked[role] = {"winner": max(scores, key=lambda k: (scores[k], k)), "validation_average_precision": scores}
    return locked


def resolve_names(config, phase, lock, requested):
    experiment = config["experiment"]
    names = requested or experiment[phase]
    if "@" in "".join(names) and not lock:
        raise ValueError(f"{phase} needs the locked validation selection from screening")
    if lock:
        graph, history = (lock[key]["winner"] for key in ("graph", "history"))
        spec = experiment["models"]
        spec["selected_temporal_hybrid"] = {"family": "hybrid", "model": spec[graph]["model"],
                                            "features": spec[history]["features"]}
        names = [name.replace("@graph", graph).replace("@history", history) for name in names]
    return list(dict.fromkeys(names))


def combination_novelty(dataset, graph):
    names = [name for name, _, _ in graph.relations]
    pair = ("CUSTOMER_ID", "TERMINAL_ID") if dataset.manifest["dataset"] == "handbook" else ("card1", "P_emaildomain")
    if not all(name in names for name in pair):
        return None, None
    columns = [names.index(name) for name in pair]
    keys = graph.nodes[:, columns]
    available = (keys >= 0).all(axis=1)
    _, inverse = np.unique(keys[available], axis=0, return_inverse=True)
    times = dataset.times[available]
    first = np.full(int(inverse.max())+1 if len(inverse) else 0, np.inf)
    np.minimum.at(first, inverse, times)
    novel = np.zeros(len(keys), dtype=bool)
    novel[available] = times == first[inverse]
    return novel, available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/message_passing/profile.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", required=True, choices=("pilot", "screening", "final", "curve", "walk", "external"))
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--budget", type=int)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()
    base = load_config(args.config)
    base = merge(base, base["experiment"].get("phase_overrides", {}).get(args.phase, {}))
    base = merge(base, assignments(args.overrides))
    lock = json.loads(args.lock.read_text()) if args.lock else None
    names = resolve_names(base, args.phase, lock, args.models)
    main_budget = base["experiment"]["main_budget"]
    budget = main_budget if args.budget is None else args.budget
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be distinct")
    base["study"] = base["experiment"].get("study_name", "temporal_message_passing")
    base["experiment"].update({"phase": args.phase, "budget": budget, "selected_models": names,
                               "selection_lock": lock})
    device = base["resolved_device"] = base["device"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(base["threads"])
    torch.use_deterministic_algorithms(base["deterministic"], warn_only=True)
    source = Path(base["data"]["path"])
    if base["data"]["name"] == "synthetic" and not all((source / name).exists() for name in FILES):
        generate(source)
    environment = run_environment(base, device)
    with PeakMemory() as prepare_peak:
        upstream, dataset, preprocessing = prepare_stages(base)
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    views = gate = pair_novel = pair_available = None
    for seed in args.seeds:
        cfg = merge(base, {"seed": seed})
        out = args.output/f"seed_{seed}"
        out.mkdir(exist_ok=False)
        write_run_metadata(out, cfg, environment)
        start = time.perf_counter()
        with PeakMemory(gpu=device == "cuda") as peak, threadpool_limits(limits=cfg["threads"]):
            study = HybridStudy(dataset, cfg, out, upstream)
            scoring_fraction = cfg["evaluation"].get("validation_score_fraction")
            if scoring_fraction is not None:
                study.val = validation_window_rows(dataset, upper=scoring_fraction,
                                                   limit=cfg["evaluation"].get("max_targets"))
                study.labels = dataset.labels[study.val]
            assign_budget(study, budget, main_budget, cfg["experiment"].get("previous_label_selector", False))
            cohorts = {"A": study.a_rows, "B": study.b_rows, "union": study.union_rows, "val": study.val}
            if "validation_stop_fraction" in cfg["evaluation"]:
                cohorts["checkpoint_val"] = checkpoint_validation_rows(dataset, cfg)
            for name, bounds in cfg["evaluation"].get("validation_windows", {}).items():
                cohorts[name] = validation_window_rows(dataset, *bounds)
            test = _target_rows(dataset, "test", cfg)
            if cfg["evaluation"]["test"]:
                cohorts["test"] = test
            metadata = sample_manifest(out, dataset, **cohorts)
            collect_slices = cfg["experiment"].get("collect_history_slices", True)
            if views is None:
                specs = [cfg["experiment"]["models"][name] for name in names]
                requested = {spec.get("features", "raw") for spec in specs}
                if any(spec.get("model", {}).get("temporal_gate") for spec in specs):
                    requested.add("gate")
                views, gate = history_views(dataset, study.graph, None if collect_slices else requested, collect_slices)
                if collect_slices:
                    pair_novel, pair_available = combination_novelty(dataset, study.graph)
                if "second_order" in requested:
                    extend_views(views, study.graph, gate, "second_order")
            if collect_slices:
                slices = {split: {"ids": dataset.ids[indices],
                                  "history": np.rint(np.expm1(gate[indices, :, 0])).astype(np.int32),
                                  "age_hours": np.where(gate[indices, :, -1] > 0, np.expm1(gate[indices, :, 1]), np.inf),
                                  "novel": gate[indices, :, 3].astype(bool),
                                  "available": gate[indices, :, 4] == 0}
                          for split, indices in cohorts.items() if split in {"val", "test"}}
                if pair_novel is not None:
                    for split, items in slices.items():
                        items["pair_novel"] = pair_novel[cohorts[split]]
                        items["pair_available"] = pair_available[cohorts[split]]
                np.savez_compressed(out/"history_slices.npz", **{f"{split}_{key}": values
                                    for split, items in slices.items() for key, values in items.items()})
            run_models(study, names, views, gate)
            if cfg["evaluation"]["test"]:
                cfg["evaluation"]["fixed_finalists"] = names
                study.finalize()
        summary = {
            "seed": seed, "dataset": dataset.manifest["dataset"], "data_sha256": dataset.manifest["sha256"],
            "outer_splits": dataset.manifest["splits"], "time_bounds": time_bounds(dataset),
            "first_stage_cut": study.cut, "first_stage_targets": len(study.a_rows), "second_stage_targets": len(study.b_rows),
            "cohorts": metadata, "stage_fit_end": {"A": upstream.manifest["fit_end"], "B": dataset.manifest["fit_end"]},
            "elapsed_s": time.perf_counter()-start, "peak_process_rss_bytes": max(prepare_peak.rss, peak.rss),
            "peak_process_gpu_bytes": peak.gpu, "graph_build_s": study.graph_s, "preprocessing": preprocessing,
            "history_build_s": {name: values[1] for name, values in views.items()},
            "relations": [name for name, _, _ in study.graph.relations],
            "models": study.results,
        }
        json_write(out/"research_summary.json", summary)
        summaries.append(summary)
        del study
    if args.phase == "screening" and not args.models:
        json_write(args.output/"selection.json", selection(base, summaries))


if __name__ == "__main__":
    main()
