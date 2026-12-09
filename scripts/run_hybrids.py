"""Run hybrid suites and lock finalists by validation average precision."""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "code")]

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fraudgnn.artifacts import PeakMemory, json_write
from fraudgnn.config import load_config, merge
from fraudgnn.data import FILES, prepare
from fraudgnn.hybrids import HybridStudy
from fraudgnn.synthetic import generate
from fraudgnn.training import _environment
from run import assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/experiments/hybrid_t4.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    base = merge(load_config(args.config), assignments(args.overrides))
    device = base["device"]
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Hybrid runner requires an available explicit device, got {device}")
    base["resolved_device"] = device
    torch.set_num_threads(base["threads"])
    torch.use_deterministic_algorithms(base["deterministic"], warn_only=True)
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    src = Path(base["data"]["path"])
    if base["data"]["name"] == "synthetic" and not any((src / f).exists() for f in FILES):
        generate(src)
    dataset, preprocessing = prepare(base)
    for seed in args.seeds or [base["seed"]]:
        cfg = merge(base, {"seed": seed})
        np.random.seed(seed)
        torch.manual_seed(seed)
        output = args.output/f"seed_{seed}"
        output.mkdir(parents=True, exist_ok=False)
        json_write(output/"config.json", cfg)
        json_write(output/"environment.json", _environment(device))
        start = time.perf_counter()
        memory = PeakMemory(gpu=device == "cuda")
        with memory, threadpool_limits(limits=cfg["threads"]):
            study = HybridStudy(dataset, cfg, output)
            print(f"Seed {seed}. Stage A={len(study.a_rows)}. Stage B={len(study.b_rows)}. Val={len(study.val)}", flush=True)
            metrics = study.run()
        json_write(output/"research_summary.json", {
            "seed": seed, "dataset": dataset.manifest["dataset"], "data_sha256": dataset.manifest["sha256"],
            "outer_splits": dataset.manifest["splits"], "first_stage_cut": study.cut,
            "first_stage_targets": len(study.a_rows), "second_stage_targets": len(study.b_rows),
            "graph_build_s": study.graph_s, "preprocessing": preprocessing,
            "peak_process_rss_bytes": memory.rss, "elapsed_s": time.perf_counter()-start, "models": metrics,
        })


if __name__ == "__main__":
    main()
