import csv
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from .artifacts import PeakMemory, json_write, sample_manifest
from .boosting import BOOSTERS, boost_input, booster_scores, fit_booster
from .graph import history_features
from .metrics import calibrated_probabilities, evaluate, evaluate_operating_points, fit_calibration, precision_operating_points, ranking, validation_threshold
from .models import SamplingStats, build_neural, tensor_batch

NEURAL = {"gnn", "logistic", "mlp", "mlp_embeddings"}
ROOT = Path(__file__).resolve().parents[2]


def _source_hash():
    digest = hashlib.sha256()
    sources = [ROOT / "run.py", ROOT / "pyproject.toml"]
    for folder, pattern in (("code", "*"), ("scripts", "*"), ("configs", "*"), (".github/workflows", "*.yml")):
        sources.extend(path for path in (ROOT / folder).rglob(pattern)
                       if path.suffix in {".py", ".sh", ".yaml", ".yml", ".lock", ".txt"})
    for path in sorted(sources):
        if path.is_file():
            digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


SOURCE_HASH = _source_hash()


def _environment(device):
    versions = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "torch-geometric",
                    "lightgbm", "catboost", "xgboost-cpu", "xgboost", "matplotlib", "psutil",
                    "filelock", "joblib", "PyYAML", "threadpoolctl", "numba"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    state = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    return {
        "commit": commit.stdout.strip() or None, "dirty": bool(state.stdout.strip()), "code_sha256": SOURCE_HASH,
        "python": platform.python_version(), "platform": platform.platform(), "libraries": versions,
        "cpu": cpu, "cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "ram_bytes": psutil.virtual_memory().total, "torch_threads": torch.get_num_threads(),
        "cuda_version": torch.version.cuda, "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory if device == "cuda" else None,
    }


def run_environment(config, device):
    environment = _environment(device)
    if config["data"]["name"] != "synthetic" and (not environment["commit"] or environment["dirty"]):
        raise ValueError("IEEE-CIS runs require a clean Git checkout. Commit experiment changes before running.")
    return environment


def write_run_metadata(output, config, environment):
    json_write(output/"config.json", config)
    (output/"config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=True), encoding="utf-8")
    json_write(output/"environment.json", environment)


def time_bounds(dataset):
    return {name: {"rows": [lo, hi], "first_time": float(dataset.times[lo]), "last_time": float(dataset.times[hi-1])}
            for name, (lo, hi) in dataset.manifest["splits"].items()}


def _target_rows(dataset, split, config):
    options = config["train"] if split == "train" else config["evaluation"]
    limit = options.get("max_targets")
    if split == "test":
        limit = options.get("test_max_targets", limit)
    return dataset.rows(split, limit)


def _batches(rows, size):
    if size < 1:
        raise ValueError("Batch size must be positive")
    for start in range(0, len(rows), size):
        yield rows[start:start+size]


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def stage_features(dataset, config):
    if not config["train"].get("cache_features_on_device", False):
        return None, 0.0
    start = time.perf_counter()
    device = config["resolved_device"]
    arrays = (dataset.numeric, dataset.category)
    if getattr(dataset, "extra_numeric", None) is not None:
        arrays += (dataset.extra_numeric,)
    store = tuple(torch.from_numpy(np.array(values, order="C", copy=True)).to(device) for values in arrays)
    _sync(device)
    return store, time.perf_counter() - start


def add_logit_offset(score, dataset, rows):
    if dataset.residual_clip is not None:
        score = score.clamp(-dataset.residual_clip, dataset.residual_clip)
    if dataset.logit_offset is None:
        return score
    offset = torch.as_tensor(dataset.logit_offset[rows], dtype=torch.float32, device=score.device)
    return score.float() + offset


def _infer_torch(model, dataset, graph, config, rows, feature_store, warmup=False, representation=None,
                 output_logits=False):
    model.eval()
    device = config["resolved_device"]
    size = config["train"]["eval_batch_size"]
    seed = config["seed"]
    amp = config["train"].get("precision") == "fp16"
    result, representations, sampling, forward = [], [], 0.0, 0.0
    stats = SamplingStats(graph.relations) if graph is not None and config["model"]["name"] == "gnn" and warmup else None
    with torch.inference_mode(), torch.autocast(device, dtype=torch.float16, enabled=amp):
        if warmup:
            batch, _ = tensor_batch(dataset, graph, config, rows[:size], seed, device, feature_store)
            model(*batch)
            del batch
        _sync(device)
        start = time.perf_counter()
        for ids in _batches(rows, size):
            batch, elapsed = tensor_batch(dataset, graph, config, ids, seed, device, feature_store, stats)
            sampling += elapsed
            _sync(device)
            tick = time.perf_counter()
            if representation is None:
                score = model(*batch)
            else:
                score, hidden = model(*batch, representation=representation)
            score = add_logit_offset(score, dataset, ids)
            _sync(device)
            forward += time.perf_counter() - tick
            score = score.float()
            result.append((score if output_logits else score.sigmoid()).cpu().numpy())
            if representation is not None:
                representations.append(hidden.float().cpu().numpy())
        scores = np.concatenate(result)
        total = time.perf_counter() - start
    if representation is not None:
        scores = np.column_stack((scores, np.concatenate(representations)))
    return scores, {"total_s": total, "forward_s": forward, "sampling_s": sampling,
                    "throughput_per_s": len(rows) / total, "batch_size": size,
                    "sampling": stats.summary() if stats else None}


def _infer_boost(model, dataset, history, config, rows):
    kind = config["model"]["name"]
    size = max(4096, config["train"]["eval_batch_size"])
    result, forward = [], 0.0

    def predict(values):
        return booster_scores(model, values, kind, config["threads"])

    if config["resolved_device"] == "cuda":
        predict(boost_input(dataset, history, rows[:size], kind))
        _sync("cuda")
    start = time.perf_counter()
    for ids in _batches(rows, size):
        values = boost_input(dataset, history, ids, kind)
        tick = time.perf_counter()
        result.append(predict(values))
        _sync(config["resolved_device"])
        forward += time.perf_counter() - tick
    scores = np.concatenate(result)
    total = time.perf_counter() - start
    return scores, {"total_s": total, "forward_s": forward, "sampling_s": 0.0, "throughput_per_s": len(rows)/total, "batch_size": size}


def _fit_torch(dataset, graph, config, checkpoint, feature_store, model=None, train_rows=None):
    model_config = config["model"]
    if model is None:
        model = build_neural(dataset, graph, model_config)
    device, train, seed = config["resolved_device"], config["train"], config["seed"]
    model.to(device)
    if train_rows is None:
        train_rows = _target_rows(dataset, "train", config)
    else:
        lo, hi = dataset.manifest["splits"]["train"]
        if len(train_rows) == 0 or np.any((train_rows < lo) | (train_rows >= hi)) or len(np.unique(train_rows)) != len(train_rows):
            raise ValueError("Explicit training rows must be unique and inside the training split")
    val_rows = None if train.get("fixed_epochs", False) else _target_rows(dataset, "val", config)
    positives = int(dataset.labels[train_rows].sum())
    if not 0 < positives < len(train_rows):
        raise ValueError("Weighted BCE requires both classes in the training split")
    power = train.get("positive_weight_power", 1.0)
    if not 0 <= power <= 1:
        raise ValueError("Positive-class weight power must be in [0, 1]")
    weight = torch.tensor(((len(train_rows)-positives)/positives)**power, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train["lr"], weight_decay=train["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=train["scheduler_factor"],
        patience=train["scheduler_patience"], min_lr=train["min_lr"],
    )
    amp = train.get("precision") == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rng = np.random.default_rng(seed)
    history, best, best_epoch, sampling, elapsed = [], -np.inf, None, 0.0, 0.0
    patience = train.get("early_stopping_patience")
    min_epochs = train.get("early_stopping_min_epochs", 1)
    if train["epochs"] < 1:
        raise ValueError("Expected at least one training epoch")
    if patience is not None and (not isinstance(patience, int) or patience < 1):
        raise ValueError("Early stopping patience must be a positive integer")
    if patience is not None and val_rows is not None and (not isinstance(min_epochs, int) or not 1 <= min_epochs <= train["epochs"]):
        raise ValueError("Minimum early stopping epochs must be inside the training budget")
    fit_start = time.perf_counter()
    for epoch in range(1, train["epochs"]+1):
        model.train()
        order = rng.permutation(train_rows)
        start, steps = time.perf_counter(), 0
        loss_sum = torch.zeros((), device=device)
        gradient = torch.zeros((), device=device)
        for rows in _batches(order, train["batch_size"]):
            batch, took = tensor_batch(dataset, graph, config, rows, seed + epoch * 100003, device, feature_store)
            sampling += took
            labels = torch.as_tensor(dataset.labels[rows], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.float16, enabled=amp):
                logits = add_logit_offset(model(*batch), dataset, rows)
                loss = F.binary_cross_entropy_with_logits(logits.float(), labels, pos_weight=weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train["gradient_clip"], error_if_nonfinite=not amp)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach() * len(rows)
            gradient += norm.detach()
            steps += 1
        _sync(device)
        train_s = time.perf_counter() - start
        elapsed += train_s
        validation_timing, scores_by_metric, selection = None, None, None
        if val_rows is not None:
            scores, validation_timing = _infer_torch(model, dataset, graph, config, val_rows, feature_store, output_logits=True)
            scores_by_metric = ranking(dataset.labels[val_rows], scores)
            selection = scores_by_metric[train["selection_metric"]]
            if selection is None:
                raise ValueError("Checkpoint selection metric is undefined on validation")
        loss = float(loss_sum) / len(order)
        history.append({
            "epoch": epoch, "loss": loss, "lr": optimizer.param_groups[0]["lr"],
            "gradient_norm_mean": float(gradient)/steps if torch.isfinite(gradient) else None, "training_s": train_s,
            "validation": scores_by_metric, "validation_inference": validation_timing,
        })
        if selection is None or selection > best:
            best_epoch = epoch
            best = selection
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "config": config,
                        "validation_selection": selection}, checkpoint)
        if selection is not None:
            scheduler.step(selection)
        detail = f" validation {train['selection_metric']}={selection:.5f}" if selection is not None else ""
        print(f"  epoch {epoch}/{train['epochs']} loss={loss:.5f}{detail}", flush=True)
        if selection is not None and patience is not None and epoch >= min_epochs and epoch - best_epoch >= patience:
            break
    best_state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(best_state["state_dict"])
    return model, history, best_epoch, {
        "training_s": elapsed, "fit_wall_s": time.perf_counter()-fit_start,
        "training_sampling_s": sampling, "positive_weight": float(weight),
        "epochs_completed": len(history), "early_stopped": len(history) < train["epochs"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)
                                - sum(layer.embedding_dim for layer in model.modules()
                                      if isinstance(layer, torch.nn.Embedding) and layer.padding_idx is not None
                                      and layer.weight.requires_grad),
    }


def _write_predictions(path, dataset, rows, scores, probabilities):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["TransactionID", "TransactionDT", "isFraud", "logit", "probability"])
        writer.writerows(zip(dataset.ids[rows], dataset.times[rows], dataset.labels[rows], scores, probabilities))


def run_one(config, dataset, graph, preparation, output):
    options = dict(config)
    kind = options["model"]["name"]
    if kind not in NEURAL | BOOSTERS:
        raise ValueError(f"Unknown model: {kind}")
    if options["device"] == "auto":
        device = "cuda" if torch.cuda.is_available() and kind in NEURAL else "cpu"
    else:
        device = options["device"]
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unavailable device: {device}")
    options["resolved_device"] = device
    precision = options["train"].get("precision", "fp32")
    cache_features = options["train"].get("cache_features_on_device", False)
    if precision not in {"fp32", "fp16"} or (precision == "fp16" and (device != "cuda" or kind not in NEURAL)):
        raise ValueError("fp16 is supported for neural models on CUDA")
    if cache_features and (device != "cuda" or kind not in NEURAL):
        raise ValueError("Device feature cache is supported for neural models on CUDA")
    torch.set_num_threads(options["threads"])
    torch.use_deterministic_algorithms(options["deterministic"], warn_only=True)
    if device == "cuda" and options["deterministic"]:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed = options["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    environment = run_environment(options, device)
    output.mkdir(parents=True, exist_ok=False)
    write_run_metadata(output, options, environment)
    evaluation_splits = ("val", "test") if options["evaluation"]["test"] else ("val",)
    cohorts = {split: _target_rows(dataset, split, options) for split in ("train", *evaluation_splits)}
    cohort_metadata = sample_manifest(output, dataset, **cohorts)
    start = time.perf_counter()
    memory = PeakMemory(gpu=device == "cuda")
    with memory, threadpool_limits(limits=options["threads"]):
        history_matrix = None
        aggregate_s = 0.0
        if kind == "history_boost":
            tick = time.perf_counter()
            history_matrix = history_features(dataset, graph)
            aggregate_s = time.perf_counter() - tick
        feature_upload_s = 0.0
        if kind in NEURAL:
            feature_store, feature_upload_s = stage_features(dataset, options)
            model, history, best_epoch, performance = _fit_torch(dataset, graph, options, output / "model.pt", feature_store)

            def infer(rows):
                return _infer_torch(model, dataset, graph, options, rows, feature_store, warmup=True, output_logits=True)
        else:
            model, history, performance = fit_booster(dataset, history_matrix, options, output / "model.pkl")
            best_epoch = None

            def infer(rows):
                return _infer_boost(model, dataset, history_matrix, options, rows)

        json_write(output / "history.json", history)
        splits = {}
        threshold, operating = 0.5, {}
        for split in evaluation_splits:
            rows = cohorts[split]
            scores, timing = infer(rows)
            if split == "val":
                threshold = validation_threshold(dataset.labels[rows], scores)
                calibration = fit_calibration(dataset.labels[rows], scores)
                if targets := options["evaluation"].get("target_precision"):
                    operating = precision_operating_points(dataset.labels[rows], scores, targets)
            probabilities = calibrated_probabilities(scores, calibration)
            splits[split] = {
                "targets": len(rows),
                "quality": evaluate(dataset.labels[rows], scores, threshold, options["evaluation"]["top_k"],
                                    probabilities, dataset.ids[rows]),
                "calibration": calibration,
                "inference": timing,
                "recall_at_validation_precision": evaluate_operating_points(dataset.labels[rows], scores, operating),
            }
            _write_predictions(output / f"{split}_predictions.csv.gz", dataset, rows, scores, probabilities)
    summary = {
        "name": options.get("name", kind), "dataset": options["data"]["name"], "protocol": options["protocol"],
        "seed": seed, "device": device, "best_epoch": best_epoch, "splits": splits,
        "data_sha256": dataset.manifest["sha256"],
        "training_targets": len(cohorts["train"]), "cohorts": cohort_metadata, "time_bounds": time_bounds(dataset),
        "performance": {**preparation, **performance, "historical_features_s": aggregate_s,
                        "elapsed_s": time.perf_counter() - start, "peak_run_rss_bytes": memory.rss,
                        "features_to_device_s": feature_upload_s,
                        "peak_rss_bytes": max(memory.rss, preparation.get("peak_preprocessing_rss_bytes") or 0,
                                              preparation.get("peak_graph_rss_bytes") or 0),
                        "peak_gpu_process_bytes": memory.gpu,
                        "peak_torch_gpu_bytes": torch.cuda.max_memory_allocated() if device == "cuda" and kind in NEURAL else None},
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    json_write(output / "summary.json", summary)
    return summary
