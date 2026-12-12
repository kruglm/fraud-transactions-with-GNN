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


def validation_window_rows(dataset, lower=0.0, upper=1.0, limit=None):
    """Split validation by row fraction without dividing tied timestamps."""
    if not 0 <= lower < upper <= 1:
        raise ValueError("Validation window fractions must increase within [0, 1]")
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ValueError("max_targets must be a positive integer")
    start, stop = dataset.manifest["splits"]["val"]
    width = stop - start

    def boundary(fraction):
        if fraction == 1:
            return stop
        time = dataset.times[start + int(width * fraction)]
        return start + int(np.searchsorted(dataset.times[start:stop], time, side="left"))

    first, last = boundary(lower), boundary(upper)
    if first >= last:
        raise ValueError("Validation window is empty after aligning timestamp ties")
    if limit is None or limit >= last - first:
        return np.arange(first, last, dtype=np.int64)
    return np.linspace(first, last - 1, limit, dtype=np.int64)


def checkpoint_validation_rows(dataset, config):
    if config["train"].get("fixed_epochs", False):
        return None
    evaluation = config["evaluation"]
    if {"validation_stop_fraction", "validation_stop_max_targets"} & evaluation.keys():
        return validation_window_rows(dataset, upper=evaluation.get("validation_stop_fraction", 1.0),
                                      limit=evaluation.get("validation_stop_max_targets", evaluation.get("max_targets")))
    return _target_rows(dataset, "val", config)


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
    inference_options = {}
    if config["model"]["name"] == "gnn" and config["model"].get("architecture") == "neighborhood":
        top_k = (config["model"].get("adaptive_edges") or {}).get("eval_top_k")
        if top_k is not None:
            inference_options["edge_top_k"] = top_k
    stats = SamplingStats(graph.relations) if graph is not None and config["model"]["name"] == "gnn" and warmup else None
    with torch.inference_mode(), torch.autocast(device, dtype=torch.float16, enabled=amp):
        if warmup:
            batch, _ = tensor_batch(dataset, graph, config, rows[:size], seed, device, feature_store)
            model(*batch, **inference_options)
            del batch
        _sync(device)
        start = time.perf_counter()
        for ids in _batches(rows, size):
            batch, elapsed = tensor_batch(dataset, graph, config, ids, seed, device, feature_store, stats)
            sampling += elapsed
            _sync(device)
            tick = time.perf_counter()
            if representation is None:
                score = model(*batch, **inference_options)
            else:
                score, hidden = model(*batch, representation=representation, **inference_options)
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


class _NeuralObjective:
    def __init__(self, train):
        self.name = train.get("loss", "bce")
        self.gamma = train.get("focal_gamma", 2.0)
        self.max_pairs = train.get("pairwise_max_pairs", 4096)
        self.bce_weight = train.get("pairwise_bce_weight", 0.2)
        if self.name not in {"bce", "focal", "pairwise"}:
            raise ValueError(f"Unknown neural loss: {self.name}")
        if self.name == "focal" and not (np.isfinite(self.gamma) and self.gamma >= 0):
            raise ValueError("Focal gamma must be finite and nonnegative")
        if self.name == "pairwise":
            if not isinstance(self.max_pairs, int) or not 1 <= self.max_pairs <= 65536:
                raise ValueError("Pairwise max pairs must be an integer in [1, 65536]")
            if not 0 <= self.bce_weight <= 1:
                raise ValueError("Pairwise BCE weight must be in [0, 1]")

    def pairs(self, labels, rng):
        if self.name != "pairwise":
            return None
        positives, negatives = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
        count = len(positives) * len(negatives)
        if not count:
            return None
        indices = (np.arange(count) if count <= self.max_pairs
                   else rng.choice(count, size=self.max_pairs, replace=False, shuffle=False))
        return np.stack((positives[indices // len(negatives)], negatives[indices % len(negatives)]))

    def __call__(self, logits, labels, weight, pairs=None):
        scores = logits.float()
        if self.name == "focal":
            bce = F.binary_cross_entropy_with_logits(scores, labels, pos_weight=weight, reduction="none")
            signed_scores = scores * (2 * labels - 1)
            modulator = (-self.gamma * F.softplus(signed_scores)).exp()
            return (modulator * bce).mean()
        bce = F.binary_cross_entropy_with_logits(scores, labels, pos_weight=weight)
        if pairs is None:
            return bce
        positive, negative = torch.as_tensor(pairs, device=scores.device)
        rank_loss = F.softplus(scores[negative] - scores[positive]).mean()
        return (1 - self.bce_weight) * rank_loss + self.bce_weight * bce


def _fit_torch(dataset, graph, config, checkpoint, feature_store, model=None, train_rows=None):
    model_config = config["model"]
    if model is None:
        model = build_neural(dataset, graph, model_config)
    device, train, seed = config["resolved_device"], config["train"], config["seed"]
    residual_penalty = train.get("residual_penalty", 0.0)
    if not np.isfinite(residual_penalty) or residual_penalty < 0:
        raise ValueError("The residual penalty must be finite and nonnegative")
    if residual_penalty and dataset.logit_offset is None:
        raise ValueError("The residual penalty needs an existing logit offset")
    model.to(device)
    if train_rows is None:
        train_rows = _target_rows(dataset, "train", config)
    else:
        lo, hi = dataset.manifest["splits"]["train"]
        if len(train_rows) == 0 or np.any((train_rows < lo) | (train_rows >= hi)) or len(np.unique(train_rows)) != len(train_rows):
            raise ValueError("Explicit training rows must be unique and inside the training split")
    val_rows = checkpoint_validation_rows(dataset, config)
    positives = int(dataset.labels[train_rows].sum())
    if not 0 < positives < len(train_rows):
        raise ValueError("Neural training requires both classes in the training cohort")
    power = train.get("positive_weight_power", 1.0)
    if not 0 <= power <= 1:
        raise ValueError("Positive-class weight power must be in [0, 1]")
    positive_weight = ((len(train_rows)-positives)/positives)**power
    weight = torch.tensor(positive_weight, device=device)
    objective = _NeuralObjective(train)
    optimizer_name = train.get("optimizer", "adamw")
    optimizers = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}
    if optimizer_name not in optimizers:
        raise ValueError(f"Unknown neural optimizer: {optimizer_name}")
    optimizer = optimizers[optimizer_name](model.parameters(), lr=train["lr"], weight_decay=train["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=train["scheduler_factor"],
        patience=train["scheduler_patience"], min_lr=train["min_lr"],
    )
    amp = train.get("precision") == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rng = np.random.default_rng(seed)
    pair_rng = np.random.default_rng(seed)
    if val_rows is not None:
        val_labels = dataset.labels[val_rows]
        validation_labels = torch.as_tensor(val_labels, dtype=torch.float32)
        validation_weight = torch.tensor(positive_weight)
        validation_pairs = objective.pairs(val_labels, np.random.default_rng(seed))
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
    activity, active_parameters = None, None
    if train.get("track_active_parameters", False):
        # A nonzero data gradient counts once across the first pass through all training roots.
        activity = [(p, torch.zeros_like(p, dtype=torch.bool)) for p in model.parameters() if p.requires_grad]
    for epoch in range(1, train["epochs"]+1):
        model.train()
        order = rng.permutation(train_rows)
        start, steps = time.perf_counter(), 0
        loss_sum = torch.zeros((), device=device)
        gradient = torch.zeros((), device=device)
        for rows in _batches(order, train["batch_size"]):
            batch, took = tensor_batch(dataset, graph, config, rows, seed + epoch * 100003, device, feature_store)
            sampling += took
            raw_labels = dataset.labels[rows]
            labels = torch.as_tensor(raw_labels, dtype=torch.float32, device=device)
            pairs = objective.pairs(raw_labels, pair_rng)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.float16, enabled=amp):
                correction = model(*batch)
                logits = add_logit_offset(correction, dataset, rows)
                loss = objective(logits, labels, weight, pairs)
                if residual_penalty:
                    correction = correction.float()
                    if dataset.residual_clip is not None:
                        correction = correction.clamp(-dataset.residual_clip, dataset.residual_clip)
                    loss = loss + residual_penalty * correction.square().mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train["gradient_clip"], error_if_nonfinite=not amp)
            if activity is not None:
                # GradScaler skips an update if its gradients overflow.
                finite = torch.isfinite(norm) if amp else None
                for parameter, observed in activity:
                    if parameter.grad is not None:
                        has_gradient = parameter.grad != 0
                        if finite is not None:
                            has_gradient.logical_and_(finite)
                        observed.logical_or_(has_gradient)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach() * len(rows)
            gradient += norm.detach()
            steps += 1
        if activity is not None:
            active_parameters = int(torch.stack([observed.sum() for _, observed in activity]).sum())
            activity = None
        _sync(device)
        train_s = time.perf_counter() - start
        elapsed += train_s
        validation_timing, scores_by_metric, selection = None, None, None
        validation_loss, validation_log_loss = None, None
        if val_rows is not None:
            scores, validation_timing = _infer_torch(model, dataset, graph, config, val_rows, feature_store, output_logits=True)
            validation_scores = torch.from_numpy(scores)
            validation_loss = float(objective(validation_scores, validation_labels, validation_weight, validation_pairs))
            validation_log_loss = float(F.binary_cross_entropy_with_logits(validation_scores, validation_labels))
            scores_by_metric = ranking(val_labels, scores)
            selection = scores_by_metric[train["selection_metric"]]
            if selection is None:
                raise ValueError("Checkpoint selection metric is undefined on validation")
        loss = float(loss_sum) / len(order)
        history.append({
            "epoch": epoch, "loss": loss, "lr": optimizer.param_groups[0]["lr"],
            "gradient_norm_mean": float(gradient)/steps if torch.isfinite(gradient) else None, "training_s": train_s,
            "validation_loss": validation_loss, "validation_log_loss": validation_log_loss,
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
    profile = {
        "training_s": elapsed, "fit_wall_s": time.perf_counter()-fit_start,
        "training_sampling_s": sampling, "positive_weight": float(weight),
        "optimizer": optimizer_name, "objective": objective.name,
        "epochs_completed": len(history), "early_stopped": len(history) < train["epochs"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)
                                - sum(layer.embedding_dim for layer in model.modules()
                                      if isinstance(layer, torch.nn.Embedding) and layer.padding_idx is not None
                                      and layer.weight.requires_grad),
    }
    if active_parameters is not None:
        profile.update(active_parameters=active_parameters, active_parameter_epochs=1)
    if residual_penalty:
        profile["residual_penalty"] = residual_penalty
    return model, history, best_epoch, profile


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
    if kind in NEURAL and {"validation_stop_fraction", "validation_stop_max_targets"} & options["evaluation"].keys():
        checkpoint_val = checkpoint_validation_rows(dataset, options)
        if checkpoint_val is not None:
            cohorts["checkpoint_val"] = checkpoint_val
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
