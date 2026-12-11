"""Exact-budget study of entity identity, temporal messages, and explicit history."""
import functools
import time
from dataclasses import replace

from .boosting import boost_input, booster_scores, fit_booster
from .config import merge
from .graph import history_features
from .history import second_order_history, temporal_history
from .hybrids import _categorical_indices, _timed
from .artifacts import PeakMemory, json_write
from .metrics import ranking

import numpy as np


def _spread(rows, count):
    return rows[np.linspace(0, len(rows)-1, count, dtype=np.int64)]


def nested_rows(rows, count, anchor_count, *, anchor=None):
    """Keep an evenly ranked main cohort and nest the other budgets around it."""
    if not 0 < count <= len(rows):
        raise ValueError(f"Budget needs {count} labels from only {len(rows)} available rows")
    if anchor is None:
        anchor = _spread(rows, min(anchor_count, len(rows)))
    if count == len(anchor):
        return anchor
    if count < len(anchor):
        order = np.random.default_rng(42).permutation(len(anchor))
        return np.sort(anchor[order[:count]])
    return np.sort(np.concatenate((anchor, _spread(np.setdiff1d(rows, anchor, assume_unique=True), count-len(anchor)))))


def assign_budget(study, budget, main_budget, previous_selector=False):
    if budget % 2 or main_budget % 2:
        raise ValueError("Both label budgets must split evenly into A and B")
    if previous_selector:
        a_anchor = study.a.rows("train", main_budget//2)
        b_anchor = study.b.rows("train", main_budget//2)
    else:
        a_anchor = b_anchor = None
    study.a_rows = nested_rows(study.a.rows("train"), budget//2, main_budget//2, anchor=a_anchor)
    study.b_rows = nested_rows(study.b.rows("train"), budget//2, main_budget//2, anchor=b_anchor)
    study.union_rows = np.concatenate((study.a_rows, study.b_rows))


def history_views(dataset, graph, requested=None, collect_slices=True):
    views = {"raw": (None, 0.)}
    if requested is None or "legacy" in requested:
        views["legacy"] = _timed(history_features, dataset, graph)
    gate = None
    if collect_slices or requested is None or requested & {"compact", "extended", "gate", "second_order"}:
        (compact, extended, gate), compute_s = _timed(temporal_history, dataset, graph)
        views.update({"compact": (compact, compute_s), "extended": (extended, compute_s),
                      "gate": (gate.reshape(len(dataset.ids), -1), compute_s)})
    return views, gate


def variant_model(study, spec):
    model = dict(spec.get("model", {}))
    if "tau_by_relation" in model:
        scales = model.pop("tau_by_relation")
        model["tau_hours"] = [scales.get(name, scales["default"]) for name, _, _ in study.graph.relations]
    return model


def measure_relation_removal(study, model, config, view):
    names = [name for name, _, _ in study.graph.relations]
    groups = {
        "card1–card6": [name for name in names if name.startswith("card")],
        "addr1–addr2": [name for name in names if name.startswith("addr")],
        **{name: [name] for name in ("ProductCD", "P_emaildomain", "R_emaildomain") if name in names},
    }
    data = {}
    for group, relations in groups.items():
        if not relations:
            continue
        masked = merge(config, {"model": {"masked_message_relations": relations}})
        predict = study.neural_predictor(model, masked, lambda: view)
        scores, timing = predict(study.val)
        data[group] = {"relations": relations, **ranking(study.labels, scores), "inference": timing}
    json_write(study.output/"relation_removal_validation.json", data)


def run_models(study, names, views, gate):
    config, ds = study.config, study.dataset
    specs = config["experiment"]["models"]
    for name in names:
        spec = specs[name]
        group = spec["family"]
        feature_set = spec.get("features", "raw")
        history, preparation = views[feature_set]
        model_cfg = variant_model(study, spec)
        if group == "tree":
            kind = model_cfg.get("name", "lightgbm")
            table = ds
            if spec.get("time_only"):
                column = ds.manifest["numeric_names"].index("TransactionDT")
                table = replace(ds, numeric=ds.numeric[:, column:column+1], category=ds.category[:, :0])
            elif spec.get("remove_time"):
                column = ds.manifest["numeric_names"].index("TransactionDT")
                table = replace(ds, numeric=np.delete(ds.numeric, column, axis=1))
            matrix = functools.partial(boost_input, table, history, model_name=kind)
            if kind == "catboost":
                model_options = merge(config, {"model": model_cfg, "resolved_device": "cpu"})
                validation_rows = None
                if "validation_stop_fraction" in config["evaluation"]:
                    from .training import checkpoint_validation_rows
                    validation_rows = checkpoint_validation_rows(table, config)
                with PeakMemory() as peak:
                    tree, _, profile = fit_booster(table, history, model_options, study.output/f"{name}.pkl",
                                                   train_rows=study.union_rows, validation_rows=validation_rows)
                cost = {**profile, "total_train_s": profile["training_s"] + profile["training_input_s"],
                        "peak_rss_bytes": peak.rss}

                def predict(rows, tree=tree, matrix=matrix):
                    inputs, input_s = _timed(matrix, rows)
                    scores, forward_s = _timed(booster_scores, tree, inputs, "catboost", study.threads)
                    return scores, {"input_s": input_s, "tree_forward_s": forward_s}

            else:
                with PeakMemory() as peak:
                    tree, cost = study.fit_tree(name, matrix, study.union_rows, _categorical_indices(table))
                cost["peak_rss_bytes"] = peak.rss
                predict = study.tree_predictor(tree, matrix)
        elif group == "hybrid":
            model_options = merge(config["model"], model_cfg)
            representation = model_options["layers"] if model_options["name"] == "gnn" else 0
            upstream = replace(study.upstream, relation_context=gate) if model_cfg.get("temporal_gate") else None
            study.reverse_control(name, model_cfg, representation, history=history, history_s=preparation,
                                  train_rows=study.a_rows, upstream=upstream)
            continue
        else:
            if model_cfg.get("temporal_gate"):
                base = replace(ds, relation_context=gate)
                preparation = views["gate"][1]
            else:
                base = ds
            scale = None
            if history is not None and feature_set != "gate":
                tick = time.perf_counter()
                selected = history[study.union_rows]
                scale = (selected.mean(axis=0), np.maximum(selected.std(axis=0), 1e-4))
                del selected
                preparation += time.perf_counter()-tick
            view = replace(base, extra_numeric=history, extra_scale=scale)
            model, variant, cost = study.fit_neural(name, view, model_overrides=model_cfg, train_rows=study.union_rows,
                                                   train_overrides=spec.get("train"))
            predict = study.neural_predictor(model, variant, lambda view=view: view)
            if variant["model"].get("architecture") == "temporal_relation" and model_cfg.get("decay") in {"fixed", "learned"}:
                cost["tau_hours"] = model.block.time_scales().detach().tolist()
            experiment = config["experiment"]
            lock = experiment.get("selection_lock") or {}
            if (experiment["phase"] == "final" and config["seed"] == 42
                    and name == lock.get("graph", {}).get("winner")):
                measure_relation_removal(study, model, variant, view)
            if scale is not None:
                np.savez_compressed(study.output/f"{name}_history_scale.npz", center=scale[0], scale=scale[1])
        cost["history_feature_s"] = preparation
        cost["total_train_s"] += preparation
        cost["training_labels"] = len(study.union_rows)
        json_write(study.output/f"{name}_variant.json", {"features": feature_set, "model": merge(config["model"], model_cfg),
                                                       "train": merge(config["train"], spec.get("train", {}))})
        study.register(name, group, predict, cost, training_cohort="union")
        if config["experiment"].get("discard_screening_predictors") and not config["evaluation"]["test"]:
            study.predictors.pop(name)


def extend_views(views, graph, gate, name):
    if name not in views:
        richer, seconds = _timed(second_order_history, graph, gate)
        view, cost = views["extended"]
        views[name] = (np.column_stack((view, richer)), cost+seconds)
