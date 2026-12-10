"""Causal risk snapshots and controlled temporal relation-gate experiments."""
import functools
import hashlib
import time
from dataclasses import replace

import joblib
import numpy as np
from scipy.special import expit

from .artifacts import json_write
from .boosting import boost_input
from .config import merge
from .data import prepare, prefix_boundary
from .graph import TransactionGraph, history_features
from .hybrids import _categorical_indices, _fit_lightgbm, feature_view
from .training import _batches, _target_rows


def risk_intervals(dataset, cut, rows, end, fractions):
    splits = sorted({prefix_boundary(dataset.times, cut, fraction) for fraction in (*fractions, 1.)})
    for stop, score_stop in zip(splits, (*splits[1:], end)):
        train = rows[rows < stop]
        if stop >= score_stop:
            continue
        if len(train) and dataset.times[train[-1]] >= dataset.times[stop]:
            raise ValueError("A risk score must be issued strictly after its last training timestamp")
        yield stop, score_stop, train


def prefix_risks(study, end):
    config = study.config
    # Neither a scaling statistic nor an imputed median may come from later risk-scoring intervals.
    risk_config = merge(config, {"data": {"preprocessing": {
        "numeric_impute": "zero", "scale": False, "unknown_category": "separate",
    }}})
    started = time.perf_counter()
    dataset, profile = prepare(risk_config)
    if not np.array_equal(dataset.ids, study.dataset.ids):
        raise ValueError("Risk source and gate input must describe the same transactions")
    logits = np.zeros(len(dataset.ids), dtype=np.float32)
    model_ids = np.full(len(dataset.ids), -1, dtype=np.int16)
    records, memberships = [], {}
    numeric = dataset.numeric.shape[1]
    fractions = config["hybrid"]["risk_prefix_fractions"]
    for index, (start, stop, train) in enumerate(risk_intervals(dataset, study.cut, study.a_rows, end, fractions)):
        labels = dataset.labels[train]
        if not len(labels) or not labels.min() < labels.max():
            continue
        vocab = dataset.category[:start].max(axis=0, initial=1)

        def features(rows):
            values = boost_input(dataset, None, rows, "lightgbm")
            categorical = values[:, numeric:]
            categorical[categorical > vocab] = 0
            return values

        tick = time.perf_counter()
        tree = _fit_lightgbm(features(train), labels, config, _categorical_indices(dataset))
        fitted_s = time.perf_counter()-tick
        tick = time.perf_counter()
        for rows in _batches(np.arange(start, stop), 8192):
            logits[rows] = tree.predict(features(rows), raw_score=True, num_threads=study.threads)
        predicted_s = time.perf_counter()-tick
        model_ids[start:stop] = index
        train_ids = dataset.ids[train].astype("<i8")
        memberships[f"model_{index}"] = train_ids
        records.append({
            "model": index, "train_labels": len(train), "train_last_time": float(dataset.times[train[-1]]),
            "score_start_time": float(dataset.times[start]), "score_last_time": float(dataset.times[stop-1]),
            "score_rows": [start, stop], "train_ids_sha256": hashlib.sha256(train_ids.tobytes()).hexdigest(),
            "fit_s": fitted_s, "score_s": predicted_s,
        })
        joblib.dump(tree, study.output/f"risk_model_{index}.pkl", compress=3)
    available = model_ids >= 0
    if not available[study.b_rows].all():
        raise ValueError("Every second-stage root must have an A-only risk score")
    np.savez_compressed(study.output/"prefix_risks.npz", ids=dataset.ids[:end],
                        score_model=model_ids[:end], logit=logits[:end], **memberships)
    wall_s = time.perf_counter()-started
    json_write(study.output/"risk_audit.json", {"models": records, "preprocessing": profile,
                                             "unscored": int((~available[:end]).sum()), "wall_s": wall_s})
    return np.column_stack((logits, available)), wall_s


def relation_inputs(dataset, history, risk):
    """Per-relation availability and risk at each transaction's own timestamp."""
    shape = (*dataset.entities.shape, 7)
    result = np.empty(shape, dtype=np.float32)
    result[:, :, 0] = np.log1p(history[:, 0::5])
    result[:, :, 1] = np.log1p(np.maximum(history[:, 3::5], 0)/3600)
    result[:, :, 2] = np.log1p(history[:, 4::5]*1_000_000)
    result[:, :, 3] = (dataset.entities >= 0) & (history[:, 0::5] == 0)
    result[:, :, 4] = dataset.entities < 0
    result[:, :, 5] = np.clip(risk[:, :1], -16, 16)/8
    result[:, :, 6] = risk[:, 1:]
    return result


def relation_views(dataset, history, risk):
    relation = relation_inputs(dataset, history, risk)
    history_raw = np.ascontiguousarray(relation[:, :, :5].reshape(len(dataset.ids), -1))
    scaled_risk = np.column_stack((np.clip(risk[:, 0], -16, 16)/8, risk[:, 1]))
    weight = np.where(risk[:, 1] == 1, .5+expit(risk[:, 0]), 1).astype(np.float32)
    view_options = {
        "plain_gnn": {}, "history_gnn": {"extra": history_raw},
        "risk_input_gnn": {"extra": scaled_risk}, "risk_edges_gnn": {"edge_risk": weight},
        "learned_gate": {"relation_context": relation},
        "history_gate": {"relation_context": relation, "drop_context": [5, 6]},
        "no_history_gate": {"relation_context": relation, "drop_context": [0, 1, 2]},
        "no_novelty_gate": {"relation_context": relation, "drop_context": [3]},
        "no_card1_gate": {"relation_context": relation}, "fixed_gate": {"relation_context": relation},
        "mlp_risk_history": {"extra": np.column_stack((history_raw, scaled_risk))},
    }
    return relation, view_options


def relation_view(dataset, extra=None, relation_context=None, edge_risk=None, drop_context=()):
    if drop_context:
        relation_context = relation_context.copy()
        relation_context[:, :, drop_context] = 0
    view = feature_view(dataset, extra=extra)
    return replace(view, relation_context=relation_context, edge_risk=edge_risk)


def run_relation_study(study):
    cfg, dataset = study.config, study.dataset
    end = dataset.manifest["splits"]["test" if cfg["evaluation"]["test"] else "val"][1]
    risk, risk_s = prefix_risks(study, end)
    tick = time.perf_counter()
    history = history_features(dataset, study.graph)
    relation, view_options = relation_views(dataset, history, risk)
    history_s = time.perf_counter()-tick
    variants = cfg["hybrid"].get("gate_variants", view_options)
    default_model = {"mode": "relational", "operator": "sage", "relation_context_width": relation.shape[2]}

    for name in variants:
        options = view_options[name]
        make_view = functools.partial(relation_view, dataset, **options)
        graph = study.graph
        overrides = dict(default_model)
        uses_risk = name in {"risk_input_gnn", "risk_edges_gnn", "learned_gate", "no_history_gate",
                             "no_novelty_gate", "no_card1_gate", "mlp_risk_history"}
        if name == "mlp_risk_history":
            overrides["name"] = "mlp"
        elif name == "risk_edges_gnn":
            overrides["risk_edges"] = True
        elif options.get("relation_context") is not None:
            overrides["relation_gate"] = "fixed" if name == "fixed_gate" else "learned"
        if name == "no_card1_gate":
            graph = TransactionGraph(dataset, merge(cfg, {"graph": {"excluded_relations": ["card1"]}}))
        model, net_cfg, profile = study.fit_neural(name, make_view(), model_overrides=overrides,
                                                   graph=graph, train_rows=study.b_rows)
        uses_history = name in {"history_gnn", "learned_gate", "history_gate", "no_novelty_gate",
                                "no_card1_gate", "fixed_gate", "mlp_risk_history"}
        profile.update({"risk_snapshot_s": risk_s if uses_risk else 0., "context_preparation_s": history_s if uses_history else 0.,
                        "online_tree_cost_included": not uses_risk,
                        "training_labels": len(study.union_rows if uses_risk else study.b_rows)})
        profile["total_train_s"] += profile["risk_snapshot_s"] + profile["context_preparation_s"]
        json_write(study.output/f"{name}_variant.json", {"model": net_cfg["model"], "input_channels": list(options),
                    "dropped_context_columns": options.get("drop_context", []),
                    "removed_relations": ["card1"] if name == "no_card1_gate" else []})
        study.register(name, "gate", study.neural_predictor(model, net_cfg, make_view, graph=graph), profile,
                       training_cohort="union" if uses_risk else "B")
    rows = {"val": study.val}
    if cfg["evaluation"]["test"]:
        rows["test"] = _target_rows(dataset, "test", cfg)
    for split, indices in rows.items():
        np.savez_compressed(study.output/f"{split}_relation_context.npz", ids=dataset.ids[indices],
                            counts=history[indices, 0::5].astype(np.int32), new=relation[indices, :, 3].astype(bool),
                            missing=dataset.missing_count[indices], related_missing=relation[indices, :, 4].astype(bool),
                            relation_names=np.asarray([name for name, _, _ in study.graph.relations]))
