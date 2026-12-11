"""Chronological two-stage and alternating GBDT–GNN experiments."""
import functools
import time
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from .artifacts import PeakMemory, json_write
from .boosting import boost_input
from .config import merge
from .data import prepare
from .graph import TransactionGraph, history_features
from .metrics import calibrated_probabilities, calibration_errors, evaluate, evaluate_operating_points, fit_calibration, paired_block_bootstrap, precision_operating_points, ranking, validation_threshold
from .training import _batches, _fit_torch, _infer_torch, _target_rows, _write_predictions, stage_features, validation_window_rows


def logits(probability):
    return logit(np.clip(probability, 1e-6, 1-1e-6))


def chronological_view(dataset, start, stop):
    if not 0 <= start < stop <= dataset.train_end:
        raise ValueError("A hybrid training stage must be inside the outer train split")
    if stop < dataset.train_end and dataset.times[stop-1] >= dataset.times[stop]:
        raise ValueError("Stage boundary cuts through a tied timestamp")
    if start and dataset.times[start-1] >= dataset.times[start]:
        raise ValueError("Stage boundary cuts through a tied timestamp")
    return replace(dataset, manifest={**dataset.manifest, "splits": {
        **dataset.manifest["splits"], "train": [start, stop],
    }})


def prepare_stages(config):
    """Fit the first-stage views on A and the second-stage views on outer train."""
    prefix, prefix_profile = prepare(config)
    if config["hybrid"].get("stage_b_fit", "outer_train") == "stage_a":
        return prefix, prefix, {"stage_a": prefix_profile, "stage_b": prefix_profile}
    stage_b_config = merge(config, {"data": {"preprocessing": {"fit_train_fraction": 1.0}}})
    outer, outer_profile = prepare(stage_b_config)
    return prefix, outer, {"stage_a": prefix_profile, "stage_b": outer_profile}


def feature_view(dataset, extra=None, leaves=None, offset=None, raw=True, leaves_per_tree=31):
    """Match encoders to the observable input channels and use fixed leaf vocabularies."""
    numeric = dataset.numeric if raw else np.zeros((len(dataset.ids), 0), dtype=np.float32)
    category = dataset.category if raw else np.zeros((len(dataset.ids), 0), dtype=np.int32)
    mappings = dict(dataset.manifest["category_maps"]) if raw else {}
    if extra is not None:
        numeric = np.concatenate((numeric, extra), axis=1)
    if not numeric.shape[1]:
        # A graph-only network starts with the transaction bias and category-node features.
        numeric = np.zeros((len(dataset.ids), 1), dtype=np.float32)
    if leaves is not None:
        category = np.concatenate((category, leaves), axis=1)
        mappings.update({f"tree_{i}": list(range(leaves_per_tree)) for i in range(leaves.shape[1])})
    return replace(dataset, numeric=numeric, category=category, logit_offset=offset,
                   manifest={**dataset.manifest, "category_maps": mappings})


def frozen_inputs(booster, dataset, first_unseen, end, threads, leaf_trees):
    """Mask every upstream training row, including historical neighbors in the graph."""
    z = np.zeros(len(dataset.ids), dtype=np.float32)
    known = np.zeros(len(dataset.ids), dtype=np.float32)
    known[first_unseen:end] = 1
    leaves = np.zeros((len(dataset.ids), min(leaf_trees, booster.current_iteration())), dtype=np.int32)
    for ids in _batches(np.arange(first_unseen, end), 8192):
        x = boost_input(dataset, None, ids, "lightgbm")
        z[ids] = booster.predict(x, raw_score=True, num_threads=threads)
        if leaves.shape[1]:
            leaf = booster.predict(x, pred_leaf=True, num_iteration=leaves.shape[1], num_threads=threads)
            leaves[ids] = np.asarray(leaf).reshape(len(ids), -1) + 2
    return np.column_stack((z, known)), leaves


def anti_gradient(labels, final_logits, positive_weight):
    return np.where(labels == 1, positive_weight, 1.) * (labels - expit(final_logits))


def ensemble_curve(labels, base, graph, alphas, space):
    return [{"alpha_boost": float(a), "average_precision": ranking(labels, combine_scores(base, graph, a, space))["average_precision"]}
            for a in alphas]


def combine(left, right, alpha, space):
    if space == "logit":
        return expit(alpha*logits(left)+(1-alpha)*logits(right))
    return alpha*left+(1-alpha)*right


def combine_scores(left, right, alpha, space):
    if alpha == 0:
        return right
    if alpha == 1:
        return left
    if space == "logit":
        return alpha*left+(1-alpha)*right
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    a, b = np.log(alpha), np.log1p(-alpha)
    def log_mass(x, y):
        return np.logaddexp(a-np.logaddexp(0, -x), b-np.logaddexp(0, -y))
    return log_mass(left, right)-log_mass(-left, -right)


def _fit_lightgbm(values, labels, config, categorical=(), regression=False, rounds=None):
    from lightgbm import LGBMClassifier, LGBMRegressor

    estimator = LGBMRegressor if regression else LGBMClassifier
    settings = dict(config["hybrid"]["tree"])
    if rounds is not None:
        settings["n_estimators"] = rounds
    model = estimator(
        **settings, verbosity=-1, n_jobs=config["threads"], random_state=config["seed"],
        deterministic=True, force_col_wise=True, subsample_freq=1,
    )
    model.fit(values, labels, categorical_feature=list(categorical))
    return model.booster_


def _timed(function, *args, **kwargs):
    tick = time.perf_counter()
    result = function(*args, **kwargs)
    return result, time.perf_counter()-tick


def _categorical_indices(dataset):
    n = dataset.numeric.shape[1]
    return range(n, n+dataset.category.shape[1])


class HybridStudy:
    def __init__(self, dataset, config, output, upstream=None):
        if config["protocol"] != "temporal" or config["data"]["preprocessing"]["fit_scope"] != "train":
            raise ValueError("Hybrid fitting requires the prospective temporal protocol")
        self.dataset, self.config, self.output = dataset, config, Path(output)
        self.upstream = dataset if upstream is None else upstream
        if (self.upstream.manifest["sha256"] != dataset.manifest["sha256"]
                or self.upstream.manifest["splits"] != dataset.manifest["splits"]
                or not np.array_equal(self.upstream.ids, dataset.ids)):
            raise ValueError("Both stages must represent the same ordered transactions and time splits")
        self.cut = self.upstream.manifest["fit_end"]
        if not 0 < self.cut < dataset.train_end:
            raise ValueError("Configure a nonempty first-stage training prefix and holdout")
        self.threads = config["threads"]
        self.val = dataset.rows("val", config["evaluation"].get("max_targets"))
        self.labels = dataset.labels[self.val]
        self.a = chronological_view(self.upstream, 0, self.cut)
        self.b = chronological_view(dataset, self.cut, dataset.train_end)
        self.graph, self.graph_s = _timed(TransactionGraph, dataset, config)
        self.a_graph = self.graph.with_fit_end(self.cut)
        self.a_rows = self.a.rows("train", config["train"].get("max_targets"))
        self.b_rows = self.b.rows("train", config["train"].get("max_targets"))
        self.union_rows = np.concatenate((self.a_rows, self.b_rows))
        self.results = {}
        self.predictors = {}
        self.memory = {}

    def raw(self, rows, history=None):
        return boost_input(self.dataset, history, rows, "lightgbm")

    def upstream_raw(self, rows):
        return boost_input(self.upstream, None, rows, "lightgbm")

    def fit_tree(self, name, matrix, training, category=(), upstream_s=0.):
        x, input_s = _timed(matrix, training)
        booster, seconds = _timed(_fit_lightgbm, x, self.dataset.labels[training], self.config, category)
        joblib.dump(booster, self.output / f"{name}.pkl", compress=3)
        tree_info = booster.dump_model()["tree_info"]
        cost = {
            "tree_train_s": seconds, "train_feature_s": input_s, "upstream_train_s": upstream_s,
            "total_train_s": seconds + input_s + upstream_s, "trees": len(tree_info),
            "leaves": sum(tree["num_leaves"] for tree in tree_info),
        }
        return booster, cost

    def tree_predictor(self, booster, matrix):
        def predict(rows):
            x, input_s = _timed(matrix, rows)
            p, forward = _timed(booster.predict, x, raw_score=True, num_threads=self.threads)
            return p, {"tree_forward_s": forward, "input_s": input_s}
        return predict

    def fit_neural(self, name, view, model=None, model_overrides=None, fixed=False, epochs=None,
                   graph=None, train_rows=None, train_overrides=None):
        patch = {"train": {**(train_overrides or {}), "fixed_epochs": fixed}}
        if model_overrides:
            patch["model"] = model_overrides
        if epochs is not None:
            patch["train"]["epochs"] = epochs
        cfg = merge(self.config, patch)
        torch.manual_seed(cfg["seed"])
        device = cfg["resolved_device"]
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        memory = PeakMemory(gpu=device == "cuda")
        with memory:
            store, upload = stage_features(view, cfg)
            fitted, history, best, profile = _fit_torch(
                view, self.graph if graph is None else graph, cfg, self.output / f"{name}.pt", store,
                model=model, train_rows=train_rows,
            )
        peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
        json_write(self.output/f"{name}_history.json", history)
        fitted.to("cpu")
        return fitted, cfg, {
            **profile, "neural_train_s": profile["training_s"], "feature_upload_s": upload,
            "total_train_s": profile["fit_wall_s"] + upload, "best_epoch": best,
            "peak_rss_bytes": memory.rss, "peak_gpu_allocated_bytes": peak,
        }

    def neural_predictor(self, model, cfg, build, representation=None, graph=None, output_logits=True):
        graph = self.graph if graph is None else graph

        def predict(rows):
            model.to(cfg["resolved_device"])
            view, prep = _timed(build)
            store, upload = stage_features(view, cfg)
            scores, timing = _infer_torch(
                model, view, graph, cfg, rows, store, warmup=True, representation=representation,
                output_logits=output_logits,
            )
            model.to("cpu")
            return scores, {**timing, "prepare_model_input_s": prep, "feature_upload_s": upload,
                            "incremental_inference_s": timing["total_s"]}
        return predict

    def _evaluate(self, rows, predict, reference=None):
        (scores, timing), seconds = _timed(predict, rows)
        timing = {**timing, "pipeline_wall_s": seconds, "wall_throughput_per_s": len(rows)/seconds}
        y = self.dataset.labels[rows]
        targets = self.config["evaluation"]["target_precision"]
        if reference is None:
            fraction = self.config["evaluation"].get("validation_calibration_fraction")
            stop = len(rows)
            if fraction is not None:
                calibration_rows = validation_window_rows(self.dataset, upper=fraction)
                stop = np.searchsorted(rows, calibration_rows[-1], side="right")
                if not stop:
                    raise ValueError("The scored validation set has no observations for calibration")
            threshold = validation_threshold(y[:stop], scores[:stop])
            points = precision_operating_points(y[:stop], scores[:stop], targets)
            calibration = fit_calibration(y[:stop], scores[:stop])
        else:
            threshold, points = reference["threshold"], reference["operating_thresholds"]
            calibration = reference["calibration"]
        metrics = evaluate(y, scores, threshold, self.config["evaluation"]["top_k"],
                           calibrated_probabilities(scores, calibration), self.dataset.ids[rows])
        return scores, {
            "n": len(rows), "quality": metrics, "threshold": threshold, "operating_thresholds": points,
            "calibration": calibration,
            "recall_at_validation_precision": evaluate_operating_points(y, scores, points), "inference": timing,
        }

    def register(self, name, group, predict, training, training_cohort=None):
        if training_cohort is None:
            training_cohort = {"upstream_control": "A", "tabular": "B", "neural": "B"}.get(group, "union")
            if name.startswith("blend_"):
                training_cohort = "A"
        scores, val = self._evaluate(self.val, predict)
        self.results[name] = {"group": group, "training": training, "training_cohort": training_cohort, "val": val}
        self.predictors[name] = predict
        _write_predictions(self.output/f"{name}_val_predictions.csv.gz", self.dataset, self.val, scores,
                           calibrated_probabilities(scores, val["calibration"]))
        json_write(self.output/"completed_models.json", self.results)
        print(f"{name}: validation AP={val['quality']['average_precision']:.6f}", flush=True)
        return scores

    def run(self):
        ds = self.dataset
        cfg = self.config
        if cfg["hybrid"].get("relation_study", False):
            from .relation_study import run_relation_study

            run_relation_study(self)
            if cfg["evaluation"]["test"]:
                self.finalize()
            return self.results
        history, history_s = _timed(history_features, ds, self.graph)
        if cfg["hybrid"].get("exact_budget", False):
            self.matched_controls(history, history_s)
            if cfg["evaluation"]["test"]:
                self.finalize()
            return self.results
        category = _categorical_indices(ds)
        # Common upstream models only use the early block A. Fixed neural epochs avoid selecting on B.
        a_tree, a_tree_cost = self.fit_tree("boost_A", self.upstream_raw, self.a_rows, _categorical_indices(self.upstream))
        pa = self.tree_predictor(a_tree, self.upstream_raw)
        b_val = self.register("boost_A", "upstream_control", pa, a_tree_cost)
        a_net, a_cfg, a_cost = self.fit_neural("gnn_A", self.a, fixed=True, graph=self.a_graph)
        a_build = lambda: ds
        pg = self.neural_predictor(a_net, a_cfg, self.upstream_view, graph=self.a_graph)
        g_val = self.register("gnn_A", "upstream_control", pg, a_cost)
        a_pair_cost = a_tree_cost["total_train_s"] + a_cost["total_train_s"]
        for name, matrix in (("boost_B", self.raw),
                             ("history_boost_B", functools.partial(self.raw, history=history))):
            tree, cost = self.fit_tree(name, matrix, self.b_rows, category)
            cost["historical_features_s"] = history_s if name.startswith("history") else 0.
            self.register(name, "tabular", self.tree_predictor(tree, matrix), cost)
        if cfg["hybrid"].get("neural_controls", True):
            for name, overrides in (("gnn_B", {}),
                                    ("mlp_B", {"name": "mlp"}),
                                    ("mlp_embeddings_B", {"name": "mlp_embeddings"}),
                                    ("root_only_B", {"sampling": {"fanout": [0]*cfg["model"]["layers"]}})):
                model, variant, cost = self.fit_neural(name, self.b, model_overrides=overrides)
                self.register(name, "neural", self.neural_predictor(model, variant, a_build), cost)
        self.ensembles(pa, pg, b_val, g_val, a_pair_cost)
        self.reverse(a_net, a_cfg, a_cost, history)
        if cfg["hybrid"].get("reverse_mlp", False):
            self.reverse_mlp()
        self.forward(a_tree, a_tree_cost)
        if cfg["hybrid"].get("cascade", True):
            from .research_analysis import analyze_pair, cascade
            analyze_pair(self, b_val, g_val, history)
            json_write(self.output/"cascade.json", cascade(self, pa, pg, b_val, g_val, history))
        if cfg["evaluation"]["test"]:
            self.finalize()
        return self.results

    def upstream_view(self):
        return self.upstream

    def matched_controls(self, history, history_s):
        cfg = self.config
        historical = functools.partial(self.raw, history=history)
        for name, matrix, rows, aggregation in (
            ("boost_B", self.raw, self.b_rows, 0.0),
            ("boost_union", self.raw, self.union_rows, 0.0),
            ("history_boost_union", historical, self.union_rows, history_s),
        ):
            tree, cost = self.fit_tree(name, matrix, rows, _categorical_indices(self.dataset))
            cost.update(training_labels=len(rows), historical_features_s=aggregation)
            cost["total_train_s"] += aggregation
            self.register(name, "tabular", self.tree_predictor(tree, matrix), cost,
                          training_cohort="B" if name == "boost_B" else "union")
        model, variant, cost = self.fit_neural("mlp_union", self.dataset, model_overrides={"name": "mlp"},
                                              train_rows=self.union_rows)
        self.register("mlp_union", "neural", self.neural_predictor(model, variant, lambda: self.dataset),
                      {**cost, "training_labels": len(self.union_rows)}, training_cohort="union")
        layers = cfg["model"]["layers"]
        for name, overrides, representation in (
            ("raw_mlp_embeddings", {"name": "mlp"}, 0),
            ("raw_embeddings", {}, layers),
            ("raw_root_only_embeddings", {"sampling": {"fanout": [0]*layers}}, layers),
        ):
            self.reverse_control(name, overrides, representation)

    def ensembles(self, pa, pg, b_val, g_val, a_pair_cost):
        cfg = self.config
        curves = {}
        for space in ("probability", "logit"):
            curve = ensemble_curve(self.labels, b_val, g_val, cfg["hybrid"]["alphas"], space)
            winner = max(curve, key=lambda row: (row["average_precision"], row["alpha_boost"]))
            alpha = winner["alpha_boost"]
            curves[space] = curve

            def predict(rows, alpha=alpha, space=space):
                left, btime = _timed(pa, rows)
                right, gtime = _timed(pg, rows)
                return combine_scores(left[0], right[0], alpha, space), {"boost_s": btime, "gnn_s": gtime}
            self.register(f"blend_{space}", "ensemble", predict, {"alpha_boost": alpha, "total_train_s": a_pair_cost})
        json_write(self.output/"ensemble_curves.json", curves)

        def stack_input(rows):
            return np.column_stack((pa(rows)[0], pg(rows)[0]))

        if not cfg["hybrid"].get("stacking", True):
            return
        x, extraction = _timed(stack_input, self.b_rows)
        y = self.dataset.labels[self.b_rows]
        models = {
            "stack_lr": LogisticRegression(max_iter=200, random_state=cfg["seed"]),
            "stack_mlp": MLPClassifier(hidden_layer_sizes=(16,), early_stopping=False, max_iter=40, random_state=cfg["seed"]),
        }
        for name, meta in models.items():
            _, seconds = _timed(meta.fit, x, y)
            joblib.dump(meta, self.output/f"{name}.pkl")
            self.register(name, "ensemble", self.tree_predictor_meta(meta, stack_input), {
                "meta_train_s": seconds, "stage_b_extraction_s": extraction,
                "total_train_s": a_pair_cost+seconds+extraction,
            })
        meta, seconds = _timed(_fit_lightgbm, x, y, cfg, rounds=50)
        joblib.dump(meta, self.output/"stack_tree.pkl")
        self.register("stack_tree", "ensemble", self.tree_predictor(meta, stack_input), {
            "meta_train_s": seconds, "stage_b_extraction_s": extraction, "total_train_s": a_pair_cost+seconds+extraction,
        })

    @staticmethod
    def tree_predictor_meta(model, matrix):
        def raw(values):
            if isinstance(model, LogisticRegression):
                return model.decision_function(values)
            hidden = np.maximum(values @ model.coefs_[0] + model.intercepts_[0], 0)
            return (hidden @ model.coefs_[1] + model.intercepts_[1]).ravel()

        def predict(rows):
            x, input_s = _timed(matrix, rows)
            values, forward = _timed(raw, x)
            return values, {"input_s": input_s, "meta_forward_s": forward}
        return predict

    def reverse(self, net, net_cfg, net_cost, history):
        ds = self.dataset
        audit = self.config["hybrid"]
        last = net_cfg["model"]["layers"]
        for layer in audit.get("embedding_layers", [last]):
            encoder = self.neural_predictor(net, net_cfg, self.upstream_view, representation=layer, graph=self.a_graph)
            holdout, extraction = _timed(encoder, self.b_rows)
            for spec in audit["reverse_variants"]:
                name = spec if layer == last else f"{spec}_layer{layer}"

                def compose(rows, features, spec=spec):
                    width = self.config["hybrid"].get("embedding_width") or features.shape[1]-1
                    state = features[:, 1:width+1]
                    score = features[:, :1]
                    if spec == "embeddings_only":
                        return state
                    if spec == "raw_gnn_score":
                        return np.column_stack((self.raw(rows), score))
                    if spec == "raw_embeddings_score":
                        return np.column_stack((self.raw(rows), state, score))
                    x = self.raw(rows, history if spec == "history_embeddings" else None)
                    return np.column_stack((x, state))

                def matrix(rows, compose=compose, encoder=encoder):
                    features = encoder(rows)[0]
                    return compose(rows, features)

                category = () if spec == "embeddings_only" else _categorical_indices(ds)
                booster, cost = self.fit_tree(
                    name, lambda rows: compose(rows, holdout[0]), self.b_rows, category,
                    upstream_s=net_cost["total_train_s"]+extraction,
                )
                cost["embedding_extraction_train_s"] = extraction
                self.register(name, "hybrid", self.tree_predictor(booster, matrix), cost)

    def reverse_mlp(self):
        self.reverse_control("raw_mlp_embeddings", {"name": "mlp"}, 0, "mlp_A")

    def reverse_control(self, name, overrides, representation, upstream_name=None, history=None, history_s=0.,
                        train_rows=None, upstream=None):
        upstream = self.upstream if upstream is None else upstream
        view = chronological_view(upstream, 0, self.cut)
        model, config, neural = self.fit_neural(upstream_name or f"{name}_A", view, model_overrides=overrides,
                                               fixed=True, graph=self.a_graph, train_rows=train_rows)
        predictor = self.neural_predictor(model, config, lambda: upstream, representation=representation,
                                          graph=self.a_graph)
        holdout, seconds = _timed(predictor, self.b_rows)

        def compose(rows, representation):
            return np.column_stack((self.raw(rows, history), representation[:, 1:]))

        booster, cost = self.fit_tree(name, lambda rows: compose(rows, holdout[0]), self.b_rows,
                                      _categorical_indices(self.dataset), upstream_s=neural["total_train_s"]+seconds+history_s)
        cost.update(embedding_extraction_train_s=seconds, neural_train_s=neural["neural_train_s"],
                    history_feature_s=history_s, parameters=neural["parameters"],
                    trainable_parameters=neural["trainable_parameters"], training_labels=len(self.union_rows),
                    peak_gpu_allocated_bytes=neural["peak_gpu_allocated_bytes"], peak_rss_bytes=neural["peak_rss_bytes"])
        def inference(rows):
            (features, embedding_timing), embedding_s = _timed(predictor, rows)
            score, tree_timing = self.tree_predictor(booster, lambda idx: compose(idx, features))(rows)
            return score, {**tree_timing, "embedding_extraction_s": embedding_s,
                           "sampling": embedding_timing.get("sampling")}

        self.register(name, "hybrid", inference, cost)

    def forward(self, booster, upstream):
        cfg, ds = self.config, self.dataset
        stop = len(ds.ids) if cfg["evaluation"]["test"] else ds.manifest["splits"]["val"][1]
        (extra, leaves), extraction = _timed(
            frozen_inputs, booster, self.upstream, self.cut, stop, self.threads, cfg["hybrid"]["leaf_trees"],
        )
        varieties = {
            "gnn_score_only": {"extra": extra, "raw": False},
            "gnn_raw_score": {"extra": extra},
            "mlp_raw_score": {"extra": extra},
            "gnn_leaves": {"leaves": leaves, "raw": False},
            "mlp_leaves": {"leaves": leaves, "raw": False},
            "residual_graph_only": {"offset": extra[:, 0], "raw": False},
            "residual_gnn": {"offset": extra[:, 0]},
            "residual_with_score": {"offset": extra[:, 0], "extra": extra},
            "residual_mlp": {"offset": extra[:, 0]},
            "residual_compact": {"offset": extra[:, 0]},
        }
        for name in cfg["hybrid"]["forward_variants"]:
            options = varieties[name]
            changes = {"name": "mlp"} if "mlp" in name else {}
            if name == "residual_compact":
                changes = {"hidden": 32, "sampling": {"fanout": [4]*cfg["model"]["layers"]}}
            build = functools.partial(feature_view, ds, **options, leaves_per_tree=cfg["hybrid"]["tree"].get("num_leaves", 31))
            model, variant, cost = self.fit_neural(name, chronological_view(build(), self.cut, ds.train_end),
                                                  model_overrides=changes)
            cost.update({"upstream_train_s": upstream["total_train_s"], "snapshot_features_s": extraction,
                         "feature_snapshot_scope": "B through evaluation", "online_tree_cost_included": False})
            cost["total_train_s"] += upstream["total_train_s"]+extraction
            self.register(name, "hybrid", self.neural_predictor(model, variant, build), cost)
        if cfg["hybrid"]["cycles"]:
            self.alternate(extra[:, 0], stop, upstream, extraction)

    def alternate(self, initial, stop, upstream, snapshot_s=0.0):
        cfg, ds = self.config, self.dataset
        updated = initial.copy()
        model = None
        trees, cycles = [], []
        bound = cfg["hybrid"].get("cycle_clip")
        if bound is not None and bound <= 0:
            raise ValueError("Cycle clipping amplitude must be positive")

        def replay_phase(network, net_cfg):
            predictor = self.neural_predictor(network, net_cfg, lambda: replace(
                ds, logit_offset=updated, residual_clip=bound,
            ))
            scores, _ = predictor(self.val)
            return {**ranking(self.labels, scores), **calibration_errors(self.labels, expit(scores.astype(np.float64)))}

        base = updated[self.val].astype(np.float64)
        baseline = {**ranking(self.labels, base), **calibration_errors(self.labels, expit(base))}
        for cycle in range(cfg["hybrid"]["cycles"]):
            view = replace(self.b, logit_offset=updated, residual_clip=bound)
            model, variant, profile = self.fit_neural(
                f"alternate_cycle_{cycle+1}", view, model=model, fixed=True, epochs=1,
            )
            neural = self.neural_predictor(model, variant, lambda: replace(ds, residual_clip=bound), output_logits=True)
            (b_correction, _), neural_s = _timed(neural, self.b_rows)
            y = ds.labels[self.b_rows]
            target = anti_gradient(y, updated[self.b_rows] + b_correction, profile["positive_weight"])
            after_gnn = replay_phase(model, variant)
            x, input_s = _timed(self.raw, self.b_rows)
            tree, tree_s = _timed(
                _fit_lightgbm, x, target, cfg, _categorical_indices(ds),
                regression=True, rounds=cfg["hybrid"]["cycle_trees"],
            )
            trees.append(tree)
            tick = time.perf_counter()
            for ids in _batches(np.arange(self.cut, stop), 8192):
                updated[ids] += cfg["hybrid"]["cycle_step"]*tree.predict(self.raw(ids), num_threads=self.threads)
                if bound is not None:
                    updated[ids] = initial[ids] + np.clip(updated[ids]-initial[ids], -bound, bound)
            update_s = time.perf_counter()-tick
            diagnostics = {str(label): np.quantile(np.abs(target[y == label]), [.5, .95, .99, 1.]).tolist()
                           for label in (0, 1)}
            cycles.append({"cycle": cycle+1, **profile, "b_graph_forward_s": neural_s, "tree_input_s": input_s,
                           "tree_train_s": tree_s, "update_snapshot_s": update_s,
                           "antigradient_abs_quantiles_50_95_99_100": diagnostics,
                           "validation_after_gnn": after_gnn, "validation_after_tree": replay_phase(model, variant),
                           "mean_abs_antigradient": float(np.abs(target).mean())})
        joblib.dump(trees, self.output/"alternate_residual_trees.pkl")
        json_write(self.output/"alternate_cycles.json", cycles)
        json_write(self.output/"alternating_validation_base.json", baseline)
        total = upstream["total_train_s"] + snapshot_s + sum(
            c["total_train_s"] + c["tree_train_s"] + c["tree_input_s"] + c["update_snapshot_s"] + c["b_graph_forward_s"]
            for c in cycles
        )
        self.register("alternating_residual", "alternating",
                      self.neural_predictor(model, variant, lambda: replace(ds, logit_offset=updated, residual_clip=bound)),
                      {"total_train_s": total, "cycles": len(cycles), "trees_added": sum(t.num_trees() for t in trees),
                       "snapshot_features_s": snapshot_s, "online_tree_cost_included": False})

    def finalize(self):
        evaluation = self.config["evaluation"]
        locked = list(evaluation.get("fixed_finalists", []))
        if locked:
            if len(set(locked)) != len(locked) or any(name not in self.results for name in locked):
                raise ValueError("Fixed finalists must be distinct completed models")
        else:
            for group in evaluation["test_groups"]:
                possible = [name for name, row in self.results.items() if row["group"] == group]
                if possible:
                    locked.append(max(possible, key=lambda name: self.results[name]["val"]["quality"]["average_precision"]))
        json_write(self.output/"locked_selection.json", {"criterion": "fixed list" if evaluation.get("fixed_finalists") else "validation average precision", "models": locked})
        ds = self.dataset
        test = _target_rows(ds, "test", self.config)
        scores = {}
        for name in locked:
            pred, self.results[name]["test"] = self._evaluate(test, self.predictors[name], self.results[name]["val"])
            scores[name] = pred
            _write_predictions(self.output/f"{name}_test_predictions.csv.gz", ds, test, pred,
                               calibrated_probabilities(pred, self.results[name]["val"]["calibration"]))
        reference = evaluation.get("bootstrap_reference") or next(
            (name for name in locked if self.results[name]["group"] == "tabular"), None)
        if reference and evaluation["bootstrap_repeats"]:
            intervals = {
                name: paired_block_bootstrap(ds.labels[test], pred, scores[reference], ds.times[test],
                                             repeats=self.config["evaluation"]["bootstrap_repeats"], seed=self.config["seed"])
                for name, pred in scores.items() if name != reference
            }
            json_write(self.output/"test_bootstrap.json", {"reference": reference, "comparisons": intervals})
