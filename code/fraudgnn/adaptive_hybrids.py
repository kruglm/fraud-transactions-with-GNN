"""Chronological CatBoost offsets, independent ensembles and graph cascades."""
from collections import OrderedDict
from dataclasses import replace
import hashlib
import re
import time

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
import torch

from .artifacts import PeakMemory, json_write
from .boosting import boost_input, fit_booster
from .config import merge
from .data import prepare, prefix_boundary
from .graph import _mix
from .hybrids import _categorical_indices, _timed, combine_scores
from .models import build_neural
from .training import _infer_boost, checkpoint_validation_rows


def _check_cohorts(study, development_rows):
    a, b, union = study.a_rows, study.b_rows, study.union_rows
    dataset = study.dataset
    if (not len(a) or not len(b) or np.any(np.diff(a) <= 0) or np.any(np.diff(b) <= 0)
            or a[0] < 0 or a[-1] >= study.cut or b[0] < study.cut or b[-1] >= dataset.train_end
            or not np.array_equal(union, np.r_[a, b])):
        raise ValueError("Expected exact, distinct chronological A, B and A+B training cohorts")
    if dataset.times[a[-1]] >= dataset.times[b[0]]:
        raise ValueError("A and B must separate timestamp ties")
    checkpoint = checkpoint_validation_rows(dataset, study.config)
    if checkpoint is None:
        raise ValueError("Hybrid correction requires explicit checkpoint validation rows")
    dev = checkpoint if development_rows is None else np.asarray(development_rows)
    start, stop = dataset.manifest["splits"]["val"]
    if (dev.ndim != 1 or not np.issubdtype(dev.dtype, np.integer) or not len(dev)
            or np.any(np.diff(dev) <= 0) or dev[0] < start or dev[-1] >= stop):
        raise ValueError("Development rows must be nonempty chronological validation IDs")
    if development_rows is not None and dataset.times[dev[0]] <= dataset.times[checkpoint[-1]]:
        raise ValueError("Explicit hybrid development rows must follow the checkpoint cohort without time ties")
    for label, rows in (("A", a), ("B", b), ("development", dev)):
        if not np.array_equal(np.unique(dataset.labels[rows]), [0, 1]):
            raise ValueError(f"{label} needs both observed classes")
    return dev, checkpoint


def _sha_ids(dataset, rows):
    return hashlib.sha256(np.asarray(dataset.ids[rows], dtype="<i8").tobytes()).hexdigest()


class SharedScores:
    """Keep a small cache keyed by the exact ordered prediction cohort."""

    def __init__(self, predict, max_cohorts=6):
        self.predict = predict
        self.max_cohorts = max_cohorts
        self.cache = OrderedDict()

    def __call__(self, rows):
        key = np.asarray(rows, dtype="<i8").tobytes()
        hit = key in self.cache
        if hit:
            self.cache.move_to_end(key)
        else:
            (scores, timing), seconds = _timed(self.predict, rows)
            self.cache[key] = (scores, {**timing, "standalone_estimate_s": timing.get("standalone_estimate_s", seconds)})
            if len(self.cache) > self.max_cohorts:
                self.cache.popitem(last=False)
        scores, timing = self.cache[key]
        return scores, {**timing, "shared_cache_hit": hit}


def _component_time(profile, actual):
    return profile.get("standalone_estimate_s", actual)


def _composite_timing(base, base_wall, graph, graph_wall, other_wall=0.):
    return {
        "boost_pipeline_s": _component_time(base, base_wall),
        "graph_pipeline_s": _component_time(graph, graph_wall),
        "graph_sampling_s": graph.get("sampling_s", 0.),
        "graph_forward_s": graph.get("forward_s"),
        "graph_sampling": graph.get("sampling"),
        "boost_shared_cache_hit": base.get("shared_cache_hit", False),
        "graph_shared_cache_hit": graph.get("shared_cache_hit", False),
        "combination_s": other_wall,
        "standalone_estimate_s": _component_time(base, base_wall) + _component_time(graph, graph_wall) + other_wall,
    }


def _grid(values, *, lower, upper=None):
    choices = tuple(float(value) for value in values)
    if (not choices or len(set(choices)) != len(choices)
            or not np.isfinite(choices).all()
            or any(value < lower or (upper is not None and value > upper) for value in choices)):
        raise ValueError("Expected a nonempty grid of distinct finite values in bounds")
    return choices


def _best_curve(values, evaluate, prefer_larger=False):
    curve = [{"coefficient": value, "average_precision": float(evaluate(value))} for value in values]
    direction = 1 if prefer_larger else -1
    return max(curve, key=lambda row: (row["average_precision"], direction * row["coefficient"])), curve


def _standardize_history(base, history, training):
    selected = history[training]
    center = selected.mean(axis=0)
    scale = np.maximum(selected.std(axis=0), 1e-4)
    return replace(base, extra_numeric=history, extra_scale=(center, scale)), center, scale


def _gate_matrix(base, rows, features):
    logits = np.asarray(base, dtype=np.float64)
    uncertainty = 1 - np.abs(2 * expit(logits) - 1)
    inputs = np.column_stack((logits, uncertainty) if features is None else (logits, uncertainty, features[rows]))
    if not np.isfinite(inputs).all():
        raise ValueError("Adaptive gate features must be finite")
    return inputs


def _fit_gate(inputs, labels, base, correction, penalty):
    center = inputs.mean(axis=0)
    scale = np.maximum(inputs.std(axis=0), 1e-8)
    x = np.column_stack((np.ones(len(inputs)), (inputs - center) / scale))

    def objective(weights):
        gate = expit(x @ weights)
        scores = base + gate * correction
        criterion = np.logaddexp(0, scores) - labels * scores
        loss = criterion.mean() + 0.5 * penalty * (weights[1:] @ weights[1:])
        derivative = (expit(scores) - labels) * correction * gate * (1 - gate)
        gradient = (x.T @ derivative) / len(x)
        gradient[1:] += penalty * weights[1:]
        return loss, gradient

    initial = np.zeros(x.shape[1])
    solution = minimize(objective, initial, jac=True, method="L-BFGS-B", options={"maxiter": 100})
    if not np.isfinite(solution.fun) or not np.isfinite(solution.x).all() or solution.fun > objective(initial)[0]:
        raise ValueError("Adaptive gate fitting failed to retain a finite solution no worse than its initialization")

    def apply(base_scores, rows, features):
        values = (_gate_matrix(base_scores, rows, features) - center) / scale
        return expit(values @ solution.x[1:] + solution.x[0])

    return apply, {
        "intercept": float(solution.x[0]), "coefficients": solution.x[1:].tolist(), "center": center.tolist(),
        "scale": scale.tolist(), "objective": float(solution.fun), "iterations": int(solution.nit),
        "optimizer_converged": bool(solution.success), "l2": penalty,
    }


def _cascade_threshold(gate, budget):
    count = int(np.ceil(len(gate) * budget))
    pivot = len(gate) - count
    score = np.partition(gate, pivot)[pivot]
    above = np.count_nonzero(gate > score)
    tied = np.count_nonzero(gate == score)
    return float(score), (count - above) / tied


def _cascade_indices(ids, gate, budget, seed, threshold=None):
    """Decide per transaction using a development threshold or a fixed random rate."""
    if budget == 1:
        return np.arange(len(ids))
    draws = (_mix(ids, seed) >> np.uint64(11)).astype(np.float64) / 2**53
    if threshold is None:
        return np.flatnonzero(draws < budget)
    score, tie_probability = threshold
    return np.flatnonzero((gate > score) | ((gate == score) & (draws < tie_probability)))


class AdaptiveHybrids:
    def __init__(self, study, graph_variants, history, development_rows, gate_features, independent, settings):
        self.study = study
        self.dataset = study.dataset
        self.config = study.config
        self.variants = graph_variants
        self.history = history
        self.independent = independent
        self.settings = settings
        self.dev, self.checkpoint = _check_cohorts(study, development_rows)
        self.labels = self.dataset.labels[self.dev]
        if any(not isinstance(label, str) or not re.fullmatch(r"[a-z0-9_]+", label)
               or label in {"mlp", "history"} or label.endswith("_w05") for label in graph_variants):
            raise ValueError("Graph variants need distinct non-reserved lowercase alphanumeric labels")
        for matrix in (history, gate_features[0] if isinstance(gate_features, tuple) else gate_features):
            if matrix is not None and (matrix.ndim != 2 or len(matrix) != len(self.dataset.ids)):
                raise ValueError("History and gate features must align with the entire ordered dataset")
        if isinstance(gate_features, tuple):
            self.gate_features, names = gate_features
            if len(names) != self.gate_features.shape[1]:
                raise ValueError("Expected a name for each gate feature")
        else:
            self.gate_features = gate_features
            names = [] if gate_features is None else [f"history_{i}" for i in range(gate_features.shape[1])]
        self.gate_names = ["catboost_logit", "catboost_uncertainty", *names]
        self.clip = float(settings.get("residual_clip", 4.))
        self.penalty = float(settings.get("residual_penalty", 0.01))
        if not np.isfinite([self.clip, self.penalty]).all() or self.clip <= 0 or self.penalty < 0:
            raise ValueError("Residual clipping must be positive and its penalty nonnegative")
        self.lambdas = _grid(settings.get("lambdas", (0, 0.125, 0.25, 0.5, 0.75, 1, 1.5)), lower=0.)
        if 0 not in self.lambdas:
            raise ValueError("The residual grid must include zero")
        self.moderate_for = set(settings.get("moderate_for", ("rare",) if "rare" in graph_variants else ()))
        self.gate_variant = settings.get("gate_variant")
        if self.moderate_for - graph_variants.keys() or (self.gate_variant is not None and self.gate_variant not in graph_variants):
            raise ValueError("Requested residual weights and gate must refer to defined graph variants")
        if settings.get("cascade") and self.gate_variant is None:
            raise ValueError("The cascade needs a graph correction gate")
        self.audit = {
            "mode": "sequential_A_B", "development_targets": len(self.dev),
            "development_ids_sha256": _sha_ids(self.dataset, self.dev),
            "checkpoint_ids_sha256": _sha_ids(self.dataset, self.checkpoint), "variants": {},
            "development_time_bounds": [float(x) for x in self.dataset.times[self.dev[[0, -1]]]],
            "checkpoint_time_bounds": [float(x) for x in self.dataset.times[self.checkpoint[[0, -1]]]],
            "development_reuses_checkpoint": development_rows is None,
            "selection": "max development AP, then smallest correction coefficient or largest CatBoost blend weight",
        }

    def _save_audit(self):
        json_write(self.study.output/"adaptive_hybrid_selection.json", self.audit)

    def _cat_config(self, config=None):
        config = self.config if config is None else config
        base_params = config.get("experiment", {}).get("models", {}).get("catboost_raw", {}).get("model", {}).get("params", {})
        params = dict(base_params) | self.settings.get("catboost_params", {})
        return merge(config, {"model": {"name": "catboost", "params": params}, "resolved_device": "cpu"})

    def _fit_cat(self, name, dataset, train_rows, validation_rows, history=None, cohort=None, register=True):
        study = self.study
        config = self._cat_config()
        with PeakMemory() as peak:
            model, diagnostics, profile = fit_booster(
                dataset, history, config, study.output/f"{name}.pkl",
                train_rows=train_rows, validation_rows=validation_rows,
            )
        cost = {
            **profile, "total_train_s": profile["training_s"] + profile["training_input_s"],
            "peak_rss_bytes": peak.rss, "training_labels": len(train_rows),
        }
        json_write(study.output/f"{name}_history.json", diagnostics)
        if not register:
            return model, config, cost
        predictor = SharedScores(lambda rows: _infer_boost(model, dataset, history, config, rows))
        study.register(name, "tabular", predictor, cost, training_cohort=cohort)
        return predictor, cost

    def _prepare_offsets(self, baseline):
        study = self.study
        # A models never have to score exploratory test while fitting the offset.
        rows = np.union1d(study.b_rows, self.checkpoint)
        (scores, _), seconds = _timed(baseline, rows)
        offsets = np.full(len(self.dataset.ids), np.nan, dtype=np.float32)
        offsets[rows] = scores
        np.savez_compressed(study.output/"catboost_A_unseen_logits.npz", ids=self.dataset.ids[rows], logits=offsets[rows])
        self.audit["offsets"] = {
            "generator": "catboost_A", "training_ids_sha256": _sha_ids(self.dataset, study.b_rows),
            "snapshot_ids_sha256": _sha_ids(self.dataset, rows), "targets": len(rows),
            "snapshot_s": seconds,
        }
        self._save_audit()
        return offsets, seconds

    def _fit_residual(self, label, graph, overrides, baseline, baseline_cost, offsets, snapshot_s, power, history=None,
                      *, correction_rows=None, stability=None):
        study = self.study
        name = f"cat_correction_{label}" + ("_w05" if power else "")
        options = {'clip': self.clip, 'penalty': self.penalty, 'zero_init': True} | (stability or {})
        rows = study.b_rows if correction_rows is None else correction_rows
        view = replace(study.b if correction_rows is None else self.dataset, logit_offset=offsets, residual_clip=options['clip'])
        if history is not None:
            view, center, scale = _standardize_history(view, history, rows)
            np.savez_compressed(study.output/f"{name}_history_scale.npz", center=center, scale=scale)
        model_config = merge(self.config["model"], overrides)
        torch.manual_seed(self.config["seed"])
        model = build_neural(view, graph, model_config)
        if options['zero_init']:
            if not isinstance(model.head, torch.nn.Sequential) or not isinstance(model.head[-1], torch.nn.Linear):
                raise ValueError("Residual models require a linear scalar logit head")
            torch.nn.init.zeros_(model.head[-1].weight)
            if model.head[-1].bias is not None:
                torch.nn.init.zeros_(model.head[-1].bias)
        model, config, runtime = study.fit_neural(
            name, view, model=model, model_overrides=overrides, graph=graph, train_rows=rows,
            train_overrides={"loss": "bce", "positive_weight_power": power, "residual_penalty": options['penalty']},
        )
        infer_view = replace(view, logit_offset=None)
        correction = study.neural_predictor(model, config, lambda: infer_view, graph=graph)
        shared = SharedScores(correction)
        b, _ = baseline(self.dev)
        g, _ = shared(self.dev)
        selected, curve = _best_curve(self.lambdas, lambda scale: average_precision_score(self.labels, b + scale * g))
        scale = selected["coefficient"]
        cost = {
            **runtime, "upstream_train_s": baseline_cost["total_train_s"], "snapshot_s": snapshot_s,
            "total_train_s": runtime["total_train_s"] + baseline_cost["total_train_s"] + snapshot_s,
            "residual_coefficient": scale, "residual_clip": options['clip'], "residual_penalty": options['penalty'],
            "residual_zero_init": options['zero_init'],
            "positive_weight_power": power, "training_labels": len(study.union_rows),
            "stage_a_training_labels": len(study.a_rows) if correction_rows is None else len(study.union_rows),
            "stage_b_training_labels": len(rows),
        }

        def combined(rows):
            (p, p_profile), p_wall = _timed(baseline, rows)
            if not scale:
                return p, {**_composite_timing(p_profile, p_wall, {}, 0.), "graph_rows": 0}
            (delta, delta_profile), delta_wall = _timed(shared, rows)
            scores, own_wall = _timed(lambda: p + scale * delta)
            return scores, {**_composite_timing(p_profile, p_wall, delta_profile, delta_wall, own_wall),
                            "graph_rows": len(rows)}

        study.register(name, "residual", combined, cost, training_cohort="union")
        self.audit["variants"][name] = {
            "coefficient_grid": curve, "selected": selected, "model": model_config, "weight_power": power,
            "stability": options,
            "development_correction_abs_quantiles_50_95_100": np.quantile(np.abs(g), [0.5, 0.95, 1.]).tolist(),
        }
        self._save_audit()
        if label == self.gate_variant and not power:
            self._gate_and_cascades(baseline, correction, shared, cost)

    def run_stability_ablation(self, checkpoint, reference, training):
        study = self.study
        tree = joblib.load(checkpoint)
        config = self._cat_config()
        baseline = SharedScores(lambda rows: _infer_boost(tree, study.upstream, None, config, rows))
        baseline_cost = {**training, 'checkpoint_source': reference}
        study.register('catboost_A', 'upstream_control', baseline, baseline_cost, training_cohort='A')
        self.audit.update(mode='residual_stability_ablation', reference_trial=reference)
        offsets, snapshot_s = self._prepare_offsets(baseline)
        graph, model = self.variants['rare']
        cases = {'rare_no_clip': {'clip': None}, 'rare_no_penalty': {'penalty': 0.},
                 'rare_standard_initialization': {'zero_init': False}}
        for name, options in cases.items():
            self._fit_residual(name, graph, model, baseline, baseline_cost, offsets, snapshot_s, 0., stability=options)

    def run_crossfit(self):
        study, dataset = self.study, self.dataset
        self.audit['mode'] = 'temporal_crossfit'
        fractions = (0.30, self.config['data']['preprocessing']['fit_train_fraction'], 0.80)
        cuts = [prefix_boundary(dataset.times, dataset.train_end, fraction) for fraction in fractions]
        cuts.append(dataset.train_end)
        if sorted(set(cuts)) != cuts or cuts[1] != study.cut:
            raise ValueError('Three disjoint cross-fitting blocks must align with the configured A/B cutoff')
        offsets = np.full(len(dataset.ids), np.nan, dtype=np.float32)
        folds, fold_seconds = [], 0.0
        for i, (fraction, start, stop) in enumerate(zip(fractions, cuts, cuts[1:]), 1):
            fit_rows = study.union_rows[study.union_rows < start]
            score_rows = study.union_rows[(study.union_rows >= start) & (study.union_rows < stop)]
            if not len(score_rows) or not np.array_equal(np.unique(dataset.labels[fit_rows]), [0, 1]):
                raise ValueError('Each cross-fitting block needs earlier training labels of both classes and scoring rows')
            fold_config = merge(self.config, {'data': {'preprocessing': {'fit_train_fraction': fraction}}})
            prefix, prep = prepare(fold_config)
            if prefix.manifest['fit_end'] != start or not np.array_equal(prefix.ids, dataset.ids):
                raise ValueError('Fold preprocessing must end at the first scored timestamp')
            name = f'catboost_crossfit_fold_{i}'
            # The logged diagnostic loss uses rows from the training prefix only.
            diagnostics = fit_rows[-min(4096, len(fit_rows)):]
            tree, cat_config, cost = self._fit_cat(name, prefix, fit_rows, diagnostics, register=False)
            (scores, _), score_s = _timed(_infer_boost, tree, prefix, None, cat_config, score_rows)
            offsets[score_rows] = scores
            fold_seconds += prep['preprocessing_s'] + cost['total_train_s'] + score_s
            folds.append({'name': name, 'training_labels': len(fit_rows), 'scored_labels': len(score_rows),
                          'training_ids_sha256': _sha_ids(dataset, fit_rows),
                          'scored_ids_sha256': _sha_ids(dataset, score_rows),
                          'latest_train_timestamp': int(dataset.times[fit_rows[-1]]),
                          'first_scored_timestamp': int(dataset.times[score_rows[0]]),
                          'fit_end': start, 'preprocessing': prep, 'fit_s': cost['total_train_s'], 'score_s': score_s})
            del tree, prefix
        baseline, cost = self._fit_cat('catboost_union', dataset, study.union_rows, self.checkpoint, cohort='union')
        (scores, _), checkpoint_s = _timed(baseline, self.checkpoint)
        offsets[self.checkpoint] = scores
        correction_rows = study.union_rows[study.union_rows >= cuts[0]]
        if not np.isfinite(offsets[correction_rows]).all():
            raise ValueError('Every residual training label needs an earlier-fold CatBoost offset')
        np.savez_compressed(study.output/'catboost_crossfit_logits.npz', ids=dataset.ids[correction_rows],
                            logits=offsets[correction_rows])
        self.audit['offsets'] = {'training_folds': folds, 'inference_generator': 'catboost_union',
                                 'training_ids_sha256': _sha_ids(dataset, correction_rows),
                                 'targets': len(correction_rows)}
        self._save_audit()
        model_options = {'crossfit_mlp': (study.graph, {'name': 'mlp'})}
        model_options.update({f'crossfit_{name}': value for name, value in self.variants.items()})
        for name, (graph, options) in model_options.items():
            self._fit_residual(name, graph, options, baseline, cost, offsets, fold_seconds + checkpoint_s, 0.,
                               correction_rows=correction_rows)

    def _gate_and_cascades(self, baseline, raw_correction, shared_correction, cost):
        study = self.study
        b, _ = baseline(self.dev)
        g, _ = shared_correction(self.dev)
        inputs = _gate_matrix(b, self.dev, self.gate_features)
        penalty = float(self.settings.get("gate_l2", 0.001))
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError("Gate penalty must be finite and nonnegative")
        (apply, gate), gate_s = _timed(_fit_gate, inputs, self.labels, b, g, penalty)
        amplitudes = apply(b, self.dev, self.gate_features)
        budgets = (.05, .10, .20, .40, 1.)
        thresholds = {}
        if self.settings.get("cascade"):
            thresholds = {budget: _cascade_threshold(amplitudes, budget) for budget in budgets if budget < 1.}
        gate_cost = {**cost, "gate_fit_s": gate_s, "total_train_s": cost["total_train_s"] + gate_s,
                     "residual_coefficient": None, "correction_amplitude": "learned_gate"}
        self.audit["gate"] = {
            **gate, "graph": self.gate_variant, "feature_names": self.gate_names,
            "development_amplitude_quantiles_10_50_90": np.quantile(amplitudes, [.1, .5, .9]).tolist(),
            "cascade_thresholds": {
                str(budget): {"amplitude": cut[0], "tie_probability": cut[1],
                              "development_call_fraction": len(_cascade_indices(
                                  self.dataset.ids[self.dev], amplitudes, budget, self.config['seed'], cut))/len(self.dev)}
                for budget, cut in thresholds.items()
            },
        }
        self._save_audit()

        def predict(rows, budget=None, random=False):
            (p, p_profile), p_wall = _timed(baseline, rows)
            start = time.perf_counter()
            amplitude = apply(p, rows, self.gate_features)
            threshold = None if random else thresholds.get(budget)
            selected = np.arange(len(rows)) if budget is None else _cascade_indices(
                self.dataset.ids[rows], amplitude, budget, self.config["seed"], threshold,
            )
            gate_wall = time.perf_counter() - start
            # A cascade deliberately bypasses the full-row graph cache and calls only selected IDs.
            predict_correction = shared_correction if budget is None else raw_correction
            query_rows = rows if budget is None else rows[selected]
            g, g_profile, g_wall = np.empty(0), {}, 0.
            if len(query_rows):
                (g, g_profile), g_wall = _timed(predict_correction, query_rows)
            start = time.perf_counter()
            scores = p.copy()
            scores[selected] += amplitude[selected] * g
            timing = _composite_timing(p_profile, p_wall, g_profile, g_wall, gate_wall + time.perf_counter() - start)
            return scores, {**timing, "graph_rows": len(selected), "graph_fraction": len(selected)/len(rows)}

        study.register("cat_correction_gate", "residual_gate", predict, gate_cost, training_cohort="union")
        if thresholds:
            for budget in budgets:
                for random in ((False, True) if budget < 1. else (False,)):
                    policy = "random" if random else "gate"
                    # The 100% policy is identical for both routes and is measured once.
                    name = f"cat_cascade_{policy}_{int(budget*100):03d}"
                    study.register(name, "cascade", lambda rows, q=budget, r=random: predict(rows, q, r),
                                   {**gate_cost, "cascade_policy": policy, "cascade_budget": budget},
                                   training_cohort="union")

    def _fit_independent(self, name, graph, overrides):
        study = self.study
        model, config, cost = study.fit_neural(name, self.dataset, model_overrides=overrides, graph=graph,
                                               train_rows=study.union_rows)
        predictor = study.neural_predictor(model, config, lambda: self.dataset, graph=graph)
        study.register(name, "neural", predictor, {**cost, "training_labels": len(study.union_rows)},
                       training_cohort="union")

    def _ensemble_scores(self, catboost, catboost_cost, name):
        study = self.study
        if name not in study.predictors or study.results[name]["training_cohort"] != "union":
            raise ValueError("The independent neural component must use the exact union training cohort")
        known_budget = study.results[name]["training"].get("training_labels", len(study.union_rows))
        if known_budget != len(study.union_rows):
            raise ValueError("The independent neural component's label count differs from the CatBoost A+B budget")
        graph = SharedScores(study.predictors[name])
        left, _ = catboost(self.dev)
        right, _ = graph(self.dev)
        pair_cost = catboost_cost["total_train_s"] + study.results[name]["training"]["total_train_s"]
        base_cost = {"total_train_s": pair_cost, "training_labels": len(study.union_rows), "component": name}
        self.audit["ensembles"] = {"boost": "catboost_union", "graph": name}

        def together(rows, combine):
            (p, p_profile), p_wall = _timed(catboost, rows)
            (g, g_profile), g_wall = _timed(graph, rows)
            scores, seconds = _timed(combine, p, g)
            return scores, _composite_timing(p_profile, p_wall, g_profile, g_wall, seconds)

        return left, right, base_cost, together

    def _ensembles(self, catboost, catboost_cost):
        study = self.study
        name = self.independent
        if name is None:
            label = self.settings.get("ensemble_graph")
            if label is None:
                label = "rare" if "rare" in self.variants else next(iter(self.variants), None)
            if label is None:
                return
            graph, overrides = self.variants[label]
            name = "cat_ensemble_gnn"
            self._fit_independent(name, graph, overrides)
        left, right, base_cost, together = self._ensemble_scores(catboost, catboost_cost, name)
        alphas = _grid(self.settings.get("blend_alphas", np.linspace(0, 1, 11)), lower=0., upper=1.)
        if not {0., 1.} <= set(alphas):
            raise ValueError("Ensemble blend grid must cover both component endpoints")

        for space in ("probability", "logit"):
            winner, curve = _best_curve(
                alphas, lambda alpha: average_precision_score(self.labels, combine_scores(left, right, alpha, space)),
                prefer_larger=True,
            )
            alpha = winner["coefficient"]
            self.audit["ensembles"][space] = {"selected": winner, "curve": curve}
            study.register(
                f"cat_blend_{space}", "ensemble",
                lambda rows, a=alpha, s=space: together(rows, lambda p, g: combine_scores(p, g, a, s)),
                {**base_cost, "alpha_catboost": alpha, "space": space}, training_cohort="union",
            )
        self._register_stacker("cat_stack_logistic", left, right, base_cost, together)

    def _register_stacker(self, name, left, right, base_cost, together):
        study = self.study
        scores = np.column_stack((left, right))
        center = scores.mean(axis=0)
        scale = np.maximum(scores.std(axis=0), 1e-8)
        meta = LogisticRegression(max_iter=200, random_state=self.config["seed"])
        _, seconds = _timed(meta.fit, (scores - center) / scale, self.labels)
        joblib.dump({"model": meta, "center": center, "scale": scale}, study.output/f"{name}.pkl")

        def stack(p, g):
            return meta.decision_function((np.column_stack((p, g)) - center) / scale)

        study.register(name, "ensemble", lambda rows: together(rows, stack),
                       {**base_cost, "meta_train_s": seconds, "total_train_s": base_cost["total_train_s"] + seconds,
                        "meta_development_labels": len(self.dev)}, training_cohort="union")
        self.audit["ensembles"]["logistic"] = {
            "coefficients": meta.coef_.ravel().tolist(), "intercept": float(meta.intercept_[0]),
            "center": center.tolist(), "scale": scale.tolist(), "development_labels": len(self.dev),
        }
        self._save_audit()

    def run_ensemble_control(self, checkpoint, reference, training, source_config, source_model, expected_logits):
        study = self.study
        cat = joblib.load(checkpoint)
        config = self._cat_config(source_config)
        baseline = SharedScores(lambda rows: _infer_boost(cat, self.dataset, None, config, rows))
        logits, _ = baseline(study.val)
        if not np.allclose(logits, expected_logits, rtol=1e-12, atol=1e-12):
            raise ValueError("The reused CatBoost checkpoint must reproduce the original validation logits")
        baseline_cost = {**training, "checkpoint_source": reference["trial"],
                         "checkpoint_sha256": reference["catboost_checkpoint_sha256"]}
        study.register("catboost_union", "tabular", baseline, baseline_cost, training_cohort="union")
        self.audit.update(
            mode="matched_root_ensemble", reference=reference, graph_model=source_model,
            root_model={**source_model, "temporal_depth": 0, "adaptive_edges": None},
        )
        name = "cat_ensemble_root"
        self._fit_independent(name, study.graph, self.audit["root_model"])
        self._register_stacker("cat_stack_root_logistic", *self._ensemble_scores(baseline, baseline_cost, name))

    def _embedding_view(self, rows, encoded, mode):
        state = encoded[:, 1:]
        dataset = self.dataset
        if mode == "embedding_only":
            numeric = state
            category = dataset.category[:len(rows), :0]
        else:
            parts = [dataset.numeric[rows], state]
            if mode == "raw_logit":
                parts.append(encoded[:, :1])
            if mode == "raw_history":
                if self.history is None:
                    raise ValueError("The raw_history embedding variant requires causal historical aggregates")
                parts.append(self.history[rows])
            numeric = np.column_stack(parts)
            category = dataset.category[rows]
        return replace(dataset, numeric=np.ascontiguousarray(numeric, dtype=np.float32), category=category,
                       labels=dataset.labels[rows], ids=dataset.ids[rows], times=dataset.times[rows])

    def _embedding_encoder(self, label):
        study = self.study
        if label == "mlp":
            graph, overrides = study.a_graph, {"name": "mlp"}
        elif label == "entity":
            graph = study.a_graph
            overrides = {"name": "gnn", "architecture": "neighborhood", "temporal_depth": 0, "embeddings": True}
        else:
            graph, overrides = self.variants[label]
            graph = (graph.with_fit_end(study.cut, dataset=study.upstream) if getattr(graph, "similarity_columns", ())
                     else graph.with_fit_end(study.cut))
        name = f"adaptembed_{label}_A"
        model, config, cost = study.fit_neural(name, study.a, model_overrides=overrides, graph=graph,
                                               train_rows=study.a_rows, fixed=True)
        model_options = config["model"]
        if model_options["name"] != "gnn":
            representation = 0
        elif model_options.get("architecture") == "temporal_relation":
            representation = model_options.get("temporal_depth", 1) or 1
        elif model_options.get("architecture") == "neighborhood":
            representation = 1
        else:
            representation = model_options["layers"]
        return study.neural_predictor(model, config, study.upstream_view, representation=representation, graph=graph), cost

    def _embedding_hybrids(self, variants):
        study = self.study
        requested = self.settings.get("embedding_features", {})
        self.audit["embeddings"] = {}
        rows = np.r_[study.b_rows, self.checkpoint]
        training_ids = np.arange(len(study.b_rows))
        checkpoint_ids = np.arange(len(training_ids), len(rows))
        for label, downstream in variants.items():
            if label not in self.variants and label not in {"mlp", "entity"}:
                raise ValueError(f"Unknown embedding encoder {label}")
            if not downstream or len(downstream) != len(set(downstream)) or set(downstream) - {"catboost", "lightgbm"}:
                raise ValueError("Embedding downstream must list distinct CatBoost or LightGBM models")
            modes = requested.get(label, ("raw",))
            if not modes or len(modes) != len(set(modes)) or set(modes) - {"raw", "embedding_only", "raw_logit", "raw_history"}:
                raise ValueError("Embedding inputs must be unique known modes")
            encoder, upstream = self._embedding_encoder(label)
            (features, _), extraction = _timed(encoder, rows)

            for mode in modes:
                matrix, train_input = _timed(self._embedding_view, rows, features, mode)

                def values(query, encode=encoder, setting=mode):
                    state, timing = encode(query)
                    return self._embedding_view(query, state, setting), timing

                for kind in downstream:
                    name = f"adaptembed_{label}_{mode}_{kind}"
                    if kind == "catboost":
                        booster, config, cost = self._fit_cat(
                            name, matrix, training_ids, checkpoint_ids, register=False,
                        )

                        def evaluate(compact, tree=booster, cfg=config):
                            return _infer_boost(tree, compact, None, cfg, np.arange(len(compact.ids)))
                    else:
                        partition = boost_input(matrix, None, training_ids, "lightgbm")
                        tree_columns = _categorical_indices(matrix)
                        booster, cost = study.fit_tree(name, lambda _: partition, study.b_rows, tree_columns)
                        del partition

                        def evaluate(compact, tree=booster):
                            tree_input = lambda indices: boost_input(compact, None, indices, "lightgbm")
                            return study.tree_predictor(tree, tree_input)(np.arange(len(compact.ids)))

                    def predict(query, evaluate=evaluate, values=values):
                        (compact, embedding_profile), embedding_s = _timed(values, query)
                        (scores, timing), boosting_s = _timed(evaluate, compact)
                        return scores, {**timing, "embedding_extraction_s": embedding_s, "boost_pipeline_s": boosting_s,
                                        "graph_sampling_s": embedding_profile.get("sampling_s")}

                    overhead = extraction + train_input + upstream["total_train_s"]
                    study.register(name, "embedding_hybrid", predict, {
                        **cost, "total_train_s": cost["total_train_s"] + overhead, "training_labels": len(study.union_rows),
                        "embedding_extraction_train_s": extraction, "embedding_matrix_train_s": train_input,
                        "upstream_train_s": upstream["total_train_s"], "upstream_parameters": upstream["parameters"],
                    }, training_cohort="union")
                    self.audit["embeddings"][name] = {
                        "encoder": label, "encoder_cohort": "A", "booster": kind, "downstream_cohort": "B",
                        "features": mode, "embedding_dimension": features.shape[1] - 1,
                    }
                    self._save_audit()
                del matrix

    def run(self):
        study = self.study
        before = set(study.predictors)
        diagnostic = study.a_rows[-min(4096, len(study.a_rows)):]
        self.audit['catboost_A_diagnostic'] = {'cohort': 'A', 'targets': len(diagnostic),
                                              'latest_timestamp': int(self.dataset.times[diagnostic[-1]])}
        cat_a, a_cost = self._fit_cat("catboost_A", study.upstream, study.a_rows, diagnostic, cohort="A")
        cat_union, union_cost = self._fit_cat("catboost_union", self.dataset, study.union_rows, self.checkpoint, cohort="union")
        offsets, snapshot_s = self._prepare_offsets(cat_a)
        self._fit_residual("mlp", study.graph, {"name": "mlp"}, cat_a, a_cost, offsets, snapshot_s, 0.)
        if self.history is not None:
            self._fit_residual("history", study.graph, {"name": "mlp"}, cat_a, a_cost, offsets, snapshot_s, 0., self.history)
        for label, (graph, options) in self.variants.items():
            powers = (0., 0.5) if label in self.moderate_for else (0.,)
            for power in powers:
                self._fit_residual(label, graph, options, cat_a, a_cost, offsets, snapshot_s, power)
        if self.settings.get("ensembles", True):
            self._ensembles(cat_union, union_cost)
        if variants := self.settings.get("embedding_variants"):
            self._embedding_hybrids(variants)
        self._save_audit()
        return {name: predictor for name, predictor in study.predictors.items() if name not in before}


def run_adaptive_hybrids(study, graph_variants, history=None, *, development_rows=None, gate_features=None, independent=None,
                         settings=None):
    """Register chronological hybrids on an initialized HybridStudy.

    Graph variants map labels to (graph, model overrides). All hyperparameter
    selection and stacking use the provided development rows strictly after the
    checkpoint cohort. Without explicit rows, selection reuses checkpoint
    validation. The caller persists the model list and scores later periods.
    """
    experiment = AdaptiveHybrids(study, graph_variants, history, development_rows, gate_features, independent, settings or {})
    if experiment.settings.get('crossfit'):
        experiment.run_crossfit()
        return study.predictors
    return experiment.run()
