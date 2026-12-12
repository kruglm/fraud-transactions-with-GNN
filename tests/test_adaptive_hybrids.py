import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"code"), str(ROOT/"scripts")]

from fraudgnn.adaptive_graph import AdaptiveGraphIndex
from fraudgnn.adaptive_hybrids import AdaptiveHybrids, SharedScores, _cascade_indices, _cascade_threshold, run_adaptive_hybrids
from fraudgnn.config import load_config, merge
from fraudgnn.hybrids import HybridStudy, prepare_stages
from fraudgnn.synthetic import generate
from fraudgnn.training import checkpoint_validation_rows, validation_window_rows
from run_adaptive_graph_study import assign_labels, baseline_models, graph_models, job
from run_adaptive_hybrid_study import run_hybrid_trial


def small_trial(path, phase, reference=None):
    path.mkdir(parents=True, exist_ok=True)
    base = merge(load_config(ROOT/"configs/adaptive_graph/profile.yaml"), {
        "device": "cpu", "threads": 1,
        "data": {"name": "synthetic", "path": str(path/"raw"), "cache": str(path/"cache")},
        "train": {"cache_features_on_device": False},
    })
    models = baseline_models(base)
    for name in ("catboost_raw", "catboost_history"):
        models[name] = merge(models[name], {"params": {"iterations": 8, "depth": 3}})
    for name in ("lightgbm_raw", "lightgbm_history"):
        models[name] = merge(models[name], {"params": {"n_estimators": 8}})
    anchor = {"residual_ablation": "catboost_A", "ensemble_control": "cat_stack_root_logistic"}.get(phase, "catboost_union")
    spec = job(phase, anchor, models["catboost_raw"], 96, 42)
    spec["configuration"].update(graph_winner="G6", graphs=base["adaptive_study"]["graph_variants"],
                                 embedding_controls=False)
    if reference is not None:
        spec["configuration"]["reference_trial"] = reference
        if phase == "residual_ablation":
            spec["configuration"]["graph_winner"] = "G4"
    with patch("run_adaptive_hybrid_study.baseline_models", return_value=models):
        run_hybrid_trial(path, base, spec)
    return json.loads((path/"report.json").read_text())


class AdaptiveHybridTests(unittest.TestCase):
    def test_scaling_uses_nested_labels_with_the_full_temporal_mix(self):
        study = SimpleNamespace(a=SimpleNamespace(rows=lambda _: np.arange(60)),
                                b=SimpleNamespace(rows=lambda _: np.arange(60, 100)))
        previous = set()
        for budget, sizes in ((10, (6, 4)), (20, (12, 8)), (70, (42, 28)), ('full', (60, 40))):
            assign_labels(study, budget, 'proportional')
            self.assertEqual((len(study.a_rows), len(study.b_rows)), sizes)
            current = set(study.union_rows)
            self.assertLess(previous, current)
            previous = current
        assign_labels(study, 10)
        self.assertEqual((len(study.a_rows), len(study.b_rows)), (5, 5))

    def test_cascade_thresholds_and_random_routes_do_not_use_future_rows(self):
        ids = np.array([4, 1, 3, 2, 0])
        gate = np.array([.6, .6, .1, .6, .2])
        cutoff = _cascade_threshold(gate, .4)
        self.assertEqual(cutoff, (.6, 2/3))
        for threshold in (cutoff, None):
            indices = _cascade_indices(ids, gate, .4, 42, threshold)
            changed = _cascade_indices(np.r_[ids, 5], np.r_[gate, 1.], .4, 42, threshold)
            np.testing.assert_array_equal(indices, changed[changed < len(ids)])
            np.testing.assert_array_equal(indices[indices < 3], _cascade_indices(ids[:3], gate[:3], .4, 42, threshold))
        self.assertEqual(_cascade_indices(ids, gate, .4, 42, (1., 0.)).size, 0)

    def test_chronological_fit_offsets_cascade_and_ensembles(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            generate(path/"raw", rows=300)
            config = merge(load_config(ROOT/"configs/experiments/hybrid_smoke.yaml"), {
                "resolved_device": "cpu",
                "data": {"path": str(path/"raw"), "cache": str(path/"cache")},
                "evaluation": {"test": False, "validation_stop_fraction": .5, "validation_calibration_fraction": .5},
                "train": {"epochs": 1, "early_stopping_min_epochs": 1},
                "hybrid": {"stage_b_fit": "outer_train"},
            })
            upstream, dataset, _ = prepare_stages(config)
            study = HybridStudy(dataset, config, path, upstream=upstream)
            checkpoint = checkpoint_validation_rows(dataset, config)
            development = validation_window_rows(dataset, lower=.5, upper=.75)
            history = (dataset.times[:, None] / 3600).astype(np.float32)
            graph = {"old": (study.graph, {
                "name": "gnn", "architecture": "neighborhood", "hidden": 8, "embeddings": False,
                "temporal_depth": 1, "temporal_fanout": 2,
            })}
            predictors = run_adaptive_hybrids(
                study, graph, history, development_rows=development, gate_features=(history, ["synthetic_time"]),
                settings={"catboost_params": {"iterations": 4, "depth": 3}, "lambdas": [0., .5],
                          "moderate_for": ["old"], "gate_variant": "old", "cascade": True,
                          "embedding_variants": {"old": ["catboost", "lightgbm"]},
                          "embedding_features": {"old": ["raw_history"]}},
            )
            expected = {"catboost_A", "catboost_union", "cat_correction_mlp", "cat_correction_history",
                        "cat_correction_old", "cat_correction_old_w05", "cat_correction_gate", "cat_blend_probability",
                        "cat_blend_logit", "cat_stack_logistic", "cat_cascade_gate_005", "cat_cascade_gate_100",
                        "cat_cascade_random_005", "adaptembed_old_raw_history_catboost", "adaptembed_old_raw_history_lightgbm"}
            self.assertLessEqual(expected, set(predictors))
            self.assertEqual(study.results["catboost_A"]["training_cohort"], "A")
            for name in expected - {"catboost_A"}:
                self.assertEqual(study.results[name]["training_cohort"], "union", name)
            snapshot_rows = np.union1d(study.b_rows, checkpoint)
            with np.load(path/"catboost_A_unseen_logits.npz") as snapshot:
                np.testing.assert_array_equal(snapshot["ids"], dataset.ids[snapshot_rows])
                self.assertEqual(len(np.intersect1d(snapshot["ids"], dataset.ids[study.a_rows])), 0)
                self.assertEqual(len(np.intersect1d(snapshot["ids"], dataset.ids[development])), 0)
                np.testing.assert_allclose(snapshot["logits"], predictors["catboost_A"](snapshot_rows)[0], rtol=1e-6)
            audit = json.loads((path/"adaptive_hybrid_selection.json").read_text())
            self.assertEqual(audit["mode"], "sequential_A_B")
            self.assertEqual(audit["development_targets"], len(development))
            self.assertFalse(audit["development_reuses_checkpoint"])
            self.assertLess(audit["checkpoint_time_bounds"][1], audit["development_time_bounds"][0])
            self.assertLess(audit['catboost_A_diagnostic']['latest_timestamp'], dataset.times[study.b_rows[0]])
            self.assertEqual(audit["variants"]["cat_correction_old_w05"]["weight_power"], .5)
            self.assertFalse(list(path.glob("*_test_predictions.csv.gz")))
            rows = study.val[-12:]
            full, _ = predictors["cat_cascade_gate_100"](rows)
            gate, _ = predictors["cat_correction_gate"](rows)
            np.testing.assert_allclose(full, gate, rtol=1e-6, atol=1e-7)
            selected, cost = predictors["cat_cascade_gate_005"](rows)
            base, _ = predictors["catboost_A"](rows)
            self.assertLessEqual(np.count_nonzero(selected != base), cost["graph_rows"])
            short, _ = predictors["cat_cascade_gate_005"](rows[:4])
            np.testing.assert_allclose(short, selected[:4], rtol=1e-6, atol=1e-7)

    def test_trial_keeps_explicit_history_controls_for_outer_evaluation(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            report = small_trial(path, "hybrids")
            self.assertEqual(report["cohorts"]["train"]["n_unique"], 96)
            for name in ("catboost_rare_history", "lightgbm_rare_history", "lightgbm_union"):
                control = report["inference_replays"][name]
                self.assertEqual(control["model"]["training_cohort"], "union")
                self.assertEqual(control["model"]["test"]["n"], report["cohorts"]["test"]["n_unique"])
                self.assertTrue((path/f"{name}_test_predictions.csv.gz").is_file())

    def test_crossfit_trains_every_offset_before_its_scored_window(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            report = small_trial(path, "crossfit")
            lock = json.loads((path/"hybrid_lock.json").read_text())["selection"]
            self.assertEqual(lock["mode"], "temporal_crossfit")
            self.assertEqual(lock["offsets"]["inference_generator"], "catboost_union")
            folds = lock["offsets"]["training_folds"]
            self.assertEqual(len(folds), 3)
            for fold in folds:
                self.assertLess(fold["latest_train_timestamp"], fold["first_scored_timestamp"])
            self.assertEqual(sum(fold["scored_labels"] for fold in folds), lock["offsets"]["targets"])
            with np.load(path/"catboost_crossfit_logits.npz") as saved:
                self.assertTrue(np.isfinite(saved["logits"]).all())
                self.assertGreater(len(np.unique(saved["ids"])), 48)
            self.assertEqual(set(report["inference_replays"]),
                             {"cat_correction_crossfit_g6", "cat_correction_crossfit_mlp"})

    def test_residual_ablation_reuses_the_same_earlier_catboost_and_cohorts(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            reference = "hybrids/96/catboost_union/seed_42"
            original = small_trial(root/reference, "hybrids")
            ablation = small_trial(root/"residual_ablation/96/catboost_A/seed_42", "residual_ablation", reference)
            self.assertEqual(ablation["cohorts"], original["cohorts"])
            self.assertEqual(ablation["model"]["training"]["checkpoint_source"], reference)
            self.assertEqual(ablation["model"]["test"]["quality"],
                             original["inference_replays"]["catboost_A"]["model"]["test"]["quality"])
            variants = {name: result["model"]["training"] for name, result in ablation["inference_replays"].items()}
            self.assertIsNone(variants["cat_correction_rare_no_clip"]["residual_clip"])
            self.assertEqual(variants["cat_correction_rare_no_penalty"]["residual_penalty"], 0.)
            self.assertFalse(variants["cat_correction_rare_standard_initialization"]["residual_zero_init"])

    def test_root_stack_replays_catboost_and_matches_cohorts_and_training(self):
        def replay_tree(tree, dataset, history, config, rows):
            return tree["offset"] + dataset.numeric[rows, 0].astype(np.float64), {"total_s": 0.}

        def fit_reference(study, trial, models, development):
            graph = AdaptiveGraphIndex(study.dataset, study.graph, trial["graphs"]["G6"])
            options = merge(graph_models(models, "soft")["neighbor"]["model"], {"hidden": 8})
            run = AdaptiveHybrids(study, {"learned": (graph, options)}, None, development, None, None, {})
            tree = {"offset": 1.25}
            joblib.dump(tree, study.output/"catboost_union.pkl")
            baseline = SharedScores(lambda rows: replay_tree(tree, study.dataset, None, None, rows))
            cost = {"total_train_s": 1., "training_labels": len(study.union_rows)}
            study.register("catboost_union", "tabular", baseline, cost, training_cohort="union")
            run._ensembles(baseline, cost)

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            reference = "hybrids/96/catboost_union/seed_42"
            previous = root/reference
            with patch("run_adaptive_hybrid_study.fit_sequential", side_effect=fit_reference):
                original = small_trial(previous, "hybrids")
            path = root/"ensemble_control/96/cat_stack_root_logistic/seed_42"
            with patch("fraudgnn.adaptive_hybrids._infer_boost", side_effect=replay_tree), patch.object(
                    AdaptiveHybrids, "_fit_cat", side_effect=AssertionError("The stack control must not train CatBoost")):
                control = small_trial(path, "ensemble_control", reference)
                self.assertEqual(control["cohorts"], original["cohorts"])
                baseline = control["inference_replays"]["catboost_union"]["model"]
                self.assertEqual(baseline["test"]["quality"], original["model"]["test"]["quality"])
                self.assertEqual(baseline["training"]["checkpoint_source"], reference)
                selection = json.loads((path/"hybrid_lock.json").read_text())["selection"]
                self.assertEqual(selection["root_model"],
                                 {**selection["graph_model"], "temporal_depth": 0, "adaptive_edges": None})
                self.assertEqual(selection["development_ids_sha256"], selection["reference"]["development_ids_sha256"])
                self.assertEqual(control["model"]["training"]["component"], "cat_ensemble_root")
                self.assertEqual(control["model"]["training"]["meta_development_labels"],
                                 original["inference_replays"]["cat_stack_logistic"]["model"]["training"]["meta_development_labels"])
                self.assertTrue((path/"cat_stack_root_logistic_test_predictions.csv.gz").is_file())
                self.assertFalse((path/"catboost_union.pkl").exists())
                checkpoint = previous/"catboost_union.pkl"
                original_checkpoint = checkpoint.read_bytes()
                joblib.dump({"offset": 2.25}, checkpoint)
                with self.assertRaisesRegex(ValueError, "must reproduce the original validation logits"):
                    small_trial(root/"ensemble_control/96/invalid/seed_42", "ensemble_control", reference)
                checkpoint.write_bytes(original_checkpoint)
                archive = previous/"transaction_ids.npz"
                with np.load(archive, allow_pickle=False) as saved:
                    changed = dict(saved)
                changed["train"][0] += 1
                np.savez_compressed(archive, **changed)
                with self.assertRaisesRegex(ValueError, "transaction ID archives differ"):
                    small_trial(root/"ensemble_control/96/wrong_cohort/seed_42", "ensemble_control", reference)


if __name__ == "__main__":
    unittest.main()
