import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from fraudgnn.adaptive_hybrids import _cascade_indices, run_adaptive_hybrids
from fraudgnn.config import load_config, merge
from fraudgnn.hybrids import HybridStudy, prepare_stages
from fraudgnn.synthetic import generate
from fraudgnn.training import checkpoint_validation_rows, validation_window_rows


class AdaptiveHybridTests(unittest.TestCase):
    def test_exact_cascade_budget_and_deterministic_ties(self):
        ids = np.array([4, 1, 3, 2, 0])
        gate = np.array([.6, .6, .1, .6, .2])
        np.testing.assert_array_equal(_cascade_indices(ids, gate, .4, 42, False), [1, 3])
        indices = _cascade_indices(ids, gate, .4, 42, True)
        self.assertEqual(len(indices), 2)
        np.testing.assert_array_equal(indices, _cascade_indices(ids, gate, .4, 42, True))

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
            self.assertEqual(audit["variants"]["cat_correction_old_w05"]["weight_power"], .5)
            self.assertFalse(list(path.glob("*_test_predictions.csv.gz")))
            rows = study.val[-12:]
            full, _ = predictors["cat_cascade_gate_100"](rows)
            gate, _ = predictors["cat_correction_gate"](rows)
            np.testing.assert_allclose(full, gate, rtol=1e-6, atol=1e-7)
            selected, cost = predictors["cat_cascade_gate_005"](rows)
            base, _ = predictors["catboost_A"](rows)
            self.assertEqual(cost["graph_rows"], 1)
            self.assertLessEqual(np.count_nonzero(selected != base), 1)


if __name__ == "__main__":
    unittest.main()
