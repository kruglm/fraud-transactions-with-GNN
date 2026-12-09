import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from fraudgnn.config import load_config, merge
from fraudgnn.data import prepare, prefix_boundary
from fraudgnn.graph import TransactionGraph
from fraudgnn.hybrids import anti_gradient, chronological_view, combine, frozen_inputs
from fraudgnn.metrics import evaluate_operating_points, paired_block_bootstrap, precision_operating_points
from fraudgnn.research_analysis import error_overlap, route_order
from fraudgnn.synthetic import generate


class LeakageAndMetricsTests(unittest.TestCase):
    def test_fit_and_embedding_vocabulary_stop_at_prefix(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            generate(folder/"raw", rows=120)
            config = merge(load_config(ROOT/"configs/experiments/hybrid_smoke.yaml"), {
                "data": {"path": str(folder/"raw"), "cache": str(folder/"cache")},
            })
            dataset, _ = prepare(config)
            cut = dataset.manifest["fit_end"]
            self.assertLess(dataset.times[cut-1], dataset.times[cut])
            self.assertLess(cut, dataset.train_end)
            np.testing.assert_array_equal(chronological_view(dataset, 0, cut).rows("train"), np.arange(cut))
            np.testing.assert_array_equal(chronological_view(dataset, cut, dataset.train_end).rows("train"),
                                          np.arange(cut, dataset.train_end))
            self.assertEqual(TransactionGraph(dataset, config).fit_end, cut)
            self.assertAlmostEqual(dataset.manifest["numeric_stats"]["TransactionDT"]["mean"], dataset.times[:cut].mean())
            self.assertEqual(prefix_boundary(np.array([1, 2, 2, 3]), 4, .5), 1)

    def test_parallel_prepare_creates_one_cache(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            generate(folder/"raw", rows=120)
            config = merge(load_config(ROOT/"configs/experiments/hybrid_smoke.yaml"), {
                "data": {"path": str(folder/"raw"), "cache": str(folder/"cache")},
            })
            with ThreadPoolExecutor(max_workers=2) as pool:
                (first, a), (second, b) = list(pool.map(prepare, (config, config)))
            self.assertEqual(sorted([a["cache_hit"], b["cache_hit"]]), [False, True])
            self.assertEqual(a["cache_key"], b["cache_key"])
            np.testing.assert_array_equal(first.numeric, second.numeric)

    def test_upstream_predictions_and_leaf_ids_mask_earlier_neighbors(self):
        class FakeBooster:
            def current_iteration(self):
                return 2

            def predict(self, x, raw_score=False, pred_leaf=False, **kwargs):
                if raw_score:
                    return np.full(len(x), 2.)
                if pred_leaf:
                    return np.ones((len(x), 2), dtype=np.int32)
                raise AssertionError("Wrong prediction mode")

        class Dataset:
            ids = np.arange(8)
            numeric = np.zeros((8, 1))
            category = np.zeros((8, 0))

        score, leaf = frozen_inputs(FakeBooster(), Dataset(), 3, 7, 1, 2)
        np.testing.assert_array_equal(score[:3], np.zeros((3, 2)))
        np.testing.assert_array_equal(score[3:7], np.tile([2., 1.], (4, 1)))
        np.testing.assert_array_equal(leaf[:3], np.zeros((3, 2)))
        np.testing.assert_array_equal(leaf[3:7], np.full((4, 2), 3))
        np.testing.assert_array_equal(leaf[7], [0, 0])

    def test_weighted_logit_antigradient(self):
        y = np.array([0, 1, 0, 1])
        z = np.array([0.3, -1.6, 3., 1.2])
        weights = 7.

        def loss(values):
            p = expit(values)
            return -(weights*y*np.log(p)+(1-y)*np.log(1-p))

        step = 1e-5
        diff = (loss(z+step)-loss(z-step))/(2*step)
        np.testing.assert_allclose(anti_gradient(y, z, weights), -diff, rtol=1e-6)

    def test_locked_operating_point_and_bootstrap(self):
        labels = np.array([0, 1, 0, 1, 0, 1])
        scores = np.array([.1, .9, .8, .7, .2, .5])
        points = precision_operating_points(labels, scores, [.9, .75])
        self.assertEqual(points["0.9"], .9)
        result = evaluate_operating_points(labels[::-1], scores, points)
        self.assertEqual(result["0.9"]["threshold"], .9)
        ci = paired_block_bootstrap(labels, scores, scores, np.arange(6)*86400., repeats=40)
        self.assertEqual(ci["interval_95"], [0., 0.])
        self.assertEqual(ci["ap_delta"], 0.)

    def test_equal_budgets_and_logit_combination(self):
        y = np.array([1, 1, 0, 1])
        b = np.array([.9, .8, .1, .3])
        g = np.array([.2, .8, .1, .9])
        self.assertEqual(error_overlap(y, b, g, 2), {
            "budget": 2, "n_fraud": 3, "both": 1, "boost_only": 1, "gnn_only": 1, "missed_both": 0,
            "alert_overlap": 1, "false_positives_boost": 0, "false_positives_gnn": 0,
        })
        np.testing.assert_allclose(combine(b, g, 1., "logit"), b)
        self.assertAlmostEqual(average_precision_score(y, combine(b, g, 0., "logit")),
                               average_precision_score(y, g))
        for route in ("uncertainty", "history", "combined", "random"):
            order = route_order(route, b, np.array([1, 6, 2, 3]), .5, np.random.default_rng(42))
            np.testing.assert_array_equal(np.sort(order), np.arange(len(y)))


if __name__ == "__main__":
    unittest.main()
