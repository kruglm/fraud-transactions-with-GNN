import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from fraudgnn.config import load_config, merge
from fraudgnn.data import Prepared
from fraudgnn.graph import TransactionGraph
from fraudgnn.history import temporal_history
from fraudgnn.hybrids import combine_scores
from fraudgnn.message_study import nested_rows
from fraudgnn.metrics import evaluate, fit_calibration, calibrated_probabilities
from fraudgnn.models import build_neural, tensor_batch
from fraudgnn.temporal import TemporalRelationAggregator


def fixture():
    settings = merge(load_config(ROOT/"configs/message_passing/profile.yaml"), {
        "graph": {"relations": ["card1", "card2"]},
        "model": {"hidden": 8, "dropout": 0.0, "temporal_fanout": 2},
    })
    data = Prepared({"splits": {"train": [0, 5], "val": [5, 6], "test": [6, 8]},
                     "category_maps": {}, "fit_end": 5},
                    np.arange(100, 108), np.array([0., 1., 1., 2., 4., 4., 8., 9.]),
                    np.array([0, 1, 0, 0, 0, 1, 0, 1]), np.arange(8, dtype=np.float32)[:, None],
                    np.zeros((8, 0), dtype=np.int32),
                    np.array([[1, 0], [1, 2], [1, 0], [2, 0], [2, 1], [1, 1], [2, 1], [2, 1]]),
                    np.arange(1, 9, dtype=np.float32))
    return settings, data, TransactionGraph(data, settings)


class MessagePassingTests(unittest.TestCase):
    def test_exact_fanout_and_leave_one_out_in_each_subgraph(self):
        config, data, graph = fixture()
        expect = graph.recent_neighbors(2)
        np.testing.assert_array_equal(expect[5, 0], [2, 1])
        np.testing.assert_array_equal(expect[4, 0], [3, -1])
        np.testing.assert_array_equal(expect[4, 1], [-1, -1])
        for mode in ("homo", "relational"):
            for subgraph in ("directional", "bidirectional", "induced"):
                cfg = merge(config, {"model": {"mode": mode, "sampling": {"subgraph": subgraph}}})
                batch = graph.sample(np.array([4, 5]), cfg, seed=3)
                send = batch.edge_index[0, batch.edge_type % 2 == 0]
                self.assertTrue(np.all(data.times[batch.nodes[send]] < data.times[batch.context[send]]))

    def test_two_hops_follow_predecessors_own_prefix_and_reject_own_relation(self):
        config, data, graph = fixture()
        cfg = merge(config, {"model": {"temporal_depth": 2, "cross_relations": "different"}})
        args, _ = tensor_batch(data, graph, cfg, np.array([4]), 42, "cpu")
        numeric, _, root, _, neighbor, _, mask, _, earlier, _, earlier_mask, _ = args
        self.assertEqual(numeric[root].item(), 4)
        self.assertEqual(numeric[neighbor[0, 0, 0]].item(), 3)
        self.assertTrue(mask[0, 0, 0])
        self.assertFalse(earlier_mask[0, 0, 0, 0].any())
        np.testing.assert_array_equal(numeric[earlier[0, 0, 0, 1]].flatten(), [2, 0])

    def test_removing_messages_keeps_own_entities_and_other_relations(self):
        config, data, graph = fixture()
        settings = {"temporal_depth": 2, "embeddings": True}
        base = merge(config, {"model": settings})
        masked = merge(base, {"model": {"masked_message_relations": ["card2"]}})
        rows = np.array([6, 7])
        intact, _ = tensor_batch(data, graph, base, rows, 42, "cpu")
        removed, _ = tensor_batch(data, graph, masked, rows, 42, "cpu")
        torch.testing.assert_close(intact[3], removed[3])
        torch.testing.assert_close(intact[6][:, 0], removed[6][:, 0])
        self.assertTrue(intact[6][:, 1].any())
        self.assertFalse(removed[6][:, 1].any())
        self.assertFalse(removed[10][..., 1, :].any())

    def test_factorial_controls_and_future_invariance(self):
        config, data, graph = fixture()
        for depth in (0, 1, 2):
            for embedding in (False, True):
                cfg = merge(config, {"model": {"temporal_depth": depth, "embeddings": embedding}})
                torch.manual_seed(7)
                model = build_neural(data, graph, cfg["model"]).eval()
                self.assertEqual(bool(len(model.entities)), embedding)
                changed = deepcopy(data)
                changed.numeric[5:] += 1000
                changed.entities[5:] = 0
                changed_graph = TransactionGraph(changed, cfg)
                roots = np.array([4])
                with torch.no_grad():
                    score = model(*tensor_batch(data, graph, cfg, roots, 3, "cpu")[0])
                    other = model(*tensor_batch(changed, changed_graph, cfg, roots, 3, "cpu")[0])
                torch.testing.assert_close(score, other, atol=0, rtol=0)

    def test_classifier_capacity_can_grow_without_changing_scores_shape(self):
        config, data, graph = fixture()
        for name in ("gnn", "mlp"):
            small = merge(config, {"model": {"name": name, "head_layers": 1}})
            wide_head = merge(small, {"model": {"head_layers": 3}})
            original = build_neural(data, graph, small["model"])
            deeper = build_neural(data, graph, wide_head["model"])
            delta = sum(p.numel() for p in deeper.parameters()) - sum(p.numel() for p in original.parameters())
            self.assertEqual(delta, 2 * (8*8+8))
            batch, _ = tensor_batch(data, graph, wide_head, np.array([4, 5]), 3, "cpu")
            self.assertEqual(tuple(deeper(*batch).shape), (2,))

    def test_history_count_and_amount_match_an_explicit_prefix(self):
        _, data, graph = fixture()
        _, extended, gate = temporal_history(data, graph)
        np.testing.assert_allclose(np.expm1(gate[5, 0, 0]), 3)
        np.testing.assert_allclose(extended[5, 3:6], [2, np.std([1, 2, 3]), 6])
        self.assertEqual(gate[4, 1, 3], 1)

    def test_gate_is_neutral_at_initialization_and_temporal_weights_are_positive(self):
        config, _, _ = fixture()
        model = {**config["model"], "decay": "learned", "per_relation_tau": True}
        torch.manual_seed(10)
        plain = TemporalRelationAggregator(model, 2)
        torch.manual_seed(10)
        gated = TemporalRelationAggregator({**model, "temporal_gate": True}, 2)
        root = torch.randn(3, 8)
        neighbor = torch.randn(3, 2, 2, 8)
        ages = torch.tensor([[[1., 3600.], [7200., 15000.]]]).expand(3, -1, -1)
        mask = torch.ones_like(ages, dtype=torch.bool)
        torch.testing.assert_close(plain(root, neighbor, ages, mask),
                                   gated(root, neighbor, ages, mask, torch.randn(3, 2, 6)))
        self.assertTrue((gated.time_scales() > 0).all())

    def test_ranking_ties_use_id_and_calibration_uses_probabilities(self):
        labels = np.array([0, 1, 1, 0])
        scores = np.array([80., 80., 90., -50.])
        ids = np.array([10, 5, 12, 4])
        calibration = fit_calibration(labels, scores)
        probability = calibrated_probabilities(scores, calibration)
        result = evaluate(labels, scores, 0., [2], probability, ids)
        self.assertEqual(result["top_k"]["2"]["precision"], 1.)
        self.assertAlmostEqual(result["brier"], np.mean((labels-probability)**2))
        combined = combine_scores(scores, scores+10, .5, "probability")
        self.assertTrue(np.all(np.diff(combined[np.argsort(scores)]) >= 0))
        self.assertGreater(combined[2], combined[1])

    def test_budgets_are_nested_and_main_retains_original_rank_selection(self):
        rows = np.arange(1000)
        budgets = [nested_rows(rows, n, 168) for n in (42, 84, 168, 336)]
        np.testing.assert_array_equal(budgets[2], np.linspace(0, 999, 168, dtype=np.int64))
        for smaller, larger in zip(budgets, budgets[1:]):
            self.assertTrue(np.isin(smaller, larger).all())

    def test_explicit_anchor_keeps_the_earlier_absolute_rank_selection(self):
        population = np.arange(212594, 354324)
        earlier = np.linspace(population[0], population[-1], 32768, dtype=np.int64)
        relative = nested_rows(population, 32768, 32768)
        self.assertEqual(int((earlier != relative).sum()), 3)
        recovered = nested_rows(population, 32768, 32768, anchor=earlier)
        np.testing.assert_array_equal(recovered, earlier)
        smaller = nested_rows(population, 16384, 32768, anchor=earlier)
        self.assertTrue(np.isin(smaller, recovered).all())


if __name__ == "__main__":
    unittest.main()
