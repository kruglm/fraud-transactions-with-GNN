import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from fraudgnn.adaptive_edges import AdaptiveHop, strict_top_k
from fraudgnn.adaptive_graph import AdaptiveGraphIndex
from fraudgnn.architecture import AdaptiveAggregator
from fraudgnn.config import merge
from fraudgnn.data import Prepared
from fraudgnn.graph import TransactionGraph
from fraudgnn.models import build_neural
from fraudgnn.neighborhood import _fixed_message_rows
from fraudgnn.training import _infer_torch


class AdaptiveEdgeTests(unittest.TestCase):
    def test_strict_topk_keeps_the_best_edges_per_destination_with_stable_ties(self):
        parents = torch.tensor([2, 0, 0, 1, 2, 2, 0])
        scores = torch.tensor([.1, .7, .7, .2, .5, .4, .9])
        kept = strict_top_k(parents, scores, destinations=4, limit=2)
        self.assertEqual(kept.tolist(), [6, 1, 3, 4, 5])
        self.assertEqual(strict_top_k(parents[:0], scores[:0], destinations=4, limit=2).numel(), 0)

    def test_soft_scoring_has_gradients_and_the_same_weights_support_topk_at_inference(self):
        aggregate = AdaptiveAggregator({"hidden": 4}, {"method": "soft", "hidden": 4}, relation_features=1)
        with torch.no_grad():
            aggregate.value.weight.copy_(torch.eye(4))
            aggregate.scorer.destination.weight.zero_()
            aggregate.scorer.source.weight.zero_()
            aggregate.scorer.context.weight.fill_(1)
            aggregate.scorer.context.bias.zero_()
            aggregate.scorer.final.weight.fill_(1)
            aggregate.scorer.final.bias.zero_()
        root = torch.zeros(2, 4)
        source = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        source[3] *= 3
        edges = AdaptiveHop(torch.tensor([0, 0, 0]), torch.tensor([1, 2, 3]), torch.tensor([4., 3., 1.]),
                            torch.tensor([[0.], [1.], [0.]]), None)
        soft, _, _ = aggregate(root, source, edges, None)
        soft[0].sum().backward()
        self.assertGreater(float(aggregate.scorer.context.weight.grad.abs().sum()), 0.)
        with self.assertRaisesRegex(ValueError, "evaluation"):
            aggregate(root, source, edges, 1)
        aggregate.eval()
        with torch.inference_mode():
            top, parents, ages = aggregate(root, source, edges, 1)
        torch.testing.assert_close(top[0], source[2])
        torch.testing.assert_close(top[1], root[1])
        self.assertEqual(parents.tolist(), [0])
        self.assertEqual(ages.tolist(), [3.])

    def test_future_and_same_time_changes_do_not_change_previous_scores_at_any_hop(self):
        rng = np.random.default_rng(42)
        n = 12
        data = Prepared(
            manifest={"category_maps": {}, "fit_end": 6,
                      "numeric_names": ["TransactionAmt", "C1", "C2"],
                      "splits": {"train": [0, 6], "val": [6, 9], "test": [9, n]}},
            ids=np.arange(100, 100+n), times=360*np.array([0, 5, 10, 20, 20, 30, 40, 50, 50, 60, 70, 80]),
            labels=np.arange(n) % 3 == 2, numeric=rng.normal(size=(n, 3)).astype(np.float32),
            category=np.empty((n, 0), dtype=np.int32),
            entities=np.column_stack((np.arange(n) % 2, np.arange(n) % 3)),
            amount=np.arange(n, dtype=np.float32)+1,
        )
        perturbed = replace(
            data, labels=data.labels.copy(), numeric=data.numeric.copy(),
            entities=data.entities.copy(), amount=data.amount.copy(),
        )
        perturbed.labels[8:] = ~perturbed.labels[8:]
        perturbed.numeric[8:] = -100.
        perturbed.entities[8:] = 20
        perturbed.amount[8:] = 1e5
        config = {
            "data": {"preprocessing": {"fit_scope": "train"}},
            "graph": {"missing": "drop", "relations": ["card1", "addr1"]},
            "resolved_device": "cpu", "seed": 42, "train": {"eval_batch_size": 16},
            "model": {"name": "gnn", "architecture": "neighborhood", "hidden": 8, "dropout": 0.0,
                      "temporal_depth": 2, "embeddings": True, "entity_frequency": True,
                      "adaptive_edges": {"method": "soft"}},
        }
        adaptive = {"kind": "G6", "composites": [["card1", "addr1"]], "candidate_cap": 12,
                    "similarity_columns": ["C1", "C2"]}
        original = AdaptiveGraphIndex(data, TransactionGraph(data, config), adaptive)
        rebuilt = AdaptiveGraphIndex(perturbed, TransactionGraph(perturbed, config), adaptive)
        target = np.array([7])
        first = original.candidate_edges(target)
        self.assertGreater(len(first.child), 1)
        for index in (original, rebuilt):
            neighbors = target
            for _ in range(config["model"]["temporal_depth"]):
                edges = index.candidate_edges(neighbors)
                self.assertTrue(np.all(data.times[edges.child] < data.times[neighbors[edges.parent]]))
                neighbors = np.unique(edges.child)
        for rows in (np.array([7, 0, 3]), np.array([4, 7, 7, 9])):
            for selector in ('recent', 'matches', 'specificity', 'similarity'):
                reference = original.candidate_edges(rows, select=selector, fanout=3)
                parts = _fixed_message_rows(original, rows, selector, fanout=3)
                for actual, expected in zip(parts, (reference.parent, reference.child, reference.age_seconds)):
                    np.testing.assert_array_equal(actual, expected)
        torch.manual_seed(7)
        model = build_neural(data, original, config["model"])
        for k in (None, 1):
            with self.subTest(top_k=k):
                scoring = merge(config, {"model": {"adaptive_edges": {"eval_top_k": k}}})
                logits, timing = _infer_torch(model, data, original, scoring, target, None,
                                              warmup=True, output_logits=True)
                modified, _ = _infer_torch(model, perturbed, rebuilt, scoring, np.array([10, 0, 7]), None,
                                           output_logits=True)
                np.testing.assert_allclose(logits, modified[-1:], rtol=1e-5, atol=1e-6)
                stats = timing["sampling"]
                if k is None:
                    self.assertEqual(stats["message_edges"], stats["encoded_candidate_edges"])
                else:
                    self.assertLess(stats["message_edges"], stats["encoded_candidate_edges"])


if __name__ == "__main__":
    unittest.main()
