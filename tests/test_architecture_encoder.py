import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from fraudgnn.architecture import HistoricalAggregator, NeighborhoodEncoder


def edges(parent, child, relation, ages, position, width):
    return tuple(torch.tensor(values, dtype=dtype) for values, dtype in zip(
        (parent, child, relation, ages, position),
        (torch.long, torch.long, torch.long, torch.float32, torch.long),
    )) + (width,)


class NeighborhoodEncoderTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.dataset = SimpleNamespace(numeric=np.zeros((8, 3)),
                                       manifest={"category_maps": {"card": {"a": 1, "b": 2}}})
        self.graph = SimpleNamespace(relations=("device", "card"), embedding_sizes=(4, 3))
        self.options = {"hidden": 8, "dropout": 0.0, "attention_chunk": 1, "heads": 2}
        self.numeric = torch.randn(8, 3)
        self.category = torch.tensor([[1], [1], [2], [1], [0], [1], [1], [1]])
        self.entity = torch.tensor([[1, 1], [2, 0], [0, 0]])
        self.frequency = torch.tensor([[3, 5], [2, 0], [0, 0]])
        self.indices = (torch.tensor([7, 6, 5]), torch.tensor([2, 3, 4]))
        self.hop = edges([0, 0, 0, 1], [0, 1, 2, 0], [0, 0, 1, 0], [8, 4, 3, 10], [0, 1, 0, 0], 2)

    def test_aggregation_variants_admit_backward_and_empty_rows(self):
        for aggregation in ("mean", "sum", "attention", "gru", "transformer"):
            decay = "learned" if aggregation == "attention" else "uniform"
            for fusion in ("sum", "concat", "gate"):
                with self.subTest(aggregation=aggregation, fusion=fusion):
                    model = NeighborhoodEncoder(self.dataset, self.graph, {
                        **self.options, "neighbor_aggregation": aggregation, "decay": decay,
                        "time_encoding": "fourier", "relation_mix": "attention",
                        "relation_transform": "separate", "root_fusion": fusion, "residual": True,
                    })
                    batch = (self.numeric, self.category, self.indices, (self.hop,))
                    logits = model(*batch)
                    self.assertEqual(tuple(logits.shape), (3,))
                    self.assertTrue(torch.isfinite(logits).all())
                    logits.square().mean().backward()
                    self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()
                                        if parameter.grad is not None))
                    model.eval()
                    with torch.inference_mode():
                        empty = edges([], [], [], [], [], 0)
                        out = model(self.numeric, self.category, self.indices, (empty,))
                    self.assertTrue(torch.isfinite(out).all())

    def test_depth_and_sharing_count(self):
        bounds = [torch.tensor([row]) for row in (7, 5, 3, 1, 0)]
        hops = tuple(edges([0], [0], [kind % 2], [60], [0], 1) for kind in range(4))
        counts = []
        for sharing in ("shared", "partial", "independent"):
            model = NeighborhoodEncoder(self.dataset, self.graph, {
                **self.options, "temporal_depth": 4, "depth_sharing": sharing,
            })
            counts.append(sum(parameter.numel() for parameter in model.parameters()))
            output = model(self.numeric, self.category, bounds, hops)
            output.sum().backward()
            self.assertTrue(all(block.value.weight.grad is not None for block in model.aggregators))
        self.assertLess(counts[0], counts[1])
        self.assertLess(counts[1], counts[2])

    def test_root_only_ignores_all_non_root_features(self):
        model = NeighborhoodEncoder(self.dataset, self.graph, {**self.options, "temporal_depth": 0})
        model.eval()
        with torch.inference_mode():
            old = model(self.numeric, self.category, self.indices[:1], ())
            changed = self.numeric.clone()
            changed[:5] = 100
            new = model(changed, self.category, self.indices[:1], ())
        torch.testing.assert_close(old, new)
        self.assertIsNone(model.entities)

    def test_entity_mixers_ignore_absent_codes(self):
        for merge in ("mean", "concat", "attention", "weights"):
            with self.subTest(merge=merge):
                net = NeighborhoodEncoder(self.dataset, self.graph, {
                    **self.options, "embeddings": True, "entity_dim": 4, "entity_merge": merge,
                    "entity_frequency": True, "temporal_depth": 0,
                })
                with torch.inference_mode():
                    _, root = net(self.numeric, self.category, self.indices[:1], (), self.entity, self.frequency,
                                  representation=0)
                    plain = net.encoder(self.numeric, self.category)[self.indices[0]]
                torch.testing.assert_close(root[-1], plain[-1])

    def test_fixed_decay_prefers_recent_messages(self):
        aggregator = HistoricalAggregator({**self.options, "decay": "fixed", "tau_hours": 1}, 2)
        with torch.no_grad():
            aggregator.value.weight.copy_(torch.eye(8))
        root = torch.zeros(1, 8)
        source = torch.stack((torch.ones(8), torch.zeros(8)))
        older_first = edges([0, 0], [0, 1], [0, 0], [7200, 3600], [0, 1], 2)
        result = aggregator(root, source, older_first, torch.tensor([0, 0]), torch.tensor([0]), torch.tensor([2]))
        torch.testing.assert_close(result, torch.full((1, 8), 1 / (1 + np.e)))

    def test_attention_can_override_fixed_time_preference(self):
        aggregator = HistoricalAggregator({
            **self.options, "hidden": 2, "heads": 1, "neighbor_aggregation": "attention",
            "decay": "fixed", "tau_hours": 1,
        }, 2)
        with torch.no_grad():
            for projection in (aggregator.query, aggregator.key, aggregator.value):
                projection.weight.copy_(torch.eye(2))
        source = torch.tensor([[1., 0.], [0., 0.]])
        older_first = edges([0, 0], [0, 1], [0, 0], [7200, 3600], [0, 1], 2)
        structure = (older_first, torch.tensor([0, 0]), torch.tensor([0]), torch.tensor([2]))
        relative_age = aggregator(torch.zeros(1, 2), source, *structure)
        with_content = aggregator(torch.tensor([[4 * np.sqrt(2), 0]], dtype=torch.float32), source, *structure)
        torch.testing.assert_close(relative_age[0, 0], torch.sigmoid(torch.tensor(-1.)))
        torch.testing.assert_close(with_content[0, 0], torch.sigmoid(torch.tensor(3.)))


if __name__ == "__main__":
    unittest.main()
