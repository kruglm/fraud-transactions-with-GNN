import unittest

import numpy as np
import torch

from test_message_passing import fixture
from fraudgnn.config import merge
from fraudgnn.models import tensor_batch
from fraudgnn.neighborhood import _sample


class NeighborhoodSamplingTests(unittest.TestCase):
    def test_strictly_earlier_at_every_hop_and_per_relation_limits(self):
        cfg, data, graph = fixture()
        model = {"architecture": "neighborhood", "temporal_depth": 4, "embeddings": True,
                 "entity_frequency": True, "temporal_fanout": 5, "temporal_deeper_fanout": 2,
                 "temporal_relation_fanout": {"card1": 1}}
        for method in ("recent", "random", "stratified", "mixed"):
            settings = merge(cfg, {"model": {**model, "temporal_sampler": method}})
            numeric, _, levels, hops, _, frequency = tensor_batch(data, graph, settings, np.array([4, 5, 6]), 42, "cpu")[0]
            for hop, (parent, child, relation, ages, position, width) in enumerate(hops):
                send = numeric[levels[hop+1][child], 0].numpy().astype(int)
                receive = numeric[levels[hop][parent], 0].numpy().astype(int)
                self.assertTrue(np.all(data.times[send] < data.times[receive]))
                self.assertTrue(np.array_equal(ages.numpy(), data.times[receive]-data.times[send]))
                self.assertTrue(torch.all(position < width))
                typed_count = torch.bincount(parent[relation == 0], minlength=len(levels[hop]))
                self.assertTrue(torch.all(typed_count <= (1 if hop == 0 else 2)))
            self.assertEqual(frequency[1, 0].item(), 3)

    def test_sampling_without_replacement_and_recent_order(self):
        start, end = np.array([0, 7, 0]), np.array([50, 8, 0])
        hour, day = np.array([47, 7, 0]), np.array([36, 7, 0])
        for method in ("recent", "random", "stratified", "mixed"):
            parent, positions = _sample(start, end, np.array([303, 707, 912]), 10, method, 42, [hour, day])
            np.testing.assert_array_equal(np.bincount(parent), [10, 1])
            self.assertTrue(np.all(np.diff(positions[parent == 0]) > 0))
            for row, position in zip(parent, positions):
                self.assertTrue(start[row] <= position < end[row])
            if method == "stratified":
                self.assertTrue(np.any(positions[parent == 0] < day[0]))
                self.assertTrue(np.any(positions[parent == 0] >= hour[0]))


if __name__ == "__main__":
    unittest.main()
