import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from fraudgnn.analysis import graph_statistics
from fraudgnn.config import load_config, merge
from fraudgnn.data import CATEGORY_COLUMNS, prepare, split_bounds
from fraudgnn.graph import TransactionGraph, history_features
from fraudgnn.metrics import evaluate, ranking, validation_threshold
from fraudgnn.models import GraphLayer, GraphNet, RelationMessages, tensor_batch
from fraudgnn.synthetic import generate
from fraudgnn.training import run_one


def smoke():
    return load_config(ROOT / "configs/smoke.yaml")


def small_graph_data():
    return SimpleNamespace(
        ids=np.arange(8), times=np.array([0, 1, 2, 2, 3, 4, 5, 6]), train_end=4,
        entities=np.array([[0, 1], [1, 1], [0, 2], [0, 2], [2, 1], [0, 1], [-1, -1], [1, 3]]),
        labels=np.array([0, 1, 0, 1, 0, 1, 0, 1]),
        amount=np.array([2., 4., 8., 10., 11., 16., 100., 12.]),
        numeric=np.arange(8, dtype=np.float32)[:, None],
        category=np.array([[2], [3], [2], [2], [0], [2], [1], [3]], dtype=np.int32),
        manifest={"category_maps": {"a": ["x", "y"]}},
    )


def small_config():
    return merge(smoke(), {
        "graph": {"relations": ["a", "b"]},
        "model": {"layers": 4, "sampling": {"fanout": [-1]*4, "subgraph": "induced"}},
    })


class PreprocessingTests(unittest.TestCase):
    def test_splits_disjoint_chronological_without_crossing_ties(self):
        times = np.array([0, 1, 2, 3, 4, 6, 6, 7, 7, 8])
        splits = split_bounds(times)
        self.assertEqual(list(splits.values()), [[0, 5], [5, 7], [7, 10]])
        self.assertLess(times[splits["train"][1]-1], times[splits["val"][0]])
        self.assertLess(times[splits["val"][1]-1], times[splits["test"][0]])
        np.testing.assert_array_equal(np.concatenate([np.arange(a, b) for a, b in splits.values()]), np.arange(10))
        self.assertEqual(list(split_bounds(times, keep_ties=False).values()), [[0, 6], [6, 8], [8, 10]])

    def test_merge_and_unknown_categories_and_fit_scope(self):
        with tempfile.TemporaryDirectory() as work:
            raw = Path(work) / "raw"
            generate(raw, rows=100)
            config = merge(smoke(), {"data": {"path": str(raw), "cache": str(Path(work) / "cache")}})
            original, info = prepare(config)
            self.assertFalse(info["cache_hit"])
            self.assertEqual(len(original.ids), 100)
            self.assertEqual(original.manifest["transactions_with_identity"], 34)
            self.assertTrue(np.all(original.ids[1:] > original.ids[:-1]))
            self.assertIn(0, original.category[original.rows("test")])
            self.assertIn(1, original.category[original.rows("test")])
            self.assertTrue((original.category[original.rows("train")] > 0).all())
            self.assertTrue(prepare(config)[1]["cache_hit"])
            table = pd.read_csv(raw / "train_transaction.csv", dtype={name: "string" for name in CATEGORY_COLUMNS})
            future = table["TransactionID"] >= original.ids[original.train_end]
            table.loc[future, "TransactionAmt"] = 1e9
            table.loc[future, "card1"] = "9999"
            table.loc[future, "isFraud"] = 1 - table.loc[future, "isFraud"]
            table.to_csv(raw / "train_transaction.csv", index=False)
            mutated, mutated_info = prepare(config)
            self.assertNotEqual(info["cache_key"], mutated_info["cache_key"])
            np.testing.assert_array_equal(original.numeric[:original.train_end], mutated.numeric[:original.train_end])
            self.assertEqual(original.manifest["category_maps"], mutated.manifest["category_maps"])
            self.assertEqual(original.manifest["numeric_stats"]["TransactionAmt"]["mean"],
                             mutated.manifest["numeric_stats"]["TransactionAmt"]["mean"])
            bad = merge(config, {"data": {"preprocessing": {"fit_scope": "all"}}})
            with self.assertRaisesRegex(ValueError, "train-only"):
                prepare(bad)


class GraphTests(unittest.TestCase):
    def test_representations_and_missing_policy(self):
        data = small_graph_data()
        config = small_config()
        graph = TransactionGraph(data, config)
        hetero = graph.edge_arrays("hetero")
        homo = graph.edge_arrays("homo")
        relation, kinds = graph.edge_arrays("relational")
        np.testing.assert_array_equal(relation, homo)
        np.testing.assert_array_equal(hetero["transaction", "has_a", "a"][::-1],
                                      hetero["a", "rev_has_a", "transaction"])
        self.assertEqual(np.bincount(kinds).tolist(), [7]*4)
        self.assertTrue(np.all(graph.nodes[6] == -1))
        with_missing = TransactionGraph(data, merge(config, {"graph": {"missing": "node"}}))
        self.assertTrue(np.all(with_missing.nodes[6] >= graph.n))
        stats = graph_statistics(data, graph, "train", anchors=4)
        self.assertEqual(stats["relations"]["a"]["label_agreement"]["pairs"], 3)
        self.assertEqual(stats["relations"]["a"]["label_agreement"]["mixed"], 2)

    def test_no_future_at_any_depth_or_across_batched_roots(self):
        data = small_graph_data()
        config = small_config()
        graph = TransactionGraph(data, config)
        roots = np.array([5, 2, 3, 0])
        batch = graph.sample(roots, config, seed=13)
        for root in roots:
            context = batch.context == root
            transactions = batch.nodes[context & (batch.node_type == 0)]
            self.assertTrue(all(i == root or data.times[i] < data.times[root] for i in transactions))
        for edge in batch.edge_index.T:
            self.assertEqual(batch.context[edge[0]], batch.context[edge[1]])
        for i, root in enumerate(roots):
            self.assertEqual(batch.nodes[batch.roots[i]], root)
        diagnostic = graph.sample(np.array([2]), merge(config, {"protocol": "coursework"}), seed=13)
        self.assertIn(5, diagnostic.nodes[diagnostic.node_type == 0])

    def test_scores_invariant_to_future_features_structure_labels_and_batch_order(self):
        torch.manual_seed(7)
        data = small_graph_data()
        config = merge(small_config(), {"model": {"operator": "gcn", "sampling": {"fanout": [1, 2, 1, 2]}}})
        graph = TransactionGraph(data, config)
        model = GraphNet(data, graph, config["model"]).eval()
        roots = np.array([2, 4])
        changed = copy.deepcopy(data)
        changed.numeric[3:] += 900
        changed.entities[4:] = 0
        changed.entities = np.vstack((changed.entities, [6, 9]))
        changed.numeric = np.vstack((changed.numeric, [[-888]])).astype(np.float32)
        changed.category = np.vstack((changed.category, [[0]])).astype(np.int32)
        changed.ids = np.append(changed.ids, 8)
        changed.times = np.append(changed.times, 7)
        changed.labels = np.append(1 - changed.labels, 1)
        mutated_graph = TransactionGraph(changed, config)
        with torch.no_grad():
            scores = model(*tensor_batch(data, graph, config, roots, 123, "cpu")[0])
            alone = model(*tensor_batch(data, graph, config, roots[:1], 123, "cpu")[0])
            reversed_ = model(*tensor_batch(data, graph, config, roots[::-1].copy(), 123, "cpu")[0])
            perturbed = model(*tensor_batch(changed, mutated_graph, config, roots[:1], 123, "cpu")[0])
        torch.testing.assert_close(scores[0:1], alone)
        torch.testing.assert_close(scores, reversed_.flip(0))
        torch.testing.assert_close(alone, perturbed)

    def test_history_includes_strict_past_and_excludes_equal_timestamp_rows(self):
        data = small_graph_data()
        features = history_features(data, TransactionGraph(data, small_config()))
        np.testing.assert_allclose(features[2, :5], [1, 2, 0, 2, .5])
        np.testing.assert_array_equal(features[2, :5], features[3, :5])
        np.testing.assert_allclose(features[5, 5:10], [3, 17/3, np.std([2, 4, 11]), 1, .6])
        self.assertEqual(features[6, 3], -1)

    def test_exact_homo_and_bipartite_gcn_normalization(self):
        config = merge(small_config(), {"model": {"operator": "gcn", "hidden": 1}})
        layer = GraphLayer(config["model"], 1)
        with torch.no_grad():
            layer.conv.lin.weight.fill_(1)
            layer.conv.bias.zero_()
        x = torch.tensor([[2.], [4.], [8.]])
        edges = torch.tensor([[0, 1], [1, 0]])
        torch.testing.assert_close(layer(x, (), edges), torch.tensor([[3.], [3.], [8.]]))
        bipartite = RelationMessages("gcn", 1, 1, "sum")
        with torch.no_grad():
            bipartite.conv.weight.fill_(1)
        destinations, output = bipartite(x, torch.tensor([[0, 1, 0], [1, 1, 2]]))
        torch.testing.assert_close(destinations, torch.tensor([1, 2]))
        torch.testing.assert_close(output, torch.tensor([[1 + 4/np.sqrt(2)], [2/np.sqrt(2)]], dtype=torch.float32))

    def test_output_shapes_for_all_mode_operator_pairs(self):
        data = small_graph_data()
        for mode in ("homo", "hetero", "relational"):
            for operator in ("sage", "gcn", "gatv2", "graphconv", "gin"):
                with self.subTest(mode=mode, operator=operator):
                    config = merge(small_config(), {"model": {
                        "mode": mode, "operator": operator, "layers": 2, "sampling": {"fanout": [2, 2]},
                    }})
                    graph = TransactionGraph(data, config)
                    model = GraphNet(data, graph, config["model"])
                    args, _ = tensor_batch(data, graph, config, np.array([0, 2, 6]), 8, "cpu")
                    scores = model(*args)
                    self.assertEqual(scores.shape, (3,))
                    self.assertTrue(scores.isfinite().all())
                    scores.mean().backward()


class EvaluationTests(unittest.TestCase):
    def test_metrics_and_validation_threshold(self):
        target = np.array([1, 0, 1, 0])
        score = np.array([.9, .8, .7, .1])
        threshold = validation_threshold(target, score)
        self.assertEqual(threshold, .7)
        metrics = evaluate(target, score, threshold, [1, 10])
        self.assertAlmostEqual(metrics["average_precision"], 5/6)
        self.assertAlmostEqual(metrics["pr_auc_trapezoid"], 19/24)
        self.assertEqual(metrics["roc_auc"], .75)
        self.assertEqual(metrics["top_k"]["1"]["precision"], 1)
        self.assertEqual(metrics["top_k"]["10"]["evaluated"], 4)
        self.assertAlmostEqual(metrics["at_0_5"]["f1"], .8)
        self.assertIsNone(ranking(np.zeros(4), score)["roc_auc"])

    def test_train_infer_and_write_reproducibility_artifacts(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            generate(path / "raw", rows=100)
            config = merge(smoke(), {
                "data": {"path": str(path/"raw"), "cache": str(path/"cache")},
                "model": {"name": "gnn", "mode": "hetero", "operator": "gin"},
            })
            dataset, prep = prepare(config)
            graph = TransactionGraph(dataset, config)
            out = path / "run"
            result = run_one(config, dataset, graph, prep, out)
            self.assertEqual(result["best_epoch"], 1)
            self.assertTrue(np.isfinite(result["splits"]["test"]["quality"]["average_precision"]))
            for filename in ("config.json", "model.pt", "environment.json", "history.json",
                             "summary.json", "val_predictions.csv.gz", "test_predictions.csv.gz"):
                self.assertTrue((out / filename).is_file())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
