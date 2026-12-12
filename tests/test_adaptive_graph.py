import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_adaptive_hybrid_errors import rank_ap_contributions
from audit_adaptive_graph import audit_relations
from fraudgnn.adaptive_graph import AdaptiveGraphIndex, graph_diagnostics, same_edge_history
from fraudgnn.graph import TransactionGraph
from fraudgnn.history import HOUR
from pair_adaptive_graph_study import seed_average


def fixture(include_future=True, missing="drop"):
    times = np.array([0, .1, .1, .2, 1, 3, 10, 30, 80, 180, 300.]) * HOUR
    entities = np.array([
        [0, 0, 0], [0, 0, 0], [0, 1, 0], [0, 2, 1], [1, 0, 1], [0, 0, -1],
        [2, 1, -1], [0, 0, 1], [0, 1, 1], [2, 0, -1], [0, 0, 1],
    ], dtype=np.int32)
    end = len(times) if include_future else 9
    ids = np.arange(600, 600 + end)
    amount = np.arange(end, dtype=np.float32)*.5
    data = SimpleNamespace(ids=ids, times=times[:end], entities=entities[:end], amount=amount,
                           manifest={"fit_end": 8, "category_maps": {}}, train_end=8)
    cfg = {"data": {"preprocessing": {"fit_scope": "train"}},
           "graph": {"relations": ["card1", "card2", "addr1"], "missing": missing}}
    return data, TransactionGraph(data, cfg)


class AdaptiveGraphTest(unittest.TestCase):
    def test_rank_contributions_sum_to_ap_when_a_tie_spans_a_boundary(self):
        labels = np.tile([0, 1], 70)
        scores = np.r_[np.full(101, 2), np.full(39, 1)]
        for order in (np.arange(140), np.r_[np.arange(100, -1, -1), np.arange(101, 140)]):
            portions = rank_ap_contributions(labels, scores, order)
            self.assertEqual(portions[0], (1, 100, 0.0))
            self.assertAlmostEqual(sum(value for _, _, value in portions), average_precision_score(labels, scores))

    def test_seed_average_uses_the_same_observation_blocks_for_each_model_run(self):
        left, right = "full_gnn", "full_entity_matched"
        train = {"sha256_ordered_ids_int64_le": "same labels"}
        doc = {"cohorts": {"train": train, "test": {}}, "data_sha256": {"csv": "same data"}}
        first = {left: (doc, None), right: (doc, None)}
        second = first.copy()
        groups = {("matched_messages", "full", 42): first, ("matched_messages", "full", 43): second}
        meta = pd.DataFrame({"TransactionID": [1, 2, 3, 4], "TransactionDT": [0, 5, 86700, 86701],
                             "isFraud": [0, 1, 0, 1]})
        good, bad = np.array([0, 3, 1, 4]), np.array([4, 1, 3, 0])
        scores = [(meta, {left: good, right: bad}, "same evaluation"),
                  (meta, {left: bad, right: good}, "same evaluation")]
        with patch("pair_adaptive_graph_study.score_window", side_effect=scores):
            [row] = seed_average(groups, [42, 43], set(), 200, [1])
        self.assertEqual(row["training_seeds"], [42, 43])
        self.assertAlmostEqual(row["ap_delta"], 0)
        np.testing.assert_allclose(row["interval_95"], [0, 0])
        scores[-1] = (meta.assign(TransactionDT=[0, 6, 86700, 86701]), scores[-1][1], "same evaluation")
        with patch("pair_adaptive_graph_study.score_window", side_effect=scores):
            with self.assertRaisesRegex(ValueError, "aligned evaluation rows"):
                seed_average(groups, [42, 43], set(), 200, [1])

    def test_strict_candidates_are_unique_and_retain_multiple_origins(self):
        data, base = fixture()
        index = AdaptiveGraphIndex(data, base, {"kind": "G0", "source_cap": 12, "candidate_cap": 40})
        roots = np.array([0, 1, 2, 5, 7])
        edges = index.candidate_edges(roots)
        self.assertEqual(len(edges.features[0]), index.candidate_feature_dim)
        self.assertTrue(np.all(data.times[edges.child] < data.times[roots[edges.parent]]))
        self.assertEqual(list(edges.child[edges.parent == 2]), [0])
        self.assertEqual(len(set(zip(edges.parent, edges.child))), len(edges.child))
        self.assertEqual(edges.indptr[1], 0)
        both = np.flatnonzero((edges.parent == 1) & (edges.child == 0))[0]
        self.assertEqual(edges.matches[both], 3)
        self.assertEqual(edges.origin[both].sum(), 3)

    def test_g1_respects_full_past_degree_and_excluded_relation(self):
        data, base = fixture()
        index = AdaptiveGraphIndex(data, base, {"kind": "G1", "excluded_relations": ["card2"], "max_degree": 1})
        edges = index.candidate_edges([5, 7])
        self.assertTrue(np.all(edges.available[:, 0] > 1))
        self.assertFalse(edges.matched[:, 0].any())
        self.assertEqual(index.relationship_names, ("card1", "addr1"))
        self.assertEqual(len(edges.child), 0)

    def test_composite_keys_do_not_link_missing_even_with_legacy_missing_nodes(self):
        data, base = fixture(missing="node")
        index = AdaptiveGraphIndex(data, base, {"kind": "G2", "composites": [["card1", "card2"], ["card1", "addr1"]]})
        first = index.candidate_edges([5])
        by_row = {int(row): first.origin[i].tolist() for i, row in enumerate(first.child)}
        self.assertEqual(by_row, {0: [True, False], 1: [True, False]})
        no_match = index.candidate_edges([6])
        self.assertEqual(len(no_match.child), 0)
        self.assertTrue(np.all(first.specificity >= 0))

    def test_matches_and_rarity_are_based_on_all_available_history(self):
        data, base = fixture()
        index = AdaptiveGraphIndex(data, base, {"kind": "G4", "source_cap": 1, "candidate_cap": 10})
        edges = index.candidate_edges([7])
        np.testing.assert_array_equal(edges.available, [[5, 4, 2]])
        for position, row in enumerate(edges.child):
            expected = sum(np.log(8/(int(count)+1)) for column, count in zip(edges.matched[position], edges.available[0]) if column)
            self.assertAlmostEqual(edges.specificity[position], expected, places=6)
            self.assertLess(data.times[row], data.times[7])
        multi = AdaptiveGraphIndex(data, base, {"kind": "G3", "source_cap": 8, "min_matches": 2})
        result = multi.candidate_edges([7])
        self.assertEqual(set(result.child.tolist()), {0, 1, 3, 4, 5})
        self.assertTrue(np.all(result.matches >= 2))

    def test_future_append_and_batch_regrouping_preserve_candidates_and_features(self):
        full, graph = fixture()
        prefix, old_graph = fixture(include_future=False)
        options = {"kind": "G6", "source_cap": 2, "time_cap": 3, "similarity_cap": 2, "candidate_cap": 12}
        after = AdaptiveGraphIndex(full, graph, options)
        before = AdaptiveGraphIndex(prefix, old_graph, options)
        together = before.candidate_edges([5, 7, 8], select="random", fanout=3, seed=56)
        for i, root in enumerate(together.roots):
            only = after.candidate_edges([root], select="random", fanout=3, seed=56)
            keep = together.parent == i
            for name in ("child", "features", "matched", "origin"):
                np.testing.assert_allclose(getattr(only, name), getattr(together, name)[keep])
        self.assertIn("rare_history", after.source_names)
        self.assertIn("blocked_similarity", after.source_names)
        self.assertIn("recent_time", after.source_names)
        smaller_vocab = after.with_fit_end(4)
        self.assertEqual(smaller_vocab.fit_end, 4)
        np.testing.assert_array_equal(smaller_vocab.candidate_edges([7]).child, after.candidate_edges([7]).child)

    def test_fixed_selections_share_candidates_and_match_ages_by_bins(self):
        data, base = fixture()
        index = AdaptiveGraphIndex(data, base, {"kind": "G6", "source_cap": 8, "candidate_cap": 20})
        queries = [7, 8, 9]
        broad = index.candidate_edges(queries)
        recent = index.candidate_edges(queries, select="recent", fanout=4)
        random = index.candidate_edges(queries, select="stratified_random", fanout=4, seed=11)
        for name in ["recent", "random", "matches", "specificity", "similarity", "stratified_random"]:
            selected = index.candidate_edges(queries, select=name, fanout=4, seed=12)
            self.assertLessEqual(np.diff(selected.indptr).max(), 4)
            self.assertTrue(set(zip(selected.parent, selected.child)) <= set(zip(broad.parent, broad.child)))
        for parent in range(len(queries)):
            bins = lambda result: np.searchsorted([HOUR,24*HOUR,168*HOUR], result.age_seconds[result.parent == parent])
            np.testing.assert_array_equal(np.sort(bins(recent)), np.sort(bins(random)))

    def test_same_edge_aggregates_and_diagnostics_are_exact(self):
        data, base = fixture()
        index = AdaptiveGraphIndex(data, base, {"kind": "G5", "similarity_metric": "l2", "candidate_cap": 4,
                                                "horizon_hours": 40})
        roots = np.array([0, 7, 4, 9])
        edges = index.candidate_edges(roots, select="similarity", fanout=3)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"history.npy"
            matrix, columns = same_edge_history(data, index, roots, chunk_size=2, select="similarity", fanout=3, out=path)
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), matrix)
        summary = graph_diagnostics(index, roots, chunk_size=2, select="similarity", fanout=3)
        self.assertEqual(summary["unique_edges"], len(edges.child))
        self.assertEqual(summary["mean_unique_neighbors"], len(edges.child)/len(roots))
        np.testing.assert_array_equal(matrix[:, columns.index("history_count")], np.diff(edges.indptr))
        for parent in range(len(roots)):
            selected = edges.child[edges.parent == parent]
            expected = data.amount[selected].mean() if len(selected) else 0
            self.assertEqual(matrix[parent, columns.index("mean_amount")], expected)

    def test_retrospective_audit_reads_only_train_labels_and_normalizes_target_roots(self):
        data, base = fixture()
        data.manifest["splits"] = {"train": [0, 8], "val": [8, 9], "test": [9, 11]}

        class ProtectedLabels:
            def __getitem__(self, selection):
                if selection != slice(0, 8):
                    raise AssertionError("Audit queried labels outside the training cohort")
                return np.array([1, 0, 1, 0, 0, 1, 0, 1], dtype=np.uint8)

        data.labels = ProtectedLabels()
        audit = audit_relations(data, base, fanout=3, high_degree=3, chunk_size=2)
        card = audit["relations"]["card1"]["fraud_targets"]
        self.assertEqual(audit["base_fraud_rate"], 0.5)
        self.assertEqual(card["historical_edges"], 10)
        self.assertEqual(card["fraud_historical_edges"], 6)
        self.assertAlmostEqual(card["edge_weighted_fraud_rate"], 0.6)
        self.assertAlmostEqual(card["root_weighted_fraud_rate"], 0.7)
        self.assertLess(audit["overlap"]["unique_fraction"], 1)


if __name__ == "__main__":
    unittest.main()
