import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from fraudgnn.artifacts import sample_manifest
from fraudgnn.config import load_config, merge
from fraudgnn.data import FILES
from fraudgnn.hybrids import HybridStudy, prepare_stages
from fraudgnn.metrics import paired_block_bootstrap
from fraudgnn.models import GraphLayer, GraphNet, RelationMessages, tensor_batch
from fraudgnn.relation_study import prefix_risks
from fraudgnn.synthetic import generate
from fraudgnn import training
from fraudgnn.training import _infer_torch


class TwoStagePreprocessingTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.path = Path(workspace.name)
        self.raw = self.path/"raw"
        generate(self.raw)
        self.config = merge(load_config(ROOT/"configs/experiments/hybrid_smoke.yaml"), {
            "data": {"path": str(self.raw), "cache": str(self.path/"cache")},
            "hybrid": {"stage_b_fit": "outer_train", "exact_budget": True},
            "train": {"max_targets": 32}, "resolved_device": "cpu",
        })
        self.fixture = self.raw/FILES[0]
        tx = pd.read_csv(self.fixture, dtype={"card1": "string"})
        tx.loc[tx.TransactionID.isin([3_000_120, 3_000_122]), "card1"] = "introduced-in-B"
        tx.loc[tx.TransactionID == 3_000_200, "card1"] = "introduced-in-validation"
        tx.to_csv(self.fixture, index=False)
        self.output = self.path/"output"
        self.output.mkdir()

    def study(self):
        upstream, downstream, _ = prepare_stages(self.config)
        return HybridStudy(downstream, self.config, self.output, upstream=upstream)

    def test_vocabulary_matches_each_stage_and_freezes_before_validation(self):
        study = self.study()
        self.assertEqual(study.cut, 108)
        for dataset, known in ((study.upstream, False), (study.dataset, True)):
            column = dataset.manifest["categorical_names"].index("card1")
            self.assertEqual(dataset.category[120, column] >= 2, known)
            self.assertEqual(dataset.category[200, column], 0)
            vocabulary = dataset.manifest["category_maps"]["card1"]
            self.assertNotIn("introduced-in-validation", vocabulary)
            self.assertEqual("introduced-in-B" in vocabulary, known)
        vertex = study.graph.nodes[120, 0] - study.graph.offsets[0]
        self.assertGreater(study.graph.embedding_ids[0][vertex], 0)
        self.assertEqual(study.a_graph.embedding_ids[0][vertex], 0)
        self.assertIs(study.graph.postings, study.a_graph.postings)

    def test_upstream_embeddings_and_downstream_inputs_have_compatible_rows(self):
        study = self.study()
        rows = np.array([120, 122, 200])
        with torch.inference_mode():
            for dataset, graph in ((study.upstream, study.a_graph), (study.dataset, study.graph)):
                model = GraphNet(dataset, graph, self.config["model"]).eval()
                batch, _ = tensor_batch(dataset, graph, self.config, rows, 19, "cpu")
                _, embeddings = model(*batch, representation=2)
                self.assertEqual(tuple(embeddings.shape), (len(rows), self.config["model"]["hidden"]))
                self.assertTrue(torch.isfinite(embeddings).all())
        self.assertEqual(len(study.raw(rows)), len(rows))

    def test_future_changes_do_not_change_predictions_after_fitting(self):
        study = self.study()
        rows = np.array([190, 200, 202])
        model = GraphNet(study.dataset, study.graph, self.config["model"]).eval()
        tx = pd.read_csv(self.fixture, dtype={"card1": "string"})
        future = tx.TransactionID > 3_000_220
        tx.loc[future, "card1"] = "future-only"
        tx.loc[future, "V1"] = 100_000
        tx.loc[future, "isFraud"] = 1 - tx.loc[future, "isFraud"]
        tx.to_csv(self.fixture, index=False)
        changed = self.study()
        with torch.inference_mode():
            predictions = []
            for item in (study, changed):
                batch, _ = tensor_batch(item.dataset, item.graph, self.config, rows, 19, "cpu")
                predictions.append(model(*batch))
        torch.testing.assert_close(*predictions, rtol=0, atol=0)

    def test_exact_budget_saves_the_same_populations_for_hybrids_and_controls(self):
        study = self.study()
        manifest = sample_manifest(self.output, study.dataset, A=study.a_rows, B=study.b_rows, union=study.union_rows)
        self.assertEqual(manifest["union"]["n_unique"], 64)
        with np.load(self.output/"transaction_ids.npz") as saved:
            np.testing.assert_array_equal(saved["union"], np.union1d(saved["A"], saved["B"]))
        self.assertNotEqual(manifest["union"]["sha256_sorted_ids_int64_le"], manifest["A"]["sha256_sorted_ids_int64_le"])

    def test_expanding_window_fit_stops_before_validation(self):
        self.config["data"]["split"]["boundaries"] = [0.4, 0.5, 0.6]
        study = self.study()
        self.assertEqual(study.dataset.manifest["splits"], {"train": [0, 120], "val": [120, 150], "test": [150, 180]})
        self.assertEqual(len(study.dataset.ids), 180)
        self.assertEqual(study.dataset.manifest["fit_end"], 120)
        self.assertLess(study.dataset.times[119], study.dataset.times[120])

    def test_bootstrap_reproduces_explicit_resampling_with_ties(self):
        from sklearn.metrics import average_precision_score

        labels = np.array([0, 1, 0, 1, 0, 0, 1, 1])
        lhs = np.array([.5, .5, .8, .8, .3, .7, .5, .7])
        rhs = np.array([.4, .4, .4, .8, .3, .9, .8, .4])
        times = np.arange(8)*43200.
        rng = np.random.default_rng(42)
        expected = []
        for blocks in rng.integers(4, size=(100, 4)):
            rows = np.column_stack((2*blocks, 2*blocks+1)).reshape(-1)
            if labels[rows].any():
                expected.append(average_precision_score(labels[rows], lhs[rows])
                                - average_precision_score(labels[rows], rhs[rows]))
        result = paired_block_bootstrap(labels, lhs, rhs, times, repeats=100)
        np.testing.assert_allclose(result["interval_95"], np.quantile(expected, [.025, .975]))
        self.assertEqual(result["replicates"], len(expected))

    def test_prefix_risk_models_never_score_their_own_training_rows(self):
        self.config["hybrid"]["risk_prefix_fractions"] = [.25, .5, .75]
        study = self.study()
        prefix_risks(study, len(study.dataset.ids))
        metadata = json.loads((self.output/"risk_audit.json").read_text())
        self.assertEqual(len(metadata["models"]), 4)
        with np.load(self.output/"prefix_risks.npz") as archive:
            for entry in metadata["models"]:
                self.assertLess(entry["train_last_time"], entry["score_start_time"])
                scored = archive["ids"][archive["score_model"] == entry["model"]]
                labels = archive[f"model_{entry['model']}"]
                self.assertFalse(np.intersect1d(scored, labels).size)
                self.assertTrue(np.isin(labels, study.dataset.ids[study.a_rows]).all())

    def test_neutral_risk_weights_match_unweighted_mean(self):
        layer = RelationMessages("sage", 2, 1, "mean")
        x = torch.tensor([[2., 1.], [3., 2.], [4., 1.]])
        e = torch.tensor([[0, 1, 0], [1, 2, 2]])
        original_nodes, original = layer(x, e)
        weighted_nodes, weighted = layer(x, e, torch.ones(e.shape[1]))
        torch.testing.assert_close(original_nodes, weighted_nodes)
        torch.testing.assert_close(original, weighted)

    def test_final_typed_layer_can_skip_unused_entity_updates(self):
        x = torch.tensor([[2., 1.], [3., 2.], [4., 1.]])
        groups = (torch.tensor([0, 1]), torch.tensor([2]))
        edges = (torch.tensor([[0, 1], [2, 2]]), torch.tensor([[2, 2], [0, 1]]))
        config = {**self.config["model"], "hidden": 2, "mode": "relational"}
        layer = GraphLayer(config, 1)
        full = layer(x, groups, edges)
        optimized = layer(x, groups, edges, transaction_only=True)
        torch.testing.assert_close(full[groups[0]], optimized[groups[0]], atol=0, rtol=0)

    def test_alternating_can_use_an_unsquashed_logit(self):
        class SaturatingModel(torch.nn.Module):
            def forward(self, numeric, category):
                return torch.full((len(numeric),), 22.)

        study = self.study()
        config = merge(self.config, {"model": {"name": "mlp"}})
        rows = np.array([120, 122])
        raw, _ = _infer_torch(SaturatingModel(), study.dataset, None, config, rows, None, output_logits=True)
        score, _ = _infer_torch(SaturatingModel(), study.dataset, None, config, rows, None)
        np.testing.assert_array_equal(raw, [22., 22.])
        np.testing.assert_array_equal(score, [1., 1.])


class ReproducibilityTests(unittest.TestCase):
    def test_hash_changes_when_an_experiment_script_changes(self):
        with tempfile.TemporaryDirectory() as work, patch.object(training, "ROOT", Path(work)):
            script_dir = Path(work)/"scripts"
            script_dir.mkdir()
            script_file = script_dir/"runner.py"
            script_file.write_text("train_epochs = 2\n")
            original = training._source_hash()
            script_file.write_text("train_epochs = 3\n")
            self.assertNotEqual(training._source_hash(), original)

    def test_ieee_run_rejects_uncommitted_source(self):
        config = {"data": {"name": "ieee-cis"}}
        with patch.object(training, "_environment", return_value={"commit": "deadb33f", "dirty": True}):
            with self.assertRaisesRegex(ValueError, "clean Git checkout"):
                training.run_environment(config, "cpu")

    def test_seed_aggregation_refuses_duplicates_and_keeps_code_versions(self):
        sys.path.insert(0, str(ROOT/"scripts"))
        self.addCleanup(sys.path.remove, str(ROOT/"scripts"))
        from research_report import FIELDS, hybrid_seed_summary

        base = {"dataset": "ieee-cis", "model": "model", "split": "test", "train_a": 1,
                "train_b": 1, "targets": 2, "cohort_hash": "test-cohort", "training_configuration": "config",
                "commit": "commit1", "code_sha256": "sha1", "gpu": None, "seed": 42,
                "run_id": "first", "total_train_s": 1., "inference_wall_s": 1., **dict.fromkeys(FIELDS, .5)}
        with self.assertRaisesRegex(ValueError, "Duplicate seed"):
            hybrid_seed_summary([base, {**base, "run_id": "second"}])
        result = hybrid_seed_summary([base, {**base, "run_id": "second", "commit": "commit2"}])
        self.assertEqual(len(result), 2)
        self.assertTrue(all(row["n_seeds"] == 1 for row in result))


if __name__ == "__main__":
    unittest.main()
