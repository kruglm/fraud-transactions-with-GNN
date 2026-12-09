import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from fraudgnn.artifacts import sample_manifest
from fraudgnn.config import load_config, merge
from fraudgnn.data import FILES
from fraudgnn.hybrids import HybridStudy, prepare_stages
from fraudgnn.models import GraphNet, tensor_batch
from fraudgnn.synthetic import generate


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


if __name__ == "__main__":
    unittest.main()
