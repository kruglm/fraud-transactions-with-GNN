import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from fraudgnn.config import load_config, merge
from fraudgnn.data import Prepared
from fraudgnn.training import _fit_torch, _NeuralObjective, validation_window_rows


class LinearScore(nn.Linear):
    def forward(self, numeric, category):
        return super().forward(numeric).squeeze(-1)


def small_data():
    times = np.r_[np.arange(8), [8, 9, 10, 11, 12, 12, 13, 14], np.arange(15, 20)]
    count = len(times)
    return Prepared(
        manifest={"splits": {"train": [0, 8], "val": [8, 16], "test": [16, count]}},
        ids=np.arange(count), times=times, labels=np.arange(count) % 3 == 2,
        numeric=np.linspace(0, 1, count * 2, dtype=np.float32).reshape(count, 2),
        category=np.empty((count, 0), dtype=np.int64),
        entities=np.empty((count, 0), dtype=np.int64), amount=np.ones(count),
    )


class ArchitectureTrainingTests(unittest.TestCase):
    def test_subsampling_stays_within_chronological_window_and_preserves_ties(self):
        dataset = small_data()
        early = validation_window_rows(dataset, upper=0.625)
        late = validation_window_rows(dataset, lower=0.625)
        self.assertEqual(list(early), [8, 9, 10, 11])
        self.assertEqual(list(late), [12, 13, 14, 15])
        self.assertLess(dataset.times[early[-1]], dataset.times[late[0]])
        self.assertEqual(list(validation_window_rows(dataset, upper=0.625, limit=2)), [8, 11])

    def test_focal_zero_gamma_matches_weighted_bce_with_finite_extreme_gradients(self):
        logits = torch.tensor([100., -100., 100., -100., 2., -2.], requires_grad=True)
        labels, weight = torch.tensor([0., 1., 1., 0., 1., 0.]), torch.tensor(3.)
        bce = _NeuralObjective({"loss": "bce"})
        focal = _NeuralObjective({"loss": "focal", "focal_gamma": 0.})
        torch.testing.assert_close(focal(logits, labels, weight), bce(logits, labels, weight))
        fractional_focal = _NeuralObjective({"loss": "focal", "focal_gamma": 0.5})
        fractional_focal(logits, labels, weight).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_pairwise_loss_uses_bounded_reproducible_pairs_and_bce_fallback(self):
        labels = np.tile([0, 1], 15)
        objective = _NeuralObjective({"loss": "pairwise", "pairwise_max_pairs": 20})
        pairs = objective.pairs(labels, np.random.default_rng(42))
        np.testing.assert_array_equal(pairs, objective.pairs(labels, np.random.default_rng(42)))
        self.assertEqual(pairs.shape, (2, 20))
        self.assertEqual(np.unique(pairs, axis=1).shape[1], 20)
        self.assertTrue(np.all(labels[pairs[0]] > labels[pairs[1]]))
        target = torch.tensor(labels, dtype=torch.float32)
        weight = torch.tensor(3.)
        self.assertLess(objective(target, target, weight, pairs), objective(-target, target, weight, pairs))
        single_class = np.ones(3, dtype=np.float32)
        fallback = objective.pairs(single_class, np.random.default_rng(42))
        self.assertIsNone(fallback)
        torch.testing.assert_close(objective(target[:3], torch.from_numpy(single_class), weight, fallback),
                                   F.binary_cross_entropy_with_logits(target[:3], torch.from_numpy(single_class),
                                                                      pos_weight=weight))

    def test_fit_logs_objective_and_bce_for_the_checkpoint_window(self):
        dataset = small_data()
        dataset.numeric[:, 1] = 0.  # Weight decay may move this weight without any data gradient.
        config = merge(load_config(ROOT / "configs/smoke.yaml"), {
            "resolved_device": "cpu",
            "model": {"name": "mlp"},
            "train": {"batch_size": 4, "optimizer": "adam", "loss": "focal", "track_active_parameters": True},
            "evaluation": {"validation_stop_fraction": 0.625, "validation_stop_max_targets": 3},
        })
        with tempfile.TemporaryDirectory() as work:
            model, history, best, profile = _fit_torch(
                dataset, None, config, Path(work) / "model.pt", None, model=LinearScore(2, 1),
            )
        self.assertEqual(best, 1)
        self.assertEqual(profile["optimizer"], "adam")
        self.assertEqual(profile["objective"], "focal")
        self.assertEqual(profile["parameters"], 3)
        self.assertEqual(profile["trainable_parameters"], 3)
        self.assertEqual(profile["active_parameters"], 2)
        self.assertEqual(profile["active_parameter_epochs"], 1)
        epoch = history[0]
        self.assertEqual(epoch["lr"], config["train"]["lr"])
        self.assertGreater(epoch["validation"]["average_precision"], 0.)
        rows = [8, 9, 11]
        with torch.no_grad():
            logits = model(torch.from_numpy(dataset.numeric[rows]), None)
            labels = torch.tensor(dataset.labels[rows], dtype=torch.float32)
            focal_loss = _NeuralObjective(config["train"])(logits, labels, torch.tensor(profile["positive_weight"]))
            self.assertAlmostEqual(epoch["validation_loss"], float(focal_loss))
            self.assertAlmostEqual(epoch["validation_log_loss"], float(F.binary_cross_entropy_with_logits(logits, labels)))

    def test_residual_penalty_applies_to_the_clipped_correction(self):
        dataset = small_data()
        dataset.logit_offset = np.full(len(dataset.labels), 0.7, dtype=np.float32)
        dataset.residual_clip = 0.3
        config = merge(load_config(ROOT / "configs/smoke.yaml"), {
            "resolved_device": "cpu", "model": {"name": "mlp"},
            "train": {"batch_size": 4, "lr": 0.0, "fixed_epochs": True,
                      "positive_weight_power": 0.0, "residual_penalty": 2.0},
        })
        model = LinearScore(2, 1)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.fill_(2.)
        with tempfile.TemporaryDirectory() as work:
            checkpoint = Path(work) / "model.pt"
            _, history, _, profile = _fit_torch(dataset, None, config, checkpoint, None, model=model)
            dataset.logit_offset = None
            with self.assertRaisesRegex(ValueError, "existing logit offset"):
                _fit_torch(dataset, None, config, checkpoint, None, model=model)
        labels = torch.tensor(dataset.labels[:8], dtype=torch.float32)
        expected = F.binary_cross_entropy_with_logits(torch.ones(8), labels) + 2.0 * 0.3**2
        self.assertAlmostEqual(history[0]["loss"], float(expected), places=6)
        self.assertEqual(profile["residual_penalty"], 2.0)


if __name__ == "__main__":
    unittest.main()
