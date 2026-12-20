"""Protocol tests for the two declared follow-up experiments.

PYTHONPATH=src python -m unittest experiments.test_followup_validation -v
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from core.binary import MTL
from experiments.binary_replication.run import CONFIG as BINARY_CONFIG, datasets, probe, replicate
from experiments.followup_common import load_graded, prepare_graded, sha256, write_json
from experiments.retention_validation.run import (
    CONFIG as RETENTION_CONFIG, candidate, coordinates, evaluate_model, evaluate_stage, objective,
)
from experiments.preprint_common import build_mtl, row_cosine, run_mtl, seed_value


class BinaryReplicationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = json.loads(BINARY_CONFIG.read_text())
        self.config.update(training_patterns=32, validation_patterns=8, patterns=12)
        self.config["pretraining"]["epochs"] = 2
        self.config["saved_memory_loads"] = [1, 6, 12]
        self.config["verification_loads"] = [1, 6, 12]

    def test_binary_splits_and_target_counts(self):
        training, validation, patterns, _ = datasets(self.config, 81998)
        all_patterns = torch.cat([training, validation, patterns])
        self.assertEqual(torch.unique(all_patterns, dim=0).shape[0], len(all_patterns))
        self.assertTrue(torch.all(all_patterns[:, :100].sum(-1) == 8))
        self.assertTrue(torch.all(all_patterns[:, 100:].sum(-1) == 40))
        for size in (128, 256, 512):
            config = {**self.config["network"], "ca1_size": size, "ca1_k": size // 8}
            model = MTL(config)
            self.assertEqual(tuple(model.ca1_ecin.shape), (size, 260))
            self.assertEqual(tuple(model.ecout_ca1.shape), (260, size))
            self.assertEqual(tuple(model.ca1_ca3.shape), (size, 260))
            self.assertTrue(torch.all(model.instruct(patterns).sum(-1) == size // 8))
            self.assertTrue(torch.all(model.key(patterns).sum(-1) == 48))

    def test_training_zero_memory_and_scalar_guard(self):
        _, _, patterns, _ = datasets(self.config, 81998)
        model = MTL(self.config["network"])
        model.reset_memory(None, seed=3)
        with self.assertRaises(ValueError):
            model.pretrain(patterns, epochs=1)
        model.reset_memory(0.)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        with torch.no_grad():
            output, ca1, fallback = probe(model, patterns, self.config, verify="all")
        self.assertEqual(fallback, len(patterns))  # All-zero memory has exact ties.
        self.assertTrue(np.all(ca1.sum(-1) == 64))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))
        model.store(patterns[:5])
        with torch.no_grad():
            probe(model, patterns, self.config, verify="all")

    def test_independent_retraining_is_deterministic_and_conditions_are_paired(self):
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary) / "first", Path(temporary) / "second"
            replicate(self.config, 81998, first, pilot=True)
            torch.rand(100)
            np.random.random(100)
            replicate(self.config, 81998, second, pilot=True)
            for name in ("arrays.npz", "inputs.npz"):
                with np.load(first / name) as a, np.load(second / name) as b:
                    for field in a.files:
                        np.testing.assert_array_equal(a[field], b[field])
            ae = torch.load(first / "autoencoder.pt", weights_only=True)
            initial = torch.load(first / "initial.pt", weights_only=True)
            self.assertFalse(ae["state_dict"]["ca1_ca3"].any())
            self.assertTrue(initial["state_dict"]["ca1_ca3"].any())
            for name in ("ca1_ecin", "ecout_ca1", "log_is_beta", "log_ecout_beta"):
                self.assertTrue(torch.equal(ae["state_dict"][name], initial["state_dict"][name]))
            with np.load(first / "arrays.npz") as data:
                self.assertTrue(np.isnan(data["cosine"][:, np.triu_indices(12, 1)[0], np.triu_indices(12, 1)[1]]).all())
                self.assertEqual(data["memory_checkpoints"].shape, (2, 3, 512, 260))


class RetentionValidationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = json.loads(RETENTION_CONFIG.read_text())

    def test_symmetric_objective_and_strict_priority(self):
        poor = np.full(1000, .919)
        successful = np.array([.961])
        first = objective({"base": [successful], "err2": [poor]}, .96)
        swapped = objective({"base": [poor], "err2": [successful]}, .96)
        self.assertEqual(first["score"], swapped["score"])
        self.assertEqual(first["strict_count"], 1)
        no_success = objective({"base": [np.full(1000, .9599)], "err2": [np.full(1000, .9599)]}, .96)
        self.assertGreater(first["score"], no_success["score"])
        self.assertLessEqual(no_success["score"], .25)

    def test_seed_separation_and_parameter_domain(self):
        dev, test = set(self.config["development_seeds"]), set(self.config["test_seeds"])
        self.assertEqual(len(dev), 5)
        self.assertEqual(len(test), 10)
        self.assertFalse(dev & test)
        self.assertNotIn(self.config["pilot_seed"], dev | test)
        self.assertFalse((dev | test) & set(range(63001, 63011)))
        values = coordinates(self.config, latent=coordinates(self.config, values=self.config["reference"]))
        for name, value in values.items():
            self.assertAlmostEqual(value, self.config["reference"][name])
        for point in (np.full(5, -10.), np.full(5, 10.)):
            for name, value in coordinates(self.config, latent=point).items():
                low, high = self.config["bounds"][name]
                self.assertTrue(low <= value <= high * (1 + 1e-14))

    def test_rectangular_checkpoints_pairing_and_core_replay(self):
        config = copy.deepcopy(self.config)
        config.update(training_patterns=32, validation_patterns=8, patterns=12,
                      checkpoint_loads=[4, 8, 12], saved_memory_loads=[1, 6, 12])
        config["autoencoder"]["epochs"] = 2
        with tempfile.TemporaryDirectory() as temporary:
            for size in (50, 100, 200):
                folder = Path(temporary) / str(size)
                prepare_graded(config, size, 82998, folder)
                ae, inputs = load_graded(config, size, folder)
                projection = seed_value(82998, config["streams"]["projection"])
                values = []
                for rule in ("base", "err2"):
                    memory = {**config["reference"], "plasticity_rule": rule}
                    full = evaluate_model(ae, inputs, memory, projection, config, full=True)
                    sampled = evaluate_model(ae, inputs, memory, projection, config, full=False)
                    np.testing.assert_allclose(full["probes"], sampled["probes"], atol=0, rtol=0)
                    self.assertEqual(full["memory_checkpoints"].shape, (3, size, 50))
                    model = build_mtl(ae, memory, projection)
                    with torch.no_grad():
                        model.W_ca3_ca1.copy_(torch.from_numpy(full["final_memory"]))
                    scalar, _, _ = run_mtl(model, inputs["patterns"], learn=False)
                    np.testing.assert_allclose(row_cosine(inputs["patterns"], scalar), full["cosine"][-1], atol=3e-6)
                    values.append(full)
                np.testing.assert_array_equal(values[0]["projection"], values[1]["projection"])

    def test_no_test_opening_without_frozen_matching_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                evaluate_stage(output, self.config, "test")
            self.assertFalse((output / "test_opened.json").exists())
            write_json(output / "config.json", self.config)
            write_json(output / "history.json", [])
            write_json(output / "selected.json", dict(config_sha256="wrong", history_sha256=sha256(output / "history.json")))
            with self.assertRaises(ValueError):
                evaluate_stage(output, self.config, "test")
            self.assertFalse((output / "test").exists())


if __name__ == "__main__":
    unittest.main()
