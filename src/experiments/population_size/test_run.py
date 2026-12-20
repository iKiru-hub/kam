"""Scientific protocol checks: python -m unittest discover -s src/experiments/population_size."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from core.models import Autoencoder
from experiments.population_size.run import (
    DEFAULT_CONFIG, datasets, frozen_probe, replicate, retention, size_settings,
)
from experiments.preprint_common import build_mtl, run_mtl, train_autoencoder


class PopulationProtocolTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = json.loads(DEFAULT_CONFIG.read_text())

    def test_splits_are_disjoint_and_shared_across_sizes(self):
        a = datasets(self.config, 63998)
        b = datasets(self.config, 63998)
        for first, second in zip(a, b):
            np.testing.assert_array_equal(first, second)
        sets = [{tuple(row) for row in split} for split in a]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertEqual(len(set.union(*sets)), sum(map(len, a)))
        for size in self.config["sizes"]:
            settings = size_settings(self.config, size)
            self.assertEqual(settings["active"], 5)
            self.assertEqual(settings["autoencoder"]["latent_active"], size // 10)

    def test_rectangular_shapes_pairing_and_frozen_probe_equivalence(self):
        training, validation, patterns = datasets(self.config, 63998)
        projection = None
        for size in self.config["sizes"]:
            settings = size_settings(self.config, size)
            settings["autoencoder"]["epochs"] = 1
            ae, _ = train_autoencoder(training[:64], validation[:4], settings, 12)
            self.assertEqual(ae._K_ca1, size // 10)
            self.assertEqual(tuple(ae.encoder[0].weight.shape), (size, 50))
            self.assertEqual(tuple(ae.decoder[0].weight.shape), (50, size))
            models = [build_mtl(ae, {**self.config["memory"], "plasticity_rule": rule}, 22)
                      for rule in ("base", "err2")]
            for name, value in models[0].state_dict().items():
                self.assertTrue(torch.equal(value, models[1].state_dict()[name]))
            if projection is not None:
                self.assertTrue(torch.equal(projection, models[0].W_ei_ca3))
            projection = models[0].W_ei_ca3.detach().clone()
            with torch.no_grad():
                _, target = ae(torch.from_numpy(patterns[:5]), ca1=True)
            for model in models:
                self.assertEqual(tuple(model.W_ca3_ca1.shape), (size, 50))
                # Check both zero and learned states against the core pathway.
                for learned in (False, True):
                    if learned:
                        run_mtl(model, patterns[:4], learn=True)
                    before = {name: p.clone() for name, p in model.state_dict().items()}
                    fast = frozen_probe(model, patterns[:5])
                    slow = run_mtl(model, patterns[:5], learn=False)
                    for first, second in zip(fast, slow):
                        np.testing.assert_allclose(first, second, atol=2e-6, rtol=2e-5)
                    for name, p in model.state_dict().items():
                        self.assertTrue(torch.equal(before[name], p))
                cosine, alignment, mse = retention(model, patterns[:5], target.numpy())
                self.assertTrue(np.isnan(cosine[np.triu_indices(5, 1)]).all())
                self.assertTrue(np.isfinite(cosine[np.tril_indices(5)]).all())
                self.assertTrue((mse[np.tril_indices(5)] >= 0).all())
                self.assertTrue((alignment[np.tril_indices(5)] <= 1.00001).all())

    def test_full_replicate_is_reproducible_despite_unrelated_rng_draws(self):
        config = copy.deepcopy(self.config)
        config.update(training_patterns=32, validation_patterns=8, patterns=4)
        config["autoencoder"]["epochs"] = 2
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary) / "first", Path(temporary) / "second"
            replicate(config, 100, 63998, first)
            torch.rand(100)
            np.random.random(100)
            replicate(config, 100, 63998, second)
            with np.load(first / "arrays.npz") as a, np.load(second / "arrays.npz") as b:
                for name in a.files:
                    np.testing.assert_array_equal(a[name], b[name])


class AnalyticalRuleTests(unittest.TestCase):
    """Apply the actual core updates while controlling scalar activities."""
    def model(self, rule):
        ae = Autoencoder(dim_ei=2, dim_ca1=2, K_ca1=1, K_eo=1, use_bias=False)
        return build_mtl(ae, dict(ca3_dimension=2, ca3_inputs_per_unit=1, k_ca3=1,
                                 beta_ca3=1, beta_ca1=1, alpha=.2, plasticity_rule=rule), 4)

    def apply(self, model, x, h, y):
        values = [torch.tensor([[x, .1]]), torch.tensor([[y, .1]]), torch.tensor([[h, .1]])]
        with torch.no_grad(), patch("core.models.functions.sparsemoid", side_effect=values):
            model(torch.ones(2, 1))
        return model.W_ca3_ca1[0, 0].item()

    def step(self, rule, w, x, h, y):
        model = self.model(rule)
        with torch.no_grad():
            model.W_ca3_ca1.fill_(w)
        return self.apply(model, x, h, y)

    def test_matching_response_stops_only_error_rule(self):
        self.assertAlmostEqual(self.step("base", .4, .8, .6, .6), .448, places=6)
        self.assertAlmostEqual(self.step("err2", .4, .8, .6, .6), .4, places=6)

    def test_inactive_afferent(self):
        self.assertAlmostEqual(self.step("base", .4, 0., .6, .2), .352, places=6)
        self.assertAlmostEqual(self.step("err2", .4, 0., .6, .2), .4, places=6)

    def test_zero_instruction_suppresses_unwanted_response_only_in_error_rule(self):
        self.assertAlmostEqual(self.step("base", .4, .8, 0., .6), .4, places=6)
        self.assertAlmostEqual(self.step("err2", .4, .8, 0., .6), .3616, places=6)

    def test_residual_sign_and_weight_bounds(self):
        self.assertGreater(self.step("err2", .4, .8, .7, .2), .4)
        self.assertLess(self.step("err2", .4, .8, .2, .7), .4)
        model = self.model("err2")
        model.set_alpha(20)
        self.assertEqual(self.apply(model, 1., 1., 0.), 1.)
        self.assertEqual(self.apply(model, 1., 0., 1.), 0.)

    def test_repeated_instruction_matches_closed_form(self):
        for h in (0., .6, 1.):
            model = self.model("base")
            with torch.no_grad():
                model.W_ca3_ca1.fill_(.4)
            for m in range(1, 21):
                actual = self.apply(model, .8, h, .2)
                expected = (1 - .2 * h) ** m * .4 + (1 - (1 - .2 * h) ** m) * .8
                self.assertAlmostEqual(actual, expected, places=6)


if __name__ == "__main__":
    unittest.main()
