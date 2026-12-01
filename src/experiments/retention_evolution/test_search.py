"""Run with: python3 -m unittest discover -s src/experiments/retention_evolution -p 'test_*.py'."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import unittest
import numpy as np
from experiments.retention_evolution.cma_es import CMAES
from experiments.retention_evolution.search import objective, decode, encode, BASE


class RetentionTests(unittest.TestCase):
    def test_strict_success_dominates_flattening(self):
        perfect, count = objective([np.array([.95]+[0.]*999)], .95)
        flat, _ = objective([np.full(1000,.94999)], .95)
        self.assertEqual(count, 1)
        self.assertGreater(perfect, flat)
        self.assertEqual(objective([np.full(1000,.89)], .95)[0], 0)

    def test_seeded_cma_converges(self):
        first = CMAES(np.full(5,3.), population=10, seed=12)
        second = CMAES(np.full(5,3.), population=10, seed=12)
        self.assertTrue(np.array_equal(first.ask(), second.ask()))
        best = float("inf")
        for _ in range(150):
            samples = first.ask()
            losses = np.sum(samples**2,axis=1)
            best = min(best,losses.min())
            first.tell(samples,losses)
        self.assertLess(best,1e-10)
        self.assertGreater(np.linalg.eigvalsh(first.C).min(),0)

    def test_reference_round_trip(self):
        self.assertTrue(np.allclose(list(decode(encode(BASE)).values()),BASE))


if __name__ == "__main__":
    unittest.main()
