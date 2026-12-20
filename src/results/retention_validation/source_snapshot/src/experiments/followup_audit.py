"""Independent numerical reductions and hash checks for follow-up archives."""
import json

import numpy as np

from experiments.followup_common import ROOT, sha256


def verify_sources(output):
    record = json.loads((output / "provenance.json").read_text())
    for path, digest in record["source_sha256"].items():
        assert sha256(ROOT / path) == digest, path
    protected = output / "protected_reference_sha256.json"
    if protected.exists():
        for path, digest in json.loads(protected.read_text()).items():
            assert sha256(ROOT / path) == digest, path


def estimate_check(saved, values, atol=1e-6):
    """Recompute independently; never count repeated memory probes as networks."""
    values = np.asarray(values, dtype=float)
    assert saved["n_networks"] == len(values)
    np.testing.assert_allclose(saved["individual"], values, atol=atol, rtol=0)
    np.testing.assert_allclose(saved["mean"], values.sum() / len(values), atol=atol, rtol=0)
    if len(values) > 1:
        sem = np.sqrt(np.sum((values - values.mean())**2) / (len(values)-1) / len(values))
        np.testing.assert_allclose(saved["sem"], sem, atol=atol, rtol=0)
        if len(values) == 10:
            expected = values.mean() + np.array([-1., 1.]) * 2.2621571628540993 * sem
            np.testing.assert_allclose(saved["ci95"], expected, atol=atol, rtol=0)


def unique_splits(arrays, active=None):
    values = np.concatenate([arrays[name] for name in ("training", "validation", "patterns")])
    assert len(np.unique(values, axis=0)) == len(values)
    if active is not None:
        assert np.all(values.sum(-1) == active)


def triangular(array, n):
    assert array.shape[-2:] == (n, n)
    lo, hi = np.tril_indices(n), np.triu_indices(n, 1)
    assert np.isfinite(array[..., lo[0], lo[1]]).all()
    assert np.isnan(array[..., hi[0], hi[1]]).all()
