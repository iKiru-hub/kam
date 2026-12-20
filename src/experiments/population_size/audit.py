"""Independently verify the completed population-size archive and summary.

PYTHONPATH=src python -m experiments.population_size.audit [archive-directory]
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from core.models import Autoencoder
from experiments.population_size.run import ROOT, frozen_probe, size_settings
from experiments.preprint_common import build_mtl, row_cosine, run_mtl, seed_value


def audit(output):
    config = json.loads((output / "config.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    provenance = json.loads((output / "provenance.json").read_text())
    for name, digest in provenance["source_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    paired_inputs, hashes, total = {}, {}, 0
    for size in config["sizes"]:
        paired = []
        for seed in config["seeds"]:
            folder = output / f"ca1_{size}" / f"seed_{seed}"
            with np.load(folder / "arrays.npz") as archive:
                data = dict(archive)
            splits = [data[name] for name in ("training", "validation", "patterns")]
            combined = np.concatenate(splits)
            assert np.unique(combined, axis=0).shape[0] == len(combined)
            assert np.all(combined.sum(-1) == config["active"])
            common = (*splits, data["projection"])
            if seed in paired_inputs:
                for a, b in zip(common, paired_inputs[seed]):
                    np.testing.assert_array_equal(a, b)
            paired_inputs[seed] = common
            n = config["patterns"]
            lower, upper = np.tril_indices(n), np.triu_indices(n, 1)
            for name in ("cosine", "alignment", "mse"):
                assert data[name].shape == (2, n, n)
                assert np.isfinite(data[name][:, lower[0], lower[1]]).all()
                assert np.isnan(data[name][:, upper[0], upper[1]]).all()
            assert data["initial_memory"].shape == (size, config["memory"]["ca3_dimension"])
            assert not data["initial_memory"].any()
            settings = size_settings(config, size)
            ae = Autoencoder(dim_ei=config["dimension"], dim_ca1=size,
                K_ca1=settings["autoencoder"]["latent_active"], K_eo=config["active"],
                beta_ei=config["autoencoder"]["beta_latent"],
                beta_eo=config["autoencoder"]["beta_output"], use_bias=False)
            ae.load_state_dict(torch.load(folder / "autoencoder.pt", weights_only=True))
            with torch.no_grad():
                direct, target = ae(torch.from_numpy(data["patterns"]), ca1=True)
            np.testing.assert_array_equal(direct.numpy(), data["direct_output"])
            np.testing.assert_array_equal(target.numpy(), data["instructions"])
            np.testing.assert_allclose(row_cosine(data["patterns"], direct.numpy()), data["direct_cosine"])
            for r, rule in enumerate(config["plasticity_rules"]):
                model = build_mtl(ae, {**config["memory"], "plasticity_rule": rule},
                                  seed_value(seed, config["streams"]["projection"]))
                np.testing.assert_array_equal(model.W_ei_ca3.detach().numpy(), data["projection"])
                # First-event recall is reconstructed using scalar core calls.
                run_mtl(model, data["patterns"][:1], learn=True)
                first, _, _ = run_mtl(model, data["patterns"][:1], learn=False)
                np.testing.assert_allclose(row_cosine(data["patterns"][:1], first)[0],
                                           data["cosine"][r, 0, 0], atol=3e-6)
                with torch.no_grad():
                    model.W_ca3_ca1.copy_(torch.from_numpy(data["final_memory"][r]))
                final, ca1, _ = frozen_probe(model, data["patterns"])
                np.testing.assert_allclose(row_cosine(data["patterns"], final), data["cosine"][r, -1], atol=3e-6)
                np.testing.assert_allclose(row_cosine(data["instructions"], ca1), data["alignment"][r, -1], atol=3e-6)
                np.testing.assert_allclose(((final - data["patterns"]) ** 2).mean(-1), data["mse"][r, -1], atol=3e-6)
            # Independent float64 reduction, with memories averaged within load.
            curves = np.nanmean(data["cosine"].astype(float), axis=-1)
            paired.append((curves[1] - curves[0]).mean())
            for name in ("autoencoder.pt", "arrays.npz"):
                path = folder / name
                hashes[str(path.relative_to(output))] = hashlib.sha256(path.read_bytes()).hexdigest()
            total += 1
        stats = summary[str(size)]["paired_err2_minus_base"]["load_average"]
        np.testing.assert_allclose(stats["mean"], np.mean(paired), atol=1e-7)
        sem = np.std(paired, ddof=1) / np.sqrt(len(paired)) if len(paired) > 1 else None
        if sem is not None:
            np.testing.assert_allclose(stats["sem"], sem, atol=1e-7)
        if len(paired) == 10:
            expected = np.mean(paired) + np.array([-1, 1]) * 2.2621571628540993 * sem
            np.testing.assert_allclose(stats["ci95"], expected, atol=1e-7)
    report = dict(status="passed", independent_networks=total,
        paired_rule_conditions=2 * total,
        stored_pattern_checkpoint_pairs=total * 2 * config["patterns"] * (config["patterns"] + 1) // 2,
        checks=["source hashes", "split uniqueness and sparsity", "datasets and projections paired across sizes",
                "triangular recall matrices", "zero initial memories", "saved pretrained instruction and direct reconstruction",
                "first-event scalar core replay", "final memory replay, alignment and MSE", "independent paired summary and interval"],
        artifact_sha256=hashes)
    (output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Audit passed: {total} networks, {2 * total} rule conditions; all saved artifacts and summary checked.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    audit(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "src/results/population_size")
