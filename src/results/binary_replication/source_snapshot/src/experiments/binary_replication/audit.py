"""Replay archived binary checkpoints through scalar core-model calls."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from core.binary import MTL, Track
from core.binary.utils import independent_inputs, random_patterns
from experiments.followup_audit import estimate_check, triangular, unique_splits, verify_sources
from experiments.followup_common import ROOT, sha256, write_json
from experiments.preprint_common import seed_value


def audit(output):
    config = json.loads((output / "config.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    verify_sources(output)
    completion = json.loads((output / "completion.json").read_text())
    assert completion["included_seeds"] == config["seeds"] and not completion["failed_seeds"]
    assert not list(output.glob("seed_*/failure.json"))
    stats = {name: [] for name in ("direct_graded_cosine", "direct_graded_thresholded_cosine", "direct_binary_cosine")}
    immediate, exacts, finals, hashes = [], [], [], {}
    scalar_probes = 0
    for seed in config["seeds"]:
        folder = output / f"seed_{seed}"
        record = json.loads((folder / "complete.json").read_text())
        for name, digest in record["artifact_sha256"].items():
            assert sha256(folder / name) == digest
            hashes[str((folder / name).relative_to(output))] = digest
        with np.load(folder / "inputs.npz") as archive:
            data = dict(archive)
        with np.load(folder / "arrays.npz") as archive:
            arrays = dict(archive)
        unique_splits(data)
        all_inputs = np.concatenate([data[name] for name in ("training", "validation", "patterns")])
        assert np.all(all_inputs[:, :100].sum(-1) == 8) and np.all(all_inputs[:, 100:].sum(-1) == 40)
        expected, positions = independent_inputs(Track(**config["track"]), len(all_inputs), seed_value(seed, config["streams"]["data"]))
        np.testing.assert_array_equal(expected.numpy(), all_inputs)
        np.testing.assert_array_equal(positions.numpy(), data["positions"])
        ae = torch.load(folder / "autoencoder.pt", weights_only=True)
        initial = torch.load(folder / "initial.pt", weights_only=True)
        assert not ae["state_dict"]["ca1_ca3"].any()
        assert len(ae["losses"]) == config["pretraining"]["epochs"] and np.isfinite(ae["losses"]).all()
        for name in ("ca1_ecin", "ecout_ca1", "log_is_beta", "log_ecout_beta"):
            assert torch.equal(ae["state_dict"][name], initial["state_dict"][name])
        model = MTL(initial["params"]).eval().requires_grad_(False)
        model.load_state_dict(initial["state_dict"])
        p = (config["network"]["ca3_k"] / config["network"]["ca3_size"]) * (config["network"]["ca1_k"] / config["network"]["ca1_size"])
        expected_memory = torch.zeros_like(model.ca1_ca3).bernoulli_(p, generator=torch.Generator().manual_seed(seed_value(seed, config["streams"]["memory"])))
        assert torch.equal(expected_memory, model.ca1_ca3)
        projection = model.ca3_ecin
        assert torch.all((projection > 0).sum(-1) == 48)
        np.testing.assert_array_equal(projection.numpy(), data["projection"])
        torch.manual_seed(seed_value(seed, config["streams"]["projection"]))
        regenerated_projection = MTL(config["network"]).ca3_ecin
        assert torch.equal(regenerated_projection, projection)
        X = torch.from_numpy(data["patterns"])
        with torch.no_grad():
            targets = torch.stack([model.instruct(x) for x in X])
            direct = torch.stack([model.decode(h) for h in targets])
            graded = model.decode(model.encode(X))
        np.testing.assert_array_equal(targets.numpy(), data["instructions"][1])
        assert torch.all(targets.sum(-1) == 64)
        random = random_patterns(len(X), model.ca1_size, model.ca1_k,
                                 torch.Generator().manual_seed(seed_value(seed, config["streams"]["random_instruction"])))
        np.testing.assert_array_equal(random.numpy(), data["instructions"][0])
        np.testing.assert_array_equal(direct.numpy(), data["direct_binary_output"])
        np.testing.assert_array_equal(graded.numpy(), data["direct_graded_output"])
        for name, value in (("direct_binary_cosine", (direct >= .5).float()),
                            ("direct_graded_cosine", graded), ("direct_graded_thresholded_cosine", (graded >= .5).float())):
            recomputed = F.cosine_similarity(X, value, dim=-1).numpy()
            np.testing.assert_allclose(recomputed, data[name], atol=3e-7)
            stats[name].append(float(recomputed.mean()))
        n = len(X)
        triangular(arrays["cosine"], n)
        triangular(arrays["alignment"], n)
        lo = np.tril_indices(n)
        np.testing.assert_array_equal(arrays["exact"][:, lo[0], lo[1]], arrays["alignment"][:, lo[0], lo[1]] == 1)
        for c, condition in enumerate(config["storage"]["conditions"]):
            model.load_state_dict(initial["state_dict"])
            before_frozen = {name: p.clone() for name, p in model.state_dict().items() if name != "ca1_ca3"}
            for t, x in enumerate(X):
                model.store(x, alpha=config["storage"]["alpha"], R=config["storage"]["salience"],
                            IS=torch.from_numpy(data["instructions"][c, t]))
                if t + 1 in config["saved_memory_loads"]:
                    index = config["saved_memory_loads"].index(t+1)
                    np.testing.assert_array_equal(model.ca1_ca3.numpy(), arrays["memory_checkpoints"][c, index])
                    before = model.ca1_ca3.clone()
                    with torch.no_grad():
                        for j in range(t+1):
                            y = (model(X[j]) >= .5).float()
                            target = torch.from_numpy(data["instructions"][c, j])
                            cosine = float(F.cosine_similarity(X[j], y, dim=-1))
                            alignment = float((model.ca1 * target).sum() / model.ca1_k)
                            np.testing.assert_allclose(cosine, arrays["cosine"][c, t, j], atol=3e-7)
                            assert alignment == arrays["alignment"][c, t, j]
                            assert bool(torch.equal(model.ca1, target)) == arrays["exact"][c, t, j]
                            scalar_probes += 1
                    assert torch.equal(before, model.ca1_ca3)
            np.testing.assert_array_equal(model.ca1_ca3.numpy(), arrays["final_memory"][c])
            for name, value in before_frozen.items():
                assert torch.equal(value, model.state_dict()[name])
            target_cosine = F.cosine_similarity(X, torch.from_numpy(arrays["target_null"]), dim=-1).numpy()
            output_cosine = F.cosine_similarity(X, torch.from_numpy(arrays["output_null"][c]), dim=-1).numpy()
            np.testing.assert_allclose(target_cosine, arrays["target_null_cosine"], atol=3e-7)
            np.testing.assert_allclose(output_cosine, arrays["output_null_cosine"][c], atol=3e-7)
            for start, end in ((0, 100), (100, 260)):
                np.testing.assert_array_equal(arrays["output_null"][c, :, start:end].sum(-1), arrays["immediate_output"][c, :, start:end].sum(-1))
            mask = np.diag(arrays["exact"][1])
            np.testing.assert_array_equal(arrays["immediate_output"][1, mask], (data["direct_binary_output"][mask] >= .5).astype(float))
        immediate.append([np.diag(arrays["cosine"][c]).mean() for c in range(2)])
        exacts.append([np.diag(arrays["exact"][c]).mean() for c in range(2)])
        finals.append([arrays["cosine"][c, -1].mean() for c in range(2)])
    immediate, exacts, finals = map(np.asarray, (immediate, exacts, finals))
    for name in stats:
        estimate_check(summary["direct"][name], stats[name])
    for c, condition in enumerate(config["storage"]["conditions"]):
        for name, values in (("immediate_cosine", immediate[:, c]), ("immediate_exact_fraction", exacts[:, c]), ("final_cosine", finals[:, c])):
            estimate_check(summary["conditions"][condition][name], values)
    for name, values in (("encoder_minus_random_immediate_cosine", immediate[:, 1]-immediate[:, 0]),
                         ("encoder_minus_random_immediate_exact_fraction", exacts[:, 1]-exacts[:, 0]),
                         ("encoder_minus_random_final_cosine", finals[:, 1]-finals[:, 0]),
                         ("encoder_immediate_minus_direct_binary", immediate[:, 1]-np.array(stats["direct_binary_cosine"]))):
        estimate_check(summary["paired"][name], values)
    write_json(output / "audit.json", dict(status="passed", independent_networks=len(config["seeds"]),
        scalar_core_probes_replayed=scalar_probes, all_updates_replayed=True, frozen_pathways_verified=True,
        paired_uncertainty_recomputed=True, artifact_sha256=hashes))
    print(f"Binary audit passed: {len(config['seeds'])} networks, {scalar_probes} scalar core probes, all storage updates replayed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "src/results/binary_replication")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    audit(args.output)
