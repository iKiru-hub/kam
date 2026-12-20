"""Audit selection/test separation, replay states, and recompute paired summaries."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch

from experiments.followup_audit import estimate_check, triangular, unique_splits, verify_sources
from experiments.followup_common import ROOT, load_graded, sha256, write_json
from experiments.preprint_common import build_mtl, row_cosine, run_mtl, seed_value


def audit(output):
    config = json.loads((output / "config.json").read_text())
    selected = json.loads((output / "selected.json").read_text())
    history = json.loads((output / "history.json").read_text())
    opened = json.loads((output / "test_opened.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    verify_sources(output)
    assert selected["config_sha256"] == sha256(output / "config.json")
    assert selected["history_sha256"] == sha256(output / "history.json")
    assert opened["selected_sha256"] == sha256(output / "selected.json")
    frozen_time = datetime.fromisoformat(selected["frozen_at_utc"]).timestamp()
    assert frozen_time <= datetime.fromisoformat(opened["opened_at_utc"]).timestamp()
    assert len(history) == 1 + config["search"]["generations"] * config["search"]["population"]
    best = max(history, key=lambda record: record["score"])
    assert best["parameters"] == selected["parameters"]
    assert history[0]["parameters"] == {name: config["reference"][name] for name in config["bounds"]}
    for generation in range(config["search"]["generations"]):
        assert len([h for h in history if h["generation"] == generation]) == config["search"]["population"]
    for record in history:
        assert set(record["parameters"]) == set(config["bounds"])
        for name, value in record["parameters"].items():
            low, high = config["bounds"][name]
            assert low <= value <= high
        assert record["strict_count"] == sum(r["strict_count"] for r in record["per_rule"].values())
        assert record["score"] == record["strict_count"] + .25 * record["near_threshold_mean"]
    paired_inputs, hashes, dev_probes = {}, {}, {"reference": [], "selected": []}
    networks, scalar_probes = 0, 0
    maximum_errors = dict(cosine=0., alignment=0., mse=0.)
    threshold_disagreements = 0
    threshold_cases, count_shifts = [], []
    loads = np.array(config["checkpoint_loads"]) - 1
    for stage, sizes, seeds in (("development", [config["selection_size"]], config["development_seeds"]),
                                ("test", config["sizes"], config["test_seeds"])):
        for size in sizes:
            reduced = []
            direct_values, direct_errors = [], []
            for seed in seeds:
                folder = output / stage / f"ca1_{size}" / f"seed_{seed}"
                if stage == "test":
                    assert (folder / "autoencoder.pt").stat().st_mtime >= frozen_time
                evaluation = json.loads((folder / "evaluation.json").read_text())
                assert evaluation["selected_sha256"] == sha256(output / "selected.json")
                assert evaluation["arrays_sha256"] == sha256(folder / "arrays.npz")
                ae, inputs = load_graded(config, size, folder)
                unique_splits(inputs, config["active"])
                common = [inputs[name] for name in ("training", "validation", "patterns")]
                key = (stage, seed)
                if key in paired_inputs:
                    for a, b in zip(common, paired_inputs[key]):
                        np.testing.assert_array_equal(a, b)
                paired_inputs[key] = common
                with torch.no_grad():
                    direct, target = ae(torch.from_numpy(inputs["patterns"]), ca1=True)
                np.testing.assert_array_equal(direct.numpy(), inputs["direct_output"])
                np.testing.assert_array_equal(target.numpy(), inputs["instructions"])
                direct_values.append(float(row_cosine(inputs["patterns"], direct.numpy()).mean()))
                direct_errors.append(float(((inputs["patterns"]-direct.numpy())**2).mean(-1).mean()))
                with np.load(folder / "arrays.npz") as archive:
                    data = dict(archive)
                assert data["cosine"].shape == (4, config["patterns"], config["patterns"])
                assert not data["initial_memory"].any()
                for name in ("cosine", "alignment", "mse"):
                    triangular(data[name], config["patterns"])
                np.testing.assert_array_equal(data["projection"][0], data["projection"][1])
                np.testing.assert_array_equal(data["projection"][2], data["projection"][3])
                for c in range(4):
                    scalar_counts = []
                    parameters = config["reference"] if c < 2 else selected["parameters"]
                    memory = {**config["reference"], **parameters, "plasticity_rule": config["plasticity_rules"][c % 2]}
                    model = build_mtl(ae, memory, seed_value(seed, config["streams"]["projection"]))
                    np.testing.assert_array_equal(model.W_ei_ca3.detach().numpy(), data["projection"][c])
                    for t in range(config["patterns"]):
                        run_mtl(model, inputs["patterns"][t:t+1], learn=True)
                        for recording in model.recordings.values():
                            recording.clear()
                        if t + 1 in config["saved_memory_loads"]:
                            index = config["saved_memory_loads"].index(t+1)
                            np.testing.assert_array_equal(model.W_ca3_ca1.detach().numpy(), data["memory_checkpoints"][c, index])
                        if t + 1 in set(config["checkpoint_loads"]) | set(config["saved_memory_loads"]):
                            weights = model.W_ca3_ca1.detach().clone()
                            y, ca1, _ = run_mtl(model, inputs["patterns"][:t+1], learn=False)
                            assert torch.equal(weights, model.W_ca3_ca1)
                            actual = dict(cosine=row_cosine(inputs["patterns"][:t+1], y),
                                alignment=row_cosine(inputs["instructions"][:t+1], ca1),
                                mse=((inputs["patterns"][:t+1]-y)**2).mean(-1))
                            for name, value in actual.items():
                                maximum_errors[name] = max(maximum_errors[name], float(np.max(np.abs(value-data[name][c, t, :t+1]))))
                                np.testing.assert_allclose(value, data[name][c, t, :t+1], atol=1e-5, rtol=2e-5)
                            different = np.flatnonzero((actual["cosine"] >= config["cosine_threshold"]) !=
                                (data["cosine"][c, t, :t+1] >= config["cosine_threshold"]))
                            threshold_disagreements += len(different)
                            for j in different:
                                threshold_cases.append(dict(stage=stage, size=size, seed=seed, condition=c,
                                    load=t+1, memory=int(j), scalar_cosine=float(actual["cosine"][j]),
                                    batched_cosine=float(data["cosine"][c, t, j])))
                            if t + 1 in config["checkpoint_loads"]:
                                scalar_counts.append(int(np.sum(actual["cosine"] >= config["cosine_threshold"])))
                            scalar_probes += t+1
                            for recording in model.recordings.values():
                                recording.clear()
                    np.testing.assert_array_equal(model.W_ca3_ca1.detach().numpy(), data["final_memory"][c])
                    saved_counts = np.sum(data["cosine"][c, loads] >= config["cosine_threshold"], axis=-1)
                    delta = float(np.mean(scalar_counts) - np.mean(saved_counts))
                    if delta:
                        count_shifts.append(dict(stage=stage, size=size, seed=seed, condition=c,
                            network_checkpoint_mean_shift=delta, group_checkpoint_mean_shift=delta/len(seeds)))
                cosine = data["cosine"].astype(float)
                curve = np.nanmean(cosine, axis=-1)
                mse = np.nanmean(data["mse"].astype(float), axis=-1)
                count = np.sum(data["cosine"] >= config["cosine_threshold"], axis=-1)
                reduced.append(dict(immediate_cosine=np.diagonal(cosine, axis1=-2, axis2=-1).mean(-1),
                    final_cosine=curve[:, -1], load_average_cosine=curve.mean(-1),
                    checkpoint_count=count[:, loads].mean(-1), final_count=count[:, -1],
                    load_average_mse=mse.mean(-1), final_mse=mse[:, -1]))
                if stage == "development":
                    for regime, cs in (("reference", [0, 1]), ("selected", [2, 3])):
                        for c in cs:
                            dev_probes[regime].append(np.concatenate([data["cosine"][c, end, :end+1] for end in loads]))
                for name in ("autoencoder.pt", "inputs.npz", "arrays.npz"):
                    hashes[str((folder / name).relative_to(output))] = sha256(folder / name)
                networks += 1
            result = summary[stage][str(size)]
            estimate_check(result["direct_cosine"], direct_values)
            estimate_check(result["direct_mse"], direct_errors)
            for name in reduced[0]:
                values = np.stack([r[name] for r in reduced])
                for c, condition in enumerate(("reference/base", "reference/err2", "selected/base", "selected/err2")):
                    estimate_check(result["conditions"][condition][name], values[:, c])
                for c, rule in enumerate(("base", "err2")):
                    estimate_check(result["selected_minus_reference"][rule][name], values[:, c+2] - values[:, c])
                for c, regime in enumerate(("reference", "selected")):
                    estimate_check(result["error_minus_instruction"][regime][name], values[:, c*2+1] - values[:, c*2])
    for regime, record in (("reference", history[0]), ("selected", selected["development_metrics"])):
        probes = np.concatenate(dev_probes[regime]).astype(float)
        # Compare float32 threshold to float32 threshold consistently with raw data.
        count = int((np.concatenate(dev_probes[regime]) >= config["cosine_threshold"]).sum())
        tie = float(np.clip(((probes-.2)/.8-.90)/.05, 0, 1).mean())
        assert count == record["strict_count"]
        np.testing.assert_allclose(count + .25*tie, record["score"], atol=1e-6, rtol=0)
    write_json(output / "audit.json", dict(status="passed", pretrained_networks=networks,
        candidates_evaluated=len(history), selection_frozen_before_tests=True,
        scalar_core_probes_replayed=scalar_probes, all_storage_updates_replayed=True,
        all_network_summaries_and_paired_intervals_recomputed=True, maximum_scalar_batch_errors=maximum_errors,
        scalar_batch_threshold_disagreements=threshold_disagreements,
        threshold_edge_cases=threshold_cases, checkpoint_mean_roundoff_shifts=count_shifts, artifact_sha256=hashes))
    print(f"Retention audit passed: {len(history)} candidates, {networks} networks, {scalar_probes} scalar core probes.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "src/results/retention_validation")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    audit(args.output)
