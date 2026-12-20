"""Summarize manuscript readouts directly from saved or regenerated experiments."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch


def summarize(root):
    data = torch.load(root / "binary/panel_data.pt", weights_only=True, map_location="cpu")
    replay = data["retention"]["cosine_replay"].numpy()
    summary = {"immediate_reconstruction": {
        rule: float(data[rule]["cosine_replay"].mean()) for rule in ("random", "encoder")},
        "reconstruction_by_later_writes": {lag: float(replay.diagonal(lag).mean())
                                           for lag in (0, 10, 50, 100)}}
    with np.load(root / "preprint/figure_2/arrays.npz") as maps:
        rule = maps["plasticity_rules"].tolist().index("base")
        schedules = maps["schedule_conditions"].tolist()
        changed = maps["cue_changed"][rule, :, schedules.index("swap")]
        summary["exchange_boundary_similarity"] = {
            name: float(maps["transition_similarity"][rule, :, index][changed].mean())
            for index, name in enumerate(schedules)}
        summary["appendix_reconstruction"] = {
            str(rule_name): {
                str(condition): float(maps["compatibility_cosine"][r, :, c].mean())
                for c, condition in enumerate(maps["compatibility_conditions"])
            } for r, rule_name in enumerate(maps["plasticity_rules"])}
    with (root / "preprint/figure4_parameter_sensitivity/source_data.csv").open() as stream:
        sweep = list(csv.DictReader(stream))
    summary["reference_clean_cosine"] = {
        rule: float(np.mean([float(row["clean_fidelity"]) for row in sweep
                             if row["rule"] == rule and row["parameter"] == "alpha"
                             and float(row["factor"]) == 1]))
        for rule in ("base", "err2")}
    dropout = root / "preprint/figure_3"
    track = json.loads((dropout / "config.json").read_text())["track"]
    modality_size = track["size"] // 2
    with np.load(dropout / "arrays.npz") as arrays:
        normal = arrays["key_modes"].tolist().index("normal")
        removed = np.rint(arrays["fractions"] * modality_size).astype(int)
        # Average repeated masks within seed, then average the independent seeds.
        accuracy = arrays["mec_position_accuracy"][:, :, normal].mean(axis=-1, dtype=float)
        summary["position_accuracy"] = {
            str(rule): dict(zip(map(int, removed), per_seed.mean(axis=0).tolist()))
            for rule, per_seed in zip(arrays["plasticity_rules"], accuracy)
        }

    retention = root / "retention_evolution"
    config = json.loads((retention / "config.json").read_text())
    counts = {}
    for rule in config["plasticity_rules"]:
        with np.load(retention / rule / "optimized/arrays.npz") as arrays:
            quality = arrays["quality"]
            if quality.shape[1:] != (config["patterns"], config["patterns"]):
                raise ValueError(f"{rule}: retention matrix differs from the configured load")
            if not np.isfinite(quality[:, -1]).all():
                raise ValueError(f"{rule}: missing final recall measurements")
            counts[rule] = (quality[:, -1] >= config["threshold"]).sum(axis=1).tolist()
    summary[f"high_fidelity_after_{config['patterns']}_writes"] = counts
    binary_replication = root / "binary_replication/summary.json"
    if binary_replication.exists():
        report = json.loads(binary_replication.read_text())
        summary["binary_independent_pretraining"] = {
            "networks": report["networks"],
            "direct_binary_instruction_cosine": report["direct"]["direct_binary_cosine"]["mean"],
            "immediate_reconstruction": {rule: values["immediate_cosine"]["mean"] for rule, values in report["conditions"].items()},
            "exact_immediate_retrieval_fraction": {rule: values["immediate_exact_fraction"]["mean"] for rule, values in report["conditions"].items()},
            "paired_encoder_minus_random": {key: value for key, value in report["paired"]["encoder_minus_random_immediate_cosine"].items() if key != "individual"},
        }
    validation = root / "retention_validation/summary.json"
    if validation.exists():
        report = json.loads(validation.read_text())
        summary["validated_shared_retention"] = {
            "selected_parameters": json.loads((root / "retention_validation/selected.json").read_text())["parameters"],
            "test": {size: {
                "checkpoint_counts": {condition: value["checkpoint_count"]["mean"] for condition, value in result["conditions"].items()},
                "final_counts": {condition: value["final_count"]["mean"] for condition, value in result["conditions"].items()},
                "paired_checkpoint_improvement": {rule: {key: value for key, value in metrics["checkpoint_count"].items() if key != "individual"} for rule, metrics in result["selected_minus_reference"].items()},
            } for size, result in report["test"].items()},
        }
    return summary


if __name__ == "__main__":
    results, output = map(Path, sys.argv[1:])
    report = json.dumps(summarize(results), indent=2, allow_nan=False)
    output.write_text(report + "\n")
    print(report)
