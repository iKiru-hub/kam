"""Network-level reference-versus-selected summaries and supplementary figure."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.followup_common import ROOT, network_estimate, write_json
from experiments.population_size.run import band

NAMES = ["reference/base", "reference/err2", "selected/base", "selected/err2"]
LABELS = ["Reference: instruction", "Reference: error", "Selected: instruction", "Selected: error"]
COLORS = ["#356b9c", "#b95036", "#356b9c", "#b95036"]


def load(output, config, stage, size):
    seeds = config["development_seeds"] if stage == "development" else config["test_seeds"]
    records = []
    for seed in seeds:
        folder = output / stage / f"ca1_{size}" / f"seed_{seed}"
        with np.load(folder / "arrays.npz") as data:
            arrays = {name: data[name] for name in ("cosine", "alignment", "mse")}
        with np.load(folder / "inputs.npz") as data:
            patterns, direct = data["patterns"], data["direct_output"]
            direct_cosine = np.sum(patterns * direct, axis=-1) / np.maximum(np.linalg.norm(patterns, axis=-1) * np.linalg.norm(direct, axis=-1), 1e-12)
            direct_mse = ((patterns - direct) ** 2).mean(-1)
        arrays.update(seed=seed, direct_cosine=direct_cosine, direct_mse=direct_mse)
        records.append(arrays)
    return records


def summarize(output, config, summary_output=None):
    report, rows = {"development": {}, "test": {}}, []
    loads = np.array(config["checkpoint_loads"]) - 1
    all_test = {}
    for stage, sizes in (("development", [config["selection_size"]]), ("test", config["sizes"])):
        for size in sizes:
            records = load(output, config, stage, size)
            cosine = np.stack([r["cosine"] for r in records])
            mse = np.stack([r["mse"] for r in records])
            curves = np.nanmean(cosine, axis=-1)
            mse_curves = np.nanmean(mse, axis=-1)
            counts = np.sum(cosine >= config["cosine_threshold"], axis=-1)
            values = dict(
                immediate_cosine=np.diagonal(cosine, axis1=-2, axis2=-1).mean(-1),
                final_cosine=curves[:, :, -1], load_average_cosine=curves.mean(-1),
                checkpoint_count=counts[:, :, loads].mean(-1), final_count=counts[:, :, -1],
                load_average_mse=mse_curves.mean(-1), final_mse=mse_curves[:, :, -1])
            result = dict(
                direct_cosine=network_estimate([r["direct_cosine"].mean() for r in records]),
                direct_mse=network_estimate([r["direct_mse"].mean() for r in records]),
                conditions={}, selected_minus_reference={}, error_minus_instruction={})
            for c, condition in enumerate(NAMES):
                result["conditions"][condition] = {name: network_estimate(value[:, c]) for name, value in values.items()}
                for s, record in enumerate(records):
                    for t in range(config["patterns"]):
                        rows.append(dict(stage=stage, size=size, seed=record["seed"], condition=condition,
                            load=t+1, mean_cosine=float(curves[s, c, t]), mean_mse=float(mse_curves[s, c, t]),
                            high_fidelity_count=int(counts[s, c, t]), direct_cosine=float(record["direct_cosine"].mean())))
            for r, rule in enumerate(config["plasticity_rules"]):
                result["selected_minus_reference"][rule] = {
                    name: network_estimate(value[:, r+2] - value[:, r]) for name, value in values.items()}
            for r, regime in enumerate(("reference", "selected")):
                result["error_minus_instruction"][regime] = {
                    name: network_estimate(value[:, 2*r+1] - value[:, 2*r]) for name, value in values.items()}
            report[stage][str(size)] = result
            if stage == "test":
                all_test[size] = dict(records=records, values=values, counts=counts, curves=curves, mse_curves=mse_curves)
    summary_output = output if summary_output is None else summary_output
    write_json(summary_output / "summary.json", report)
    with (summary_output / "source_data.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return all_test


def plot(output, config, data):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.0), layout="constrained")
    x = np.arange(1, config["patterns"] + 1)
    for s, size in enumerate(config["sizes"]):
        record = data[size]
        for c, name in enumerate(NAMES):
            style = "--" if c < 2 else "-"
            band(axes[0, s], x, record["counts"][:, c], color=COLORS[c], ls=style, label=LABELS[c])
            band(axes[1, s], x, record["curves"][:, c], color=COLORS[c], ls=style)
        direct = np.array([r["direct_cosine"].mean() for r in record["records"]])
        band(axes[1, s], x, np.repeat(direct[:, None], len(x), axis=-1), color=".4", ls=":")
        axes[0, s].set(title=f"{'ABC'[s]}  CA1 = {size}", xlabel="Patterns stored", ylabel="Count with cosine ≥ 0.96", ylim=(-3, 203))
        axes[1, s].set(title=f"{'DEF'[s]}  Continuous reconstruction", xlabel="Patterns stored", ylabel="Mean output–target cosine", ylim=(0, 1.03))
        for c in range(4):
            band(axes[2, s], x, record["mse_curves"][:, c], color=COLORS[c], ls="--" if c < 2 else "-")
        direct_mse = np.array([r["direct_mse"].mean() for r in record["records"]])
        band(axes[2, s], x, np.repeat(direct_mse[:, None], len(x), axis=-1), color=".4", ls=":")
        axes[2, s].set(title=f"{'GHI'[s]}  Reconstruction error", xlabel="Patterns stored", ylabel="Mean squared error", ylim=(0, None))
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("One shared vector selected at CA1 = 50 | 10 new test networks per size", fontsize=12)
    for suffix in ("pdf", "png", "svg"):
        fig.savefig(output / f"retention_validation.{suffix}", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "src/results/retention_validation")
    p.add_argument("--figure-output", type=Path)
    args = p.parse_args()
    config = json.loads((args.output / "config.json").read_text())
    data = summarize(args.output, config)
    figure_output = args.figure_output or args.output
    figure_output.mkdir(parents=True, exist_ok=True)
    plot(figure_output, config, data)
    print(args.output)


if __name__ == "__main__":
    main()
