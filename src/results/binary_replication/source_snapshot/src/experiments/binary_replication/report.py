"""Summarize binary replication at the independent-network level and plot."""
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


def load(output):
    config = json.loads((output / "config.json").read_text())
    records = []
    for seed in config["seeds"]:
        folder = output / f"seed_{seed}"
        with np.load(folder / "inputs.npz") as data:
            inputs = {name: data[name] for name in ("direct_graded_cosine", "direct_graded_thresholded_cosine", "direct_binary_cosine")}
        with np.load(folder / "arrays.npz") as data:
            arrays = {name: data[name] for name in ("cosine", "alignment", "exact", "target_null_cosine", "output_null_cosine", "scalar_fallback_counts")}
        records.append(dict(seed=seed, inputs=inputs, arrays=arrays,
                            complete=json.loads((folder / "complete.json").read_text())))
    return config, records


def summarize(output, config, records):
    report = dict(networks=len(records), seeds=config["seeds"], failed_seeds=[], direct={}, conditions={}, paired={})
    rows, curves = [], []
    for name in ("direct_graded_cosine", "direct_graded_thresholded_cosine", "direct_binary_cosine"):
        report["direct"][name] = network_estimate([r["inputs"][name].mean() for r in records])
    immediate, exact, final = [], [], []
    for c, condition in enumerate(config["storage"]["conditions"]):
        means = {name: [] for name in ("immediate_cosine", "immediate_exact_fraction", "final_cosine", "final_alignment", "output_count_null", "target_count_null")}
        ages = {str(age): [] for age in (0, 10, 50, 100, 500, config["patterns"]-1) if age < config["patterns"]}
        for r in records:
            a = r["arrays"]
            cosine, alignment = a["cosine"][c], a["alignment"][c]
            value = dict(immediate_cosine=float(np.diag(cosine).mean()),
                immediate_exact_fraction=float(np.diag(a["exact"][c]).mean()),
                final_cosine=float(cosine[-1].mean()), final_alignment=float(alignment[-1].mean()),
                output_count_null=float(a["output_null_cosine"][c].mean()), target_count_null=float(a["target_null_cosine"].mean()))
            for name in means:
                means[name].append(value[name])
            for age in ages:
                ages[age].append(float(np.diagonal(cosine, offset=-int(age)).mean()))
            rows.append(dict(seed=r["seed"], condition=condition, **value,
                direct_binary_cosine=float(r["inputs"]["direct_binary_cosine"].mean()),
                graded_diagnostic_cosine=float(r["inputs"]["direct_graded_cosine"].mean()),
                validation_mse=r["complete"]["validation_mse"]))
            for t, (cos, align) in enumerate(zip(np.nanmean(cosine, axis=-1), np.nanmean(alignment, axis=-1))):
                curves.append(dict(seed=r["seed"], condition=condition, load=t+1, mean_cosine=float(cos), mean_alignment=float(align)))
        report["conditions"][condition] = {name: network_estimate(values) for name, values in means.items()}
        report["conditions"][condition]["reconstruction_by_age"] = {age: network_estimate(values) for age, values in ages.items()}
        immediate.append(np.array(means["immediate_cosine"]))
        exact.append(np.array(means["immediate_exact_fraction"]))
        final.append(np.array(means["final_cosine"]))
    report["paired"]["encoder_minus_random_immediate_cosine"] = network_estimate(immediate[1] - immediate[0])
    report["paired"]["encoder_minus_random_immediate_exact_fraction"] = network_estimate(exact[1] - exact[0])
    report["paired"]["encoder_minus_random_final_cosine"] = network_estimate(final[1] - final[0])
    direct = np.array([r["inputs"]["direct_binary_cosine"].mean() for r in records])
    report["paired"]["encoder_immediate_minus_direct_binary"] = network_estimate(immediate[1] - direct)
    report["validation_mse"] = network_estimate([r["complete"]["validation_mse"] for r in records])
    report["pretrained_gains"] = {name: network_estimate([r["complete"]["learned_gains"][name] for r in records])
                                  for name in ("is_beta", "ecout_beta")}
    write_json(output / "summary.json", report)
    for filename, values in (("source_data.csv", rows), ("load_curves.csv", curves)):
        with (output / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    return report


def points(ax, values, labels, color="#705989", ci=True):
    for x, group in enumerate(values):
        group = np.asarray(group, dtype=float)
        ax.scatter(x + np.linspace(-.12, .12, len(group)), group, s=13, alpha=.65, color=color)
        estimate = network_estimate(group)
        error = estimate["ci95"][1] - estimate["mean"] if ci and estimate["ci95"] else (estimate["sem"] or 0.)
        ax.errorbar(x, estimate["mean"], yerr=error, fmt="o", color="black", ms=4, capsize=3)
    ax.set_xticks(range(len(labels)), labels)


def plot(output, config, records):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8), layout="constrained")
    colors = ["#777777", "#76539b"]
    labels = ["Random instruction", "Encoder instruction"]
    exact = [np.array([np.diag(r["arrays"]["exact"][c]).mean() for r in records]) for c in range(2)]
    points(axes[0, 0], exact, ["Random", "Encoder"])
    axes[0, 0].set(title="A  Immediate instruction retrieval", ylabel="Fraction exactly retrieved", ylim=(0, 1.05))
    direct = [[r["inputs"][name].mean() for r in records] for name in ("direct_graded_cosine", "direct_binary_cosine")]
    immediate = [np.array([np.diag(r["arrays"]["cosine"][c]).mean() for r in records]) for c in range(2)]
    points(axes[0, 1], direct + immediate, ["Graded\ndirect", "Binary\ndirect", "Random\nrecall", "Encoder\nrecall"], ci=False)
    for c, x in enumerate((2, 3)):
        null = network_estimate([r["arrays"]["output_null_cosine"][c].mean() for r in records])
        axes[0, 1].errorbar(x, null["mean"], yerr=null["sem"], fmt="x", color="#ca6737", ms=7, capsize=3)
    target = np.mean([r["arrays"]["target_null_cosine"].mean() for r in records])
    axes[0, 1].axhline(target, color="#ca6737", ls=":", label="Target-count null")
    axes[0, 1].set(title="B  Direct mapping and immediate recall", ylabel="Reconstruction cosine", ylim=(0, 1.05))
    axes[0, 1].legend(fontsize=7)
    load = np.arange(1, config["patterns"] + 1)
    age = np.arange(config["patterns"])
    age_curves = []
    for c in range(2):
        matrices = [r["arrays"]["cosine"][c] for r in records]
        curves = np.stack([np.nanmean(matrix, axis=-1) for matrix in matrices])
        band(axes[0, 2], load, curves, color=colors[c], label=labels[c])
        by_age = np.stack([[np.diagonal(matrix, offset=-a).mean() for a in age] for matrix in matrices])
        age_curves.append(by_age)
        band(axes[1, 0], age, by_age, color=colors[c], label=labels[c])
        align = np.stack([[np.diagonal(r["arrays"]["alignment"][c], offset=-a).mean() for a in age] for r in records])
        band(axes[1, 1], age, align, color=colors[c], label=labels[c])
    axes[0, 2].set(title="C  Recall as storage continues", xlabel="Patterns stored", ylabel="Mean reconstruction cosine", ylim=(0, 1.05))
    axes[0, 2].legend(fontsize=7)
    axes[1, 0].set(title="D  Reconstruction by memory age", xlabel="Subsequent storage events", ylabel="Mean reconstruction cosine", ylim=(0, 1.05), xscale="symlog")
    axes[1, 1].set(title="E  Instruction alignment by age", xlabel="Subsequent storage events", ylabel="Mean CA1 instruction cosine", ylim=(0, 1.05), xscale="symlog")
    for ax in (axes[1, 0], axes[1, 1]):
        ax.set_xlim(0, config["patterns"])
        ax.set_xticks([0, 10, 100, 1000], ["0", "10", "100", "1000"])
    points(axes[1, 2], [immediate[1]-immediate[0],
        age_curves[1][:, 10]-age_curves[0][:, 10],
        age_curves[1][:, 100]-age_curves[0][:, 100],
        np.array([r["arrays"]["cosine"][1, -1].mean()-r["arrays"]["cosine"][0, -1].mean() for r in records])],
        ["Immediate", "Age 10", "Age 100", "Final\nload"])
    axes[1, 2].axhline(0, color=".5", lw=.8)
    axes[1, 2].set(title="F  Paired reconstruction differences", ylabel="Encoder minus random cosine")
    fig.suptitle(f"Independent binary pretraining | CA1 = 512 | {len(records)} networks | {config['patterns']} storage events", fontsize=12)
    for suffix in ("pdf", "png", "svg"):
        fig.savefig(output / f"binary_replication.{suffix}", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "src/results/binary_replication")
    p.add_argument("--figure-output", type=Path)
    args = p.parse_args()
    config, records = load(args.output)
    summarize(args.output, config, records)
    figure_output = args.figure_output or args.output
    figure_output.mkdir(parents=True, exist_ok=True)
    plot(figure_output, config, records)
    print(args.output)


if __name__ == "__main__":
    main()
