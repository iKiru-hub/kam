"""Plot exploratory ablation dose responses from the saved 20 networks."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from scipy.stats import t

from experiments.ca1_ablation.run import decode_scores
from experiments.followup_common import ROOT


GROUP_SIZE = 8
DOSES = tuple(range(GROUP_SIZE + 1))
PERCENT = tuple(100 * dose / GROUP_SIZE for dose in DOSES)
GROUPS = ("Position-stable", "Cue-sensitive", "Balanced mixed")
COLORS = ("#23678c", "#9d3e51", "#60646c")
METRICS = ("position_error_bins", "cue_cosine_margin", "position_accuracy", "cue_accuracy")


def dose_scores(folder, seed, sites, repeats):
    with np.load(folder / f"seed_{seed}.npz") as a:
        ca1, weights, bias, gain = (a[k] for k in ("test_ca1", "weights", "bias", "gain"))
        pairs, means = a["pairs"], a["means"]
        args = [a[k] for k in ("test_input", "position_templates", "cue_templates")]
    if pairs.shape != (GROUP_SIZE, 2):
        raise ValueError(f"Expected {GROUP_SIZE} matched pairs")
    logits = ca1 @ weights.T + bias

    def score(cells):
        change = (means[cells] - ca1[..., cells]) @ weights[:, cells].T
        values = decode_scores(expit(gain * (logits + change)), *args, sites)
        values[0] *= -1  # Store circular error in its natural positive units.
        return values

    baseline = score(np.array([], dtype=int))
    scores = np.empty((len(GROUPS), len(DOSES), len(METRICS)))
    scores[:, 0] = baseline
    partial = np.zeros_like(scores[:, 1:])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 904]))
    for _ in range(repeats):
        order = pairs[rng.permutation(len(pairs))]
        # The complementary mixed subsets balance group membership at odd doses
        # as well as even doses, while replacing only whole cells on every probe.
        rows = np.arange(len(order))
        sides = (rows + rng.integers(2)) % 2
        first, second = order[rows, sides], order[rows, 1 - sides]
        for d, n in enumerate(DOSES[1:]):
            partial[0, d] += score(order[:n, 0])
            partial[1, d] += score(order[:n, 1])
            partial[2, d] += (score(first[:n]) + score(second[:n])) / 2
    scores[:, 1:] = partial / repeats
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "media/ca1_ablation/revised/full")
    parser.add_argument("--out", type=Path, default=ROOT / "media/ca1_ablation/revised/dose")
    args = parser.parse_args()
    settings = json.loads((args.archive.parent / "config.json").read_text())["settings"]
    summary = json.loads((args.archive / "summary.json").read_text())
    seeds = summary["seeds"]
    copies = 48
    data = np.stack([dose_scores(args.archive, seed, settings["track"]["cue_positions"], copies) for seed in seeds])

    # The intact results and both pure eight-cell endpoints must reproduce the locked analysis.
    for i, task in enumerate(("position", "cue")):
        values = summary["results"][task]
        sign = -1 if i == 0 else 1
        np.testing.assert_allclose(data[:, 0, 0, i], sign * np.array(values["intact"]["individual"]), atol=1e-12)
        for g, group in enumerate(("stable", "sensitive")):
            drop = np.array(values["drops"][group]["individual"])
            np.testing.assert_allclose(data[:, g, -1, i], data[:, 0, 0, i] - sign * drop, atol=1e-12)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "dose_source_data.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "group", "cells_replaced", "percent_of_group", *METRICS])
        for s, seed in enumerate(seeds):
            for g, group in enumerate(GROUPS):
                for d, dose in enumerate(DOSES):
                    writer.writerow([seed, group, dose, PERCENT[d], *data[s, g, d]])
    mean = data.mean(axis=0)
    error = t.ppf(.975, len(seeds) - 1) * data.std(axis=0, ddof=1) / np.sqrt(len(seeds))
    with (args.out / "dose_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "cells_replaced", "percent_of_group", "metric", "mean", "ci95_low", "ci95_high"])
        for g, group in enumerate(GROUPS):
            for d, dose in enumerate(DOSES):
                for m, metric in enumerate(METRICS):
                    y, e = mean[g, d, m], error[g, d, m]
                    writer.writerow([group, dose, PERCENT[d], metric, y, y-e, y+e])

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6), layout="constrained", sharex=True)
    axes[0, 0].set_title("Position readout", loc="left", fontweight="bold")
    axes[0, 1].set_title("Cue readout", loc="left", fontweight="bold")
    labels = ("Circular error (bins) ↓", "Correct-cue cosine margin ↑",
              "Exact position accuracy (%) ↑", "Cue identity accuracy (%) ↑")
    for m, (ax, label) in enumerate(zip(axes.flat, labels)):
        scale = 100 if m >= 2 else 1
        ax.axhline(scale*mean[0, 0, m], color=".6", linestyle=":", linewidth=1)
        for g, (group, color, marker) in enumerate(zip(GROUPS, COLORS, ("o", "s", "^"))):
            y = mean[g, :, m]
            e = error[g, :, m]
            # Keep displayed intervals inside the metric's possible range.
            lower = -1 if m == 1 else 0
            upper = 25 if m == 0 else 1
            shown = np.array([y - np.maximum(y - e, lower), np.minimum(y + e, upper) - y])
            ax.errorbar(PERCENT, scale*y, yerr=scale*shown, label=group, color=color,
                        marker=marker, markersize=4, capsize=2, linewidth=1.4)
        ax.set(ylabel=label, xticks=PERCENT, xticklabels=[f"{v:g}" for v in PERCENT])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.17)
    for ax in axes[1]:
        ax.set_xlabel("Percent of the 8-cell group replaced")
    handles, legend = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(args.out / "selective_degradation.png", dpi=180)
    fig.savefig(args.out / "selective_degradation.pdf")
    plt.close(fig)
    print(f"{len(seeds)} seeds, {copies} nested subsets per group; locked endpoints verified.")


if __name__ == "__main__":
    main()
