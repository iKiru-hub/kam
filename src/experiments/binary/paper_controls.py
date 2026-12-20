"""Recompute the post-hoc binary assignment controls from archived networks."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torch

from experiments.followup_common import network_estimate


REPLACEMENTS = (0, 6, 16, 32, 48, 64)
ENCODER = "#6b4795"
CONTROL = "#b26133"
INK = "#263247"


def cosine(target, output):
    norm = np.sqrt(target.sum(axis=1) * output.sum(axis=1))
    return (target * output).sum(axis=1) / np.maximum(norm, 1e-12)


def storage_margins(keys, instructions, start, alpha):
    """Minimum instructed minus maximum uninstructed score on each intact probe."""
    weights = start.copy()
    margins = np.empty(len(keys))
    for i, (key, chosen) in enumerate(zip(keys, instructions)):
        weights[chosen] = (1 - alpha) * weights[chosen] + alpha * key
        scores = weights[:, key].sum(axis=1)
        margins[i] = scores[chosen].min() - scores[~chosen].max()
    return margins


def evaluate(folder, config, seed):
    with np.load(folder / "inputs.npz") as archive:
        targets = archive["patterns"].astype(float)
        projection = archive["projection"]
        initial = archive["initial_memory"].astype(float)
        instructions = archive["instructions"][config["storage"]["conditions"].index("encoder")].astype(bool)
        archived_output = archive["direct_binary_output"] >= .5
        archived_cosine = archive["direct_binary_cosine"]
    k = config["network"]["ca3_k"]
    assert config["network"]["ca1_k"] == max(REPLACEMENTS)
    assert np.unique(projection[projection > 0]).size == 1
    counts = targets @ (projection > 0).T
    ranks = np.argsort(-counts, axis=1, kind="stable")[:, :k]
    keys = np.zeros_like(counts, dtype=bool)
    np.put_along_axis(keys, ranks, True, axis=1)
    alpha = config["storage"]["alpha"] * config["storage"]["salience"]
    state = torch.load(folder / "initial.pt", map_location="cpu", weights_only=True)["state_dict"]
    decoder = state["ecout_ca1"].numpy().astype(float)

    # A nonzero cyclic shift deranges the cue-to-instruction assignment while
    # preserving the entire collection of encoder-derived ensembles and outputs.
    shift = int(np.random.default_rng(seed).integers(1, len(targets)))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 17122026]))
    dropped = np.stack([rng.permutation(np.flatnonzero(row)) for row in instructions])
    inserted = np.stack([rng.permutation(np.flatnonzero(~row))[:max(REPLACEMENTS)] for row in instructions])
    split = config["track"]["n_space"]
    null_ranks = [rng.random((len(targets), width)).argsort(axis=1).argsort(axis=1)
                  for width in (split, targets.shape[1] - split)]
    rows = np.arange(len(targets))[:, None]

    def score(ensemble, condition, replaced):
        margins = storage_margins(keys, ensemble, initial, alpha)
        if margins.min() <= 0:
            raise RuntimeError(f"Exact immediate retrieval was not verified for seed {seed}, {condition}, {replaced}")
        # Positive decoder gain and threshold 0.5 reduce decoding to the sign of the logit.
        output = ensemble @ decoder.T >= 0
        if condition == "aligned":
            np.testing.assert_array_equal(output, archived_output)
            np.testing.assert_allclose(cosine(targets, output), archived_cosine, atol=3e-7)
        matched = np.concatenate([
            rank < part.sum(axis=1, keepdims=True)
            for rank, part in zip(null_ranks, np.split(output, [split], axis=1))
        ], axis=1)
        return dict(seed=seed, condition=condition, cells_replaced=replaced,
                    reconstruction=float(cosine(targets, output).mean()),
                    output_count_null=float(cosine(targets, matched).mean()),
                    exact_fraction=float(np.mean(margins > 0)),
                    minimum_margin=float(margins.min()),
                    shift=shift if condition == "shuffled" else None)

    records = [score(np.roll(instructions, shift, axis=0), "shuffled", None)]
    for count in REPLACEMENTS:
        ensemble = instructions.copy()
        ensemble[rows, dropped[:, :count]] = False
        ensemble[rows, inserted[:, :count]] = True
        assert np.all(ensemble.sum(axis=1) == max(REPLACEMENTS))
        assert np.all((ensemble & instructions).sum(axis=1) == max(REPLACEMENTS) - count)
        records.append(score(ensemble, "corruption" if count else "aligned", count))
    return records


def summarise(records, config):
    def group(condition, count):
        rows = [r for r in records if r["condition"] == condition and r["cells_replaced"] == count]
        return dict(reconstruction=network_estimate([r["reconstruction"] for r in rows]),
                    output_count_null=network_estimate([r["output_count_null"] for r in rows]),
                    paired_minus_null=network_estimate([r["reconstruction"] - r["output_count_null"] for r in rows]),
                    exact_fraction=network_estimate([r["exact_fraction"] for r in rows]),
                    minimum_margin=min(r["minimum_margin"] for r in rows))

    replacement = {str(n): group("corruption" if n else "aligned", n) for n in REPLACEMENTS}
    shuffled = group("shuffled", None)
    matched_minus_shuffled = np.array(replacement["0"]["reconstruction"]["individual"]) - shuffled["reconstruction"]["individual"]
    return dict(design="Retrospective controls on archived binary replication networks",
                seeds=config["seeds"], probes_per_network=config["patterns"],
                write_rate=config["storage"]["alpha"], replacement=replacement, shuffled=shuffled,
                aligned_minus_shuffled=network_estimate(matched_minus_shuffled))


def save_figure(fig, output, stem):
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(output / f"{stem}.{suffix}", dpi=200)
    plt.close(fig)


def draw_pathways(output):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 1.65), layout="constrained")
    for ax, title in zip(axes, ("Storage · one instructed update", "Recall · intact cue, frozen weights")):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.text(.02, .92, title, weight="bold", color=INK, fontsize=11, va="top")

    def box(ax, x, y, label, colour=INK):
        ax.add_patch(FancyBboxPatch((x-.097, y-.103), .194, .206,
                     boxstyle="round,pad=.012,rounding_size=.025",
                     facecolor="white", edgecolor=colour, linewidth=1.15))
        ax.text(x, y, label, fontsize=9, ha="center", va="center", color=colour)

    def arrow(ax, start, end, colour=INK, **props):
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(
            arrowstyle="-|>", color=colour, lw=1.2, shrinkA=0, shrinkB=0, **props))

    store, recall = axes
    box(store, .12, .55, "EC input")
    box(store, .45, .55, "CA3 key")
    box(store, .83, .55, "CA3–CA1 weights", ENCODER)
    box(store, .45, .18, "CA1 instruction", ENCODER)
    arrow(store, (.23, .55), (.34, .55))
    arrow(store, (.56, .55), (.72, .55))
    arrow(store, (.16, .43), (.34, .19), ENCODER, connectionstyle="angle3,angleA=-90,angleB=0")
    store.text(.23, .36, "encoder", fontsize=8, color=ENCODER)
    arrow(store, (.56, .18), (.83, .43), ENCODER, connectionstyle="angle3,angleA=0,angleB=90")

    for x, label in zip((.12, .37, .62, .87), ("Same EC cue", "CA3 key", "CA1 ensemble", "EC output")):
        box(recall, x, .55, label, ENCODER if x == .62 else INK)
    for x in (.12, .37, .62):
        arrow(recall, (x+.11, .55), (x+.14, .55))
    recall.text(.50, .33, "written association", fontsize=8, ha="center", color=INK)
    recall.text(.75, .33, "fixed decoder", fontsize=8, ha="center", color=INK)
    save_figure(fig, output, "binary_pathways")


def draw_controls(output, report):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.8, 3.2), layout="constrained",
                              gridspec_kw={"width_ratios": [1, 1.45]})
    aligned = report["replacement"]["0"]["reconstruction"]
    shuffled = report["shuffled"]["reconstruction"]
    for i, (left, right) in enumerate(zip(aligned["individual"], shuffled["individual"])):
        offset = (i - 4.5) * .023
        a.plot([offset, 1 + offset], [left, right], "o-", color=ENCODER, alpha=.30, ms=3, lw=.7)
    a.plot([0, 1], [aligned["mean"], shuffled["mean"]], "o-", color=INK, lw=1.6, ms=5)
    a.set(xticks=[0, 1], xticklabels=["Matched", "Shuffled"], xlim=(-.28, 1.28),
          title="A  Same ensembles, different assignment")
    points = [report["replacement"][str(n)] for n in REPLACEMENTS]
    for key, label, colour, marker in [
        ("reconstruction", "Reconstruction", ENCODER, "o"),
        ("output_count_null", "Output-count null", CONTROL, "x"),
    ]:
        estimates = [point[key] for point in points]
        means = [e["mean"] for e in estimates]
        error = [e["ci95"][1] - e["mean"] if e["ci95"] else 0 for e in estimates]
        b.errorbar(REPLACEMENTS, means, yerr=error, fmt=f"{marker}-",
                   color=colour, lw=1.5, ms=5, capsize=3, label=label)
    b.set(xlabel="Instructed cells replaced (out of 64)", xticks=REPLACEMENTS,
          title="B  Increasing substitution of instructed cells")
    b.legend(loc="upper right", fontsize=8, frameon=False)
    for ax in (a, b):
        ax.set(ylim=(0, .9), ylabel="Reconstruction cosine")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
    save_figure(fig, output, "binary_assignment_controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Binary replication archive")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.input / "config.json").read_text())
    records = [row for seed in config["seeds"] for row in evaluate(args.input / f"seed_{seed}", config, seed)]
    report = summarise(records, config)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "assignment_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.output / "assignment_source_data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"})
    draw_pathways(args.output)
    draw_controls(args.output, report)
    print(f"Verified exact retrieval for {len(records)*config['patterns']:,} immediate probes in assignment controls.")


if __name__ == "__main__":
    main()
