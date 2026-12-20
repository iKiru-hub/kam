"""Run or replot the graded CA1-size sweep, independently of reference assays.

Run from the root with PYTHONPATH=src python -m experiments.population_size.run.
The saved config is written before training, and completed runs can be resumed
only with the identical config and implementation. Pilot output is separate.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from core import functions
from experiments.preprint_common import (
    build_mtl, row_cosine, run_mtl, seed_value, sparse_patterns, train_autoencoder,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).with_name("config.json")
LABELS = {"base": "Instruction-driven", "err2": "Error-driven"}
COLORS = {"base": "#356b9c", "err2": "#b95036"}


def datasets(config, seed):
    rng = np.random.default_rng(seed_value(seed, config["streams"]["data"]))
    training, seen = sparse_patterns(config["training_patterns"], config["dimension"], config["active"], rng)
    validation, seen = sparse_patterns(config["validation_patterns"], config["dimension"], config["active"], rng, seen)
    patterns, _ = sparse_patterns(config["patterns"], config["dimension"], config["active"], rng, seen)
    return training, validation, patterns


def size_settings(config, size):
    settings = copy.deepcopy(config)
    count = size * config["ca1_fraction"]
    if not float(count).is_integer() or not 1 <= count < size:
        raise ValueError("CA1 size times target fraction must be an integer in [1, size)")
    settings["autoencoder"].update(latent_dimension=size, latent_active=int(count))
    return settings


def frozen_probe(model, patterns):
    """Batched form of the existing no-swap, bias-free MTL retrieval pathway.

    No instruction enters the recalled response and no weights are assigned.
    Equivalence with sequential core-model probes is checked in test_run.py.
    """
    if model._num_swaps_ca1 or model._num_swaps_ca3 or model.is_bias:
        raise ValueError("This assay requires bias-free models without swaps")
    model.pause_lr()
    with torch.no_grad():
        inputs = torch.as_tensor(patterns, dtype=torch.float32)
        keys = functions.sparsemoid(inputs @ model.W_ei_ca3.T,
                                   K=model._K_ca3, beta=model._beta_ca3)
        ca1 = functions.sparsemoid(keys @ model.W_ca3_ca1.T,
                                  K=model._K_ca1, beta=model._beta_ca1)
        output = torch.sigmoid(model._beta_eo * (ca1 @ model.W_ca1_eo.T))
    return output.numpy(), ca1.numpy(), keys.numpy()


def retention(model, patterns, instructions):
    n = len(patterns)
    cosine = np.full((n, n), np.nan, dtype=np.float32)
    alignment = cosine.copy()
    mse = cosine.copy()
    for event in range(n):
        run_mtl(model, patterns[event:event + 1], learn=True)
        for recording in model.recordings.values():
            recording.clear()
        before = {name: p.detach().clone() for name, p in model.state_dict().items()}
        output, ca1, _ = frozen_probe(model, patterns[:event + 1])
        if any(not torch.equal(p, before[name]) for name, p in model.state_dict().items()):
            raise RuntimeError("Frozen probes altered model weights")
        cosine[event, :event + 1] = row_cosine(patterns[:event + 1], output)
        alignment[event, :event + 1] = row_cosine(instructions[:event + 1], ca1)
        mse[event, :event + 1] = ((patterns[:event + 1] - output) ** 2).mean(axis=-1)
    return cosine, alignment, mse


def replicate(config, size, seed, folder):
    start = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    settings = size_settings(config, size)
    training, validation, patterns = datasets(config, seed)
    ae, validation_mse = train_autoencoder(
        training, validation, settings, seed_value(seed, config["streams"]["pretraining"]))
    ae.requires_grad_(False)
    with torch.no_grad():
        direct, instructions = ae(torch.from_numpy(patterns), ca1=True)
    direct, instructions = direct.numpy(), instructions.numpy()
    torch.save(ae.state_dict(), folder / "autoencoder.pt")
    projection_seed = seed_value(seed, config["streams"]["projection"])
    # The existing graded reference memory is zero, so its independent RNG
    # stream is recorded but consumes no draws. No random instructions are used.
    models = [build_mtl(ae, {**config["memory"], "plasticity_rule": rule}, projection_seed)
              for rule in config["plasticity_rules"]]
    reference = models[0].state_dict()
    if any(not torch.equal(p, reference[name])
           for model in models[1:] for name, p in model.state_dict().items()):
        raise RuntimeError("Conditions did not share identical initial model weights")
    # Check scalar/batch agreement on held-out inputs at every size and seed.
    for model in models:
        batched = frozen_probe(model, patterns[:3])
        sequential = run_mtl(model, patterns[:3], learn=False)
        for a, b in zip(batched, sequential):
            np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-5)
        for recording in model.recordings.values():
            recording.clear()
    result = [retention(model, patterns, instructions) for model in models]
    arrays = dict(
        cosine=np.stack([r[0] for r in result]),
        alignment=np.stack([r[1] for r in result]),
        mse=np.stack([r[2] for r in result]),
        direct_cosine=row_cosine(patterns, direct),
        direct_mse=((patterns - direct) ** 2).mean(axis=-1),
        direct_output=direct, instructions=instructions,
        training=training, validation=validation, patterns=patterns,
        projection=models[0].W_ei_ca3.detach().numpy(),
        initial_memory=np.zeros((size, config["memory"]["ca3_dimension"]), dtype=np.float32),
        final_memory=np.stack([m.W_ca3_ca1.detach().numpy() for m in models]),
        validation_mse=np.array(validation_mse),
    )
    # Completion marker is replaced only after weights and arrays are written.
    temporary = folder / "arrays.tmp.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(folder / "arrays.npz")
    elapsed = time.perf_counter() - start
    print(f"size={size} seed={seed} complete in {elapsed:.1f}s; validation MSE={validation_mse:.6f}", flush=True)
    return elapsed


def read_results(output, config):
    results = {}
    for size in config["sizes"]:
        per_seed = []
        for seed in config["seeds"]:
            with np.load(output / f"ca1_{size}" / f"seed_{seed}" / "arrays.npz") as data:
                per_seed.append({name: data[name] for name in
                                 ("cosine", "alignment", "mse", "direct_cosine", "direct_mse", "validation_mse")})
        results[size] = {key: np.stack([r[key] for r in per_seed]) for key in per_seed[0]}
    return results


def estimate(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    sem = float(values.std(ddof=1) / np.sqrt(n)) if n > 1 else None
    # The confirmatory descriptive summary uses exactly the predetermined ten
    # networks. Other configurations retain SEM without an invented t cutoff.
    ci = [float(values.mean() - 2.2621571628540993 * sem),
          float(values.mean() + 2.2621571628540993 * sem)] if n == 10 else None
    return dict(mean=float(values.mean()), sem=sem, ci95=ci, n_networks=n)


def summarize(output, config, results):
    report, rows = {}, []
    for size, data in results.items():
        curves = np.nanmean(data["cosine"], axis=-1)  # seed, rule, load
        align = np.nanmean(data["alignment"], axis=-1)
        threshold = config["secondary_cosine_threshold"]
        counts = np.sum(data["cosine"] >= threshold, axis=-1)
        entry = dict(direct=estimate(data["direct_cosine"].mean(axis=-1)),
                     validation_mse=estimate(data["validation_mse"]), rules={})
        for r, rule in enumerate(config["plasticity_rules"]):
            immediate = np.diagonal(data["cosine"][:, r], axis1=-2, axis2=-1).mean(axis=-1)
            entry["rules"][rule] = dict(
                immediate=estimate(immediate), final=estimate(curves[:, r, -1]),
                load_average=estimate(curves[:, r].mean(axis=-1)),
                final_alignment=estimate(align[:, r, -1]),
                final_retained=estimate(counts[:, r, -1]),
                load_average_mse=estimate(np.nanmean(data["mse"][:, r], axis=-1).mean(axis=-1)))
            for s, seed in enumerate(config["seeds"]):
                for t in range(config["patterns"]):
                    rows.append(dict(size=size, seed=seed, rule=rule, load=t + 1,
                        mean_cosine=float(curves[s, r, t]), mean_alignment=float(align[s, r, t]),
                        mean_mse=float(np.nanmean(data["mse"][s, r, t])),
                        retained_count=int(counts[s, r, t]),
                        direct_cosine=float(data["direct_cosine"][s].mean())))
        base = config["plasticity_rules"].index("base")
        err = config["plasticity_rules"].index("err2")
        entry["paired_err2_minus_base"] = dict(
            load_average=estimate((curves[:, err] - curves[:, base]).mean(axis=-1)),
            final=estimate(curves[:, err, -1] - curves[:, base, -1]))
        report[str(size)] = entry
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "source_data.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report


def band(ax, x, values, **kwargs):
    values = np.asarray(values, dtype=float)
    line, = ax.plot(x, values.mean(axis=0), **kwargs)
    if len(values) > 1:
        sem = values.std(axis=0, ddof=1) / np.sqrt(len(values))
        ax.fill_between(x, values.mean(axis=0) - sem, values.mean(axis=0) + sem,
                        color=line.get_color(), alpha=.15, linewidth=0)
    return line


def plot(output, config, results):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.4), layout="constrained")
    sizes = config["sizes"]
    x = np.arange(1, config["patterns"] + 1)
    direct = np.stack([results[size]["direct_cosine"].mean(axis=-1) for size in sizes], axis=-1)
    band(axes[0, 0], sizes, direct, color="#555555", marker="o", ls="--", label="Direct instruction")
    for r, rule in enumerate(config["plasticity_rules"]):
        immediate = np.stack([np.diagonal(results[size]["cosine"][:, r], axis1=-2, axis2=-1).mean(axis=-1)
                              for size in sizes], axis=-1)
        band(axes[0, 0], sizes, immediate, color=COLORS[rule], marker="o", label=LABELS[rule])
    axes[0, 0].set(xlabel="CA1 population size", ylabel="Output–target cosine",
                   title="A  Direct and immediate reconstruction", ylim=(0, 1.03), xticks=sizes)
    axes[0, 0].legend(fontsize=7)
    differences = []
    for s, size in enumerate(sizes):
        data = results[size]
        curves = np.nanmean(data["cosine"], axis=-1)
        ax = axes.ravel()[s + 1]
        baseline = data["direct_cosine"].mean(axis=-1)
        band(ax, x, np.repeat(baseline[:, None], len(x), axis=-1),
             color="#555555", ls="--", label="Direct instruction")
        for r, rule in enumerate(config["plasticity_rules"]):
            band(ax, x, curves[:, r], color=COLORS[rule], label=LABELS[rule])
        ax.set(title=f"{'BCD'[s]}  CA1 = {size}, K = {round(size * config['ca1_fraction'])}",
               xlabel="Patterns stored", ylabel="Mean reconstruction cosine", ylim=(0, 1.03))
        difference = curves[:, 1] - curves[:, 0]
        differences.append(difference.mean(axis=-1))
        band(axes[1, 1], x, difference, label=f"CA1 = {size}")
    axes[1, 1].axhline(0, color="0.5", lw=.7)
    axes[1, 1].set(title="E  Paired rule difference", xlabel="Patterns stored",
                   ylabel="Cosine: error − instruction")
    axes[1, 1].legend(fontsize=7)
    ax = axes[1, 2]
    for size, values in zip(sizes, differences):
        # Same horizontal offsets identify paired root seeds at every size.
        ax.scatter(size + np.linspace(-7, 7, len(values)), values, s=14, color="#7b668e", alpha=.7)
        stats = estimate(values)
        if stats["ci95"] is not None:
            error = stats["ci95"][1] - stats["mean"]
            ax.errorbar(size, stats["mean"], yerr=error, fmt="o", color="black", capsize=4)
        else:
            ax.plot(size, stats["mean"], "o", color="black")
    ax.axhline(0, color="0.5", lw=.7)
    ax.set(title="F  Mean across storage loads", xlabel="CA1 population size",
           ylabel="Paired cosine difference", xticks=sizes)
    fig.suptitle(f"Fixed reference parameters | {len(config['seeds'])} independent networks per size", fontsize=12)
    for extension in ("pdf", "png", "svg"):
        fig.savefig(output / f"population_size_robustness.{extension}", dpi=200)
    plt.close(fig)


def provenance():
    paths = [Path(__file__), DEFAULT_CONFIG, ROOT / "src/experiments/preprint_common.py",
             *[ROOT / f"src/core/{name}.py" for name in ("models", "functions", "datagen", "ae_tools", "mtl_tools")]]
    return dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
                matplotlib=matplotlib.__version__, platform=platform.platform(),
                source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--output", type=Path)
    p.add_argument("--pilot", action="store_true", help="one independent seed, 16 epochs, 20 patterns; not scientific evidence")
    p.add_argument("--plot-only", action="store_true", help="regenerate figure and summaries from saved arrays")
    p.add_argument("--figure-output", type=Path, help="write replotted figures to a separate directory")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = json.loads(args.config.read_text())
    if args.pilot:
        config.update(seeds=[63999], patterns=20, pilot=True)
        config["autoencoder"]["epochs"] = 16
    if config["plasticity_rules"] != ["base", "err2"]:
        p.error("The paired assay requires ordered rules base, err2")
    if len(set(config["seeds"])) != len(config["seeds"]) or len(set(config["sizes"])) != len(config["sizes"]):
        p.error("Seeds and sizes must be unique")
    if config["initial_memory"] != "zero" or config["patterns"] < 1:
        p.error("Require zero initial memory and positive storage horizon")
    for size in config["sizes"]:
        size_settings(config, size)
    output = args.output or ROOT / ("runs/population_size_pilot" if args.pilot else "src/results/population_size")
    if args.plot_only:
        if json.loads((output / "config.json").read_text()) != config:
            p.error("Plot configuration differs from saved experiment")
    else:
        output.mkdir(parents=True, exist_ok=True)
        config_path = output / "config.json"
        record = provenance()
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                p.error("Refusing to mix different configurations in one output directory")
            saved = json.loads((output / "provenance.json").read_text())
            if saved["source_sha256"] != record["source_sha256"]:
                p.error("Source changed; use a fresh output directory")
        else:
            config_path.write_text(json.dumps(config, indent=2) + "\n")
            (output / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
        timing = {}
        for size in config["sizes"]:
            for seed in config["seeds"]:
                folder = output / f"ca1_{size}" / f"seed_{seed}"
                if not (folder / "arrays.npz").exists():
                    elapsed = replicate(config, size, seed, folder)
                    timing[f"{size}/{seed}"] = elapsed
        if timing:
            path = output / "timing.json"
            previous = json.loads(path.read_text()) if path.exists() else {}
            path.write_text(json.dumps({**previous, **timing}, indent=2) + "\n")
    results = read_results(output, config)
    summarize(output, config, results)
    figure_output = args.figure_output or output
    figure_output.mkdir(parents=True, exist_ok=True)
    plot(figure_output, config, results)
    print(output, flush=True)


if __name__ == "__main__":
    main()
