"""Intervene on matched CA1 tuning groups before the existing fixed decoder."""

import argparse
import copy
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.special import expit
from scipy.stats import rankdata, t, ttest_1samp
import torch

from core.datagen import make_cues
from experiments.cue_exchange import SETTINGS, prepare_cue_remapping
from experiments.followup_common import ROOT, core_sources, lock_design, write_json
from experiments.preprint_common import (
    apply_reference_parameters, build_mtl, cue_track, run_mtl, seed_value, tuning_similarity,
)


PILOT = [51996, 51997]
SEEDS = list(range(51001, 51021))
TASKS = ("position", "cue")
DESIGN = {
    "pilot_seeds": PILOT, "analysis_seeds": SEEDS,
    "laps_per_context_per_split": 16, "group_size": 8, "random_controls": 64,
    "streams": {"calibration": 901, "test": 902, "random": 903},
    "min_calibration_mean": 0.02, "max_pair_activity_gap": 0.25,
    "max_calibration_group_activity_gap": 0.10, "max_test_group_activity_gap": 0.15,
    "min_stability_difference": 0.20, "min_modulation_difference": 0.05,
    "max_position_error": 10.0, "min_cue_margin": 0.20, "matching": "ordered disjoint pairs",
}


def relative_gap(a, b):
    return abs(a - b) / np.maximum((a + b) / 2, 1e-12)


def probes(seed, track, split):
    """Use matched spatial draws across cue assignments and disjoint split streams."""
    n = DESIGN["laps_per_context_per_split"]
    stream = seed_value(seed, DESIGN["streams"][split])
    return np.stack([cue_track(n, track, [assignment] * n, stream)
                     for assignment in ([0, 1], [1, 0])])


def match_groups(calibration):
    """Select disjoint pairs ordered on both tuning metrics at matched activity."""
    maps = calibration.mean(axis=1, dtype=float)
    means = maps.mean(axis=(0, 1))
    stability = tuning_similarity(*maps)
    modulation = abs(maps[0] - maps[1]).mean(axis=0) / np.maximum(2 * means, 1e-12)
    indices = np.flatnonzero(means >= DESIGN["min_calibration_mean"])
    stable, sensitive = np.meshgrid(indices, indices, indexing="ij")
    rate_gap = relative_gap(means[stable], means[sensitive])
    eligible = ((rate_gap <= DESIGN["max_pair_activity_gap"])
                & (stability[stable] > stability[sensitive])
                & (modulation[stable] < modulation[sensitive]))
    stable, sensitive = stable[eligible], sensitive[eligible]
    signed = means[stable] - means[sensitive]
    tolerance = DESIGN["max_calibration_group_activity_gap"] * (means[stable] + means[sensitive]) / 2
    stability_gap = stability[stable] - stability[sensitive]
    modulation_gap = modulation[sensitive] - modulation[stable]
    ranking = rankdata(stability) - rankdata(modulation)
    n = DESIGN["group_size"]
    # Each cell can have at most one partner, in either role.
    cells = np.arange(len(means))[:, None]
    membership = ((cells == stable) | (cells == sensitive)).astype(float)
    constraints = LinearConstraint(
        np.vstack([membership, np.ones(len(stable)), signed - tolerance, -signed - tolerance,
                   stability_gap, modulation_gap]),
        np.r_[np.zeros(len(means)), n, -np.inf, -np.inf,
              n * DESIGN["min_stability_difference"], n * DESIGN["min_modulation_difference"]],
        np.r_[np.ones(len(means)), n, 0, 0, np.inf, np.inf])
    selection = milp(ranking[sensitive] - ranking[stable], integrality=np.ones(len(stable)),
                     bounds=Bounds(0, 1), constraints=constraints)
    if not selection.success:
        raise ValueError(f"No {n}-pair group meeting the calibration constraints")
    pairs = np.stack((stable, sensitive), axis=1)[selection.x > .5]
    return pairs, means, stability, modulation


def similarities(values, templates):
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    return unit(values) @ unit(templates).T


def decode_scores(output, inputs, position_templates, cue_templates, sites):
    split = len(cue_templates[0])
    position = similarities(output[..., :split], position_templates).argmax(axis=-1)
    cue = similarities(output[..., sites, split:], cue_templates)
    # Score only presentations of the assigned cue, with equal weight to all
    # context × site strata. Each identity therefore appears at each site.
    target = np.array([[0, 1], [1, 0]])
    present = (inputs[..., sites, split:] == cue_templates[target][:, None]).all(axis=-1)
    if not present.any(axis=1).all():
        raise ValueError("A cue context/site stratum has no target presentations")
    cue_margin = (cue[..., 0] - cue[..., 1]) * (1 - 2 * target[:, None])
    correct = (cue.argmax(axis=-1) == target[:, None]) & present
    length = output.shape[-2]
    error = abs(position - np.arange(length))
    circular_error = np.minimum(error, length - error)
    return np.array([-circular_error.mean(),
                     ((cue_margin * present).sum(axis=1) / present.sum(axis=1)).mean(),
                     (error == 0).mean(), (correct.sum(axis=1) / present.sum(axis=1)).mean()])


def run_seed(seed, output, settings):
    track = settings["track"]
    prepared = prepare_cue_remapping(seed, settings)
    training = prepared["EC_laps_by_schedule"][0]
    validation = cue_track(track["validation_laps"], track, [[0, 1]] * track["validation_laps"],
                           seed_value(seed, 11))
    calibration, test = [probes(seed, track, phase) for phase in ("calibration", "test")]

    def lap_set(laps):
        return {lap.tobytes() for lap in laps.reshape(-1, *training.shape[-2:])}

    fit_laps, cal_laps, test_laps = lap_set(training) | lap_set(validation), lap_set(calibration), lap_set(test)
    if (fit_laps & (cal_laps | test_laps)) or (cal_laps & test_laps):
        raise ValueError("The training, calibration and test lap splits overlap")

    model = build_mtl(prepared["autoencoder"], settings["memory_by_rule"]["base"], seed_value(seed, 20))
    run_mtl(model, training.reshape(-1, track["size"]), learn=True)
    frozen = {name: value.detach().clone() for name, value in model.state_dict().items()}

    def recall(laps):
        shape = laps.shape
        readout, ca1, _ = run_mtl(model, laps.reshape(-1, shape[-1]), learn=False)
        return readout.reshape(shape), ca1.reshape(shape)

    _, calibration_ca1 = recall(calibration)
    test_readout, test_ca1 = recall(test)
    if not all(torch.equal(value, model.state_dict()[name]) for name, value in frozen.items()):
        raise RuntimeError("The frozen probe changed model weights")
    pairs, means, stability, modulation = match_groups(calibration_ca1)
    stable, sensitive = pairs.T
    weights = frozen["W_ca1_eo"].numpy()
    bias = frozen["B_ca1_eo"].numpy().reshape(-1)
    gain = model._beta_eo
    logits = test_ca1 @ weights.T + bias
    np.testing.assert_allclose(expit(gain * logits), test_readout, atol=2e-6, rtol=2e-5)
    split = track["size"] // 2
    templates = calibration[..., :split].mean(axis=(0, 1))
    cues = make_cues(2, split, fixed=True)

    def evaluate(cells):
        # Linear decoder before the sigmoid: add the effect of replacing these
        # CA1 activities by their calibration means, with other cells unchanged.
        change = (means[cells] - test_ca1[..., cells]) @ weights[:, cells].T
        return decode_scores(expit(gain * (logits + change)), test, templates, cues, track["cue_positions"])

    rng = np.random.default_rng(seed_value(seed, DESIGN["streams"]["random"]))
    n = len(pairs)
    # Draw mixed controls with one cell from each matched pair. Exclude the two
    # pure ablations and include complementary assignments for symmetry.
    bits = rng.choice(2**(n - 1) - 1, DESIGN["random_controls"] // 2, replace=False) + 1
    bits = np.r_[bits, (2**n - 1) ^ bits]
    controls = pairs[np.arange(n), (bits[:, None] >> np.arange(n)) & 1]
    intact = evaluate(np.array([], dtype=int))
    stable_score, sensitive_score = evaluate(stable), evaluate(sensitive)
    random_scores = np.stack([evaluate(cells) for cells in controls])
    test_means = test_ca1.mean(axis=(0, 1, 2), dtype=float)
    cal_gap = float(relative_gap(means[stable].mean(), means[sensitive].mean()))
    test_gap = float(relative_gap(test_means[stable].mean(), test_means[sensitive].mean()))
    stability_diff = float(stability[stable].mean() - stability[sensitive].mean())
    modulation_diff = float(modulation[sensitive].mean() - modulation[stable].mean())
    checks = {
        "intact_position_below_error_limit": bool(-intact[0] <= DESIGN["max_position_error"]),
        "intact_cue_margin_above_floor": bool(intact[1] >= DESIGN["min_cue_margin"]),
        "calibration_activity_matched": cal_gap <= DESIGN["max_calibration_group_activity_gap"] + 1e-8,
        "test_activity_matched": test_gap <= DESIGN["max_test_group_activity_gap"],
        "stability_separated": stability_diff >= DESIGN["min_stability_difference"],
        "modulation_separated": modulation_diff >= DESIGN["min_modulation_difference"],
    }
    result = dict(seed=seed, checks=checks, calibration_activity_gap=cal_gap, test_activity_gap=test_gap,
                  stability_difference=stability_diff, relative_modulation_difference=modulation_diff,
                  calibration_group_mean_activity=[float(means[g].mean()) for g in (stable, sensitive)],
                  test_group_mean_activity=[float(test_means[g].mean()) for g in (stable, sensitive)],
                  decoder_column_norm=[float(np.linalg.norm(weights[:, g], axis=0).mean()) for g in (stable, sensitive)],
                  intact=intact.tolist(), stable=stable_score.tolist(), sensitive=sensitive_score.tolist(),
                  random=random_scores.tolist())
    np.savez_compressed(output / f"seed_{seed}.npz", test_input=test, calibration_input=calibration,
                        test_ca1=test_ca1, calibration_ca1=calibration_ca1, pairs=pairs, controls=controls,
                        weights=weights, bias=bias, gain=gain, means=means, stability=stability,
                        modulation=modulation, position_templates=templates, cue_templates=cues)
    write_json(output / f"seed_{seed}.json", result)
    print(f"{seed}: intact position error={-intact[0]:.2f} bins, cue margin={intact[1]:.3f}; "
          f"activity gaps cal={cal_gap:.1%}, test={test_gap:.1%}; checks={all(checks.values())}", flush=True)
    return result


def estimate(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    margin = float(t.ppf(.975, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values)))
    return dict(mean=mean, ci95=[mean-margin, mean+margin], individual=values.tolist())


def report(records, output):
    intact, stable, sensitive, control = [
        np.array([r[field] for r in records]) for field in ("intact", "stable", "sensitive", "random")]
    drops = {"stable": intact - stable, "sensitive": intact - sensitive,
             "random": intact - control.mean(axis=1)}
    # Positive contrasts support the prespecified directions.
    difference = np.stack((sensitive[:, 0] - stable[:, 0], stable[:, 1] - sensitive[:, 1]), axis=1)
    adjusted = [None, None]
    if len(records) > 2:
        p = np.array([ttest_1samp(values, 0, alternative="greater").pvalue
                      if np.std(values) > 0 else 1.0 for values in difference.T])
        order = np.argsort(p)
        corrected = np.empty_like(p)
        corrected[order] = np.minimum(1, np.maximum.accumulate(p[order] * [2, 1]))
        adjusted = corrected.tolist()
    summary = {}
    for i, task in enumerate(TASKS):
        summary[task] = dict(intact=estimate(intact[:, i]),
            drops={name: estimate(values[:, i]) for name, values in drops.items()},
            directed_contrast=estimate(difference[:, i]), holm_p=adjusted[i],
            exact_accuracy={name: estimate(values[:, i+2]) for name, values in
                            [("intact", intact), ("stable", stable), ("sensitive", sensitive),
                             ("random", control.mean(axis=1))]})
    passed = all(all(r["checks"].values()) for r in records)
    write_json(output / "summary.json", dict(design_checks_passed=passed, tasks=list(TASKS),
        seeds=[r["seed"] for r in records], results=summary,
        failed_checks={str(r["seed"]): [k for k, v in r["checks"].items() if not v] for r in records if not all(r["checks"].values())}))
    with (output / "source_data.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "task", "intact", "stable_drop", "sensitive_drop", "random_mean_drop", "directed_contrast"])
        for j, r in enumerate(records):
            for i, task in enumerate(TASKS):
                writer.writerow([r["seed"], task, intact[j, i], *(drop[j, i] for drop in drops.values()), difference[j, i]])

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.3), layout="constrained")
    for i, (task, ax) in enumerate(zip(TASKS, axes)):
        for row in zip(*(values[:, i] for values in drops.values())):
            ax.plot(range(3), row, "o-", color=".64", linewidth=.7, ms=3, alpha=.62)
        stats = summary[task]["drops"]
        means = [value["mean"] for value in stats.values()]
        errors = [value["ci95"][1] - value["mean"] for value in stats.values()]
        ax.errorbar(range(3), means, yerr=errors, fmt="o", color="#6b4795", capsize=4, zorder=5)
        ax.axhline(0, color=".5", linewidth=.8)
        baseline = summary[task]["intact"]["mean"]
        title = f"Position · intact error {-baseline:.2f} bins" if i == 0 else f"Cue · intact margin {baseline:.2f}"
        ylabel = "Increase in circular error (bins)" if i == 0 else "Decrease in correct-cue cosine margin"
        ax.set(title=title, xticks=range(3), xticklabels=["Stable", "Cue-sensitive", "Mixed control"],
               ylabel=ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "ablation.png", dpi=180)
    fig.savefig(output / "ablation.pdf")
    plt.close(fig)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "full"))
    parser.add_argument("--out", type=Path, default=ROOT / "media/ca1_ablation/revised")
    args = parser.parse_args()
    settings = apply_reference_parameters(copy.deepcopy(SETTINGS))
    sources = [Path(__file__), ROOT / "src/experiments/cue_exchange.py", *core_sources()]
    lock_design(args.out, {**DESIGN, "settings": settings}, sources)
    if args.phase == "full":
        gate = json.loads((args.out / "pilot/summary.json").read_text())
        if gate["seeds"] != PILOT or not gate["design_checks_passed"]:
            raise SystemExit("Full run requires a passed two-seed pilot under the locked design.")
    torch.set_num_threads(1)
    output = args.out / args.phase
    output.mkdir(exist_ok=True)
    seeds = PILOT if args.phase == "pilot" else SEEDS
    records = []
    for seed in seeds:
        saved = output / f"seed_{seed}.json"
        records.append(json.loads(saved.read_text()) if saved.exists() else run_seed(seed, output, settings))
    passed = report(records, output)
    print(f"{args.phase}: {'all checks passed' if passed else 'see failed checks'}", flush=True)


if __name__ == "__main__":
    main()
