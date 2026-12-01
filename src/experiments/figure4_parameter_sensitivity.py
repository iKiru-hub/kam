"""One-at-a-time parameter sweeps with paired inputs, encoders, wiring and masks."""
import copy
import csv
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from experiments.track_parameter_search import (
    DEFAULT_SETTINGS, PARAMETER_CENTERS, PARAMETER_NAMES, evaluate_candidate_detailed, prepare_seeds,
)

OUT = Path(os.environ.get("KAM_RESULTS", SRC / "results")) / "preprint/figure4_parameter_sensitivity"
MEDIA = Path(os.environ.get("KAM_PLOTS", SRC.parent / "runs/plots")) / "figure4plots"
FACTORS = [.1, .25, .5, 1., 2., 4., 8.]
PARAMETERS = ["alpha", "beta_ca1"]
RULES = ["base", "err2"]


def sweep_values(rows, parameter, rule, config):
    """Return actual parameter values and clean cosines in configured seed order."""
    seeds = config["settings"]["seeds"]
    factors = config["factors"]
    values = np.asarray(factors) * config["reference"][parameter]
    selected = [r for r in rows if r["parameter"] == parameter and r["rule"] == rule]
    scores = {(int(r["seed"]), float(r["value"])): float(r["clean_fidelity"]) for r in selected}
    if len(scores) != len(selected) or len(scores) != len(seeds) * len(values):
        raise ValueError(f"{parameter}/{rule}: expected one observation per seed and parameter value")
    matrix = np.array([[scores[seed, value] for value in values] for seed in seeds])
    if not np.isfinite(matrix).all():
        raise ValueError(f"{parameter}/{rule}: nonfinite clean fidelity")
    return values, matrix


def plot(rows, config):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained", sharey=True)
    for ax, parameter, label in zip(axes, PARAMETERS, ["Learning rate α", "CA1 response gain β"]):
        ref = config["reference"][parameter]
        for rule, color in zip(RULES, ["#7446a5", "#138b87"]):
            x, values = sweep_values(rows, parameter, rule, config)
            mean = values.mean(axis=0)
            sem = values.std(axis=0, ddof=1) / np.sqrt(len(values))
            ax.plot(x, mean, "o-", color=color, label=rule)
            ax.fill_between(x, mean-sem, mean+sem, color=color, alpha=.15, lw=0)
        ax.axvline(ref, color="gray", ls=":", lw=1)
        ax.set(xscale="log", xlabel=f"{label} (reference {ref:g})", ylim=(0, 1.02))
    axes[0].set_ylabel("Full-output cosine similarity")
    axes[0].legend(frameon=False)
    fig.suptitle("Parameter sensitivity · clean recall")
    fig.supxlabel(f"Mean ± SEM across {len(config['settings']['seeds'])} paired seeds")
    for ext in ["png", "svg"]:
        fig.savefig(MEDIA / f"parameter_sensitivity_cosine.{ext}", dpi=220)
    plt.close(fig)


def simulate_seed(seed, settings):
    single = {**settings, "seeds": [seed]}
    prepared = prepare_seeds(single)
    rows, cache = [], {}
    for parameter in PARAMETERS:
        index = PARAMETER_NAMES.index(parameter)
        for factor in FACTORS:
            candidate = PARAMETER_CENTERS.copy()
            candidate[index] *= factor
            for rule in RULES:
                # The two sweeps share the same reference measurement at factor one.
                key = (rule, tuple(candidate))
                if key not in cache:
                    result = evaluate_candidate_detailed(candidate, prepared, single, rule)
                    cache[key] = result["per_seed"][0]
                rows.append(dict(parameter=parameter, factor=factor, value=float(candidate[index]),
                                 rule=rule, **cache[key]))
    return rows


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    settings = copy.deepcopy(DEFAULT_SETTINGS)
    settings.update(seeds=list(range(55001, 55011)), stimulus_order="track")
    modality_size = settings["track"]["size"] // 2
    config = dict(settings=settings, parameters=PARAMETERS, factors=FACTORS, rules=RULES,
                  reference=dict(zip(PARAMETER_NAMES, PARAMETER_CENTERS.tolist())),
                  effective_dropout=round(settings["degradation_fraction"] * modality_size) / modality_size)
    config_path = OUT / "config.json"
    if any(OUT.glob("seed_*.json")):
        if not config_path.exists() or json.loads(config_path.read_text()) != config:
            raise ValueError(f"Checkpoint settings differ. Choose a fresh results directory: {OUT}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    rows = []
    for seed in settings["seeds"]:
        checkpoint = OUT / f"seed_{seed}.json"
        if checkpoint.exists():
            seed_rows = json.loads(checkpoint.read_text())
        else:
            print(f"Simulating seed {seed}", flush=True)
            seed_rows = simulate_seed(seed, settings)
            temporary = checkpoint.with_suffix(".tmp")
            temporary.write_text(json.dumps(seed_rows, indent=2) + "\n")
            temporary.replace(checkpoint)
        rows.extend(seed_rows)

    plot(rows, config)
    with (OUT / "source_data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
