"""Sequential storage capacity and recency, matching media/accuracy_1.png.

Run: python3 src/experiments/accuracy_capacity.py
Each pattern is written once, then all seen patterns are probed with learning
paused. Unlike the legacy prefix sweep, associative weights are never reset or
retrained. Frozen AE weights, stimuli and CA3 wiring are paired across rules.
Scores use the project's accuracy convention: (cosine - 0.2) / 0.8. This is
normalized recall quality, not classification accuracy or a chance correction.
Negative scores are saved unchanged, but the reference plot displays 0..1.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.preprint_common import (
    apply_evolved_parameters, apply_reference_parameters, build_mtl,
    recall_quality, row_cosine, run_mtl, sparse_patterns, train_autoencoder, write_artifact,
)
from experiments.cue_exchange import SETTINGS, RULE_LABELS


def recall_matrix(model, patterns):
    """Return session × pattern cosine; future memories remain NaN."""
    result = np.full((len(patterns), len(patterns)), np.nan)
    for session in range(len(patterns)):
        run_mtl(model, patterns[session:session + 1], learn=True)
        # Recordings include weight snapshots; discard after every session.
        for recording in model.recordings.values():
            recording.clear()
        weights = model.W_ca3_ca1.detach().clone()
        output, _, _ = run_mtl(model, patterns[:session + 1], learn=False)
        if not torch.equal(weights, model.W_ca3_ca1):
            raise RuntimeError("Recall probes changed associative weights")
        result[session, :session + 1] = row_cosine(patterns[:session + 1], output)
        for recording in model.recordings.values():
            recording.clear()
    return result


def plot(output, scores, config):
    rules = config["plasticity_rules"]
    n = config["patterns"]
    figure, axes = plt.subplots(len(rules), 2, figsize=(15, 4.5 * len(rules)), squeeze=False,
                                constrained_layout=True)
    for index, rule in enumerate(rules):
        mean = np.full((n, n), np.nan)
        learned = np.tril_indices(n)
        mean[learned] = scores[index, :, learned[0], learned[1]].mean(axis=-1)
        left, right = axes[index]
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad(cmap(0))
        image = left.imshow(mean, origin="upper", aspect="equal", cmap=cmap,
                            vmin=0, vmax=1, interpolation="nearest")
        alpha = config["memory_by_rule"][rule]["alpha"]
        left.set(title=f"{RULE_LABELS.get(rule, rule)} | α = {alpha:.3g}",
                 xlabel="pattern j", ylabel="session i (after write)")
        left.set_box_aspect(1)
        figure.colorbar(image, ax=left, label="Recall quality")
        tracked = [j for j in range(0, 31, 5) if j < n]
        for j, color in zip(tracked, plt.cm.rainbow(np.linspace(0, 1, len(tracked)))):
            curves = scores[index, :, j:, j]
            x = np.arange(n - j)
            right.plot(x, curves.mean(axis=0), color=color, label=f"j = {j}")
            if len(curves) > 1:
                sem = curves.std(axis=0, ddof=1) / np.sqrt(len(curves))
                right.fill_between(x, curves.mean(axis=0) - sem, curves.mean(axis=0) + sem,
                                   color=color, alpha=0.12)
        right.axhline(config["threshold"], color="0.4", ls=":", lw=1, label="recall threshold")
        right.set(title="Accuracy over time for pattern j", xlabel="# patterns learned afterwards",
                  ylabel="Recall quality", ylim=(0, 1), xlim=(0, n - 1))
        right.grid(alpha=0.5)
        right.set_box_aspect(1)
        right.legend(fontsize=8)
    figure.suptitle(f"Sequential capacity and recency | mean of {len(config['seeds'])} seeds")
    for extension in ("png", "svg"):
        figure.savefig(output / f"accuracy_capacity.{extension}", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patterns", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[51001, 51002, 51003])
    parser.add_argument("--rules", nargs="+", choices=["base", "nois", "isout", "err1", "err2", "btsp", "xbtsp"], default=["base", "err2"])
    parser.add_argument("--parameter-mode", choices=["reference", "evolved"], default="reference")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, default=SRC / "results/preprint/accuracy_capacity")
    args = parser.parse_args()
    if args.patterns < 1 or not 0 <= args.threshold <= 1:
        parser.error("patterns must be positive and threshold must be in [0, 1]")
    torch.set_num_threads(1)
    config = copy.deepcopy(SETTINGS)
    config.update(patterns=args.patterns, seeds=args.seeds, plasticity_rules=args.rules,
                  parameter_mode=args.parameter_mode, threshold=args.threshold,
                  stimulus_kind="random", score="(cosine - 0.2) / 0.8",
                  protocol="one write per unique held-out pattern; frozen probes after every write")
    if args.parameter_mode == "reference":
        apply_reference_parameters(config)
    else:
        apply_evolved_parameters(config, SRC)
    config["autoencoder"]["epochs"] = 256
    if args.quick:
        config["patterns"] = min(args.patterns, 35)
        config["seeds"] = args.seeds[:1]
        config["autoencoder"]["epochs"] = 16
    cosine = np.full((len(args.rules), len(config["seeds"]), config["patterns"], config["patterns"]), np.nan)
    rows, stimuli, validation_mse = [], [], []
    for seed_index, seed in enumerate(config["seeds"]):
        rng = np.random.default_rng(seed)
        training, seen = sparse_patterns(2000, config["dimension"], config["active"], rng)
        validation, seen = sparse_patterns(250, config["dimension"], config["active"], rng, seen)
        patterns, _ = sparse_patterns(config["patterns"], config["dimension"], config["active"], rng, seen)
        ae, mse = train_autoencoder(training, validation, config, seed)
        stimuli.append(patterns)
        validation_mse.append(mse)
        for rule_index, rule in enumerate(args.rules):
            model = build_mtl(ae, config["memory_by_rule"][rule], seed + 100)
            cosine[rule_index, seed_index] = recall_matrix(model, patterns)
            scores = recall_quality(cosine[rule_index, seed_index])
            for i in range(len(patterns)):
                for j in range(i + 1):
                    rows.append(dict(rule=rule, seed=seed, session=i, pattern=j, age=i-j,
                                     cosine=float(cosine[rule_index, seed_index, i, j]), quality=float(scores[i, j])))
            print(f"seed={seed} rule={rule} AE validation MSE={mse:.5f}", flush=True)
    scores = recall_quality(cosine)
    write_artifact(args.output, config, dict(cosine=cosine, quality=scores, patterns=np.stack(stimuli),
                   seeds=np.array(config["seeds"]), plasticity_rules=np.array(args.rules),
                   ae_validation_mse=np.array(validation_mse)), rows)
    summary = []
    for r, rule in enumerate(args.rules):
        for s, seed in enumerate(config["seeds"]):
            learned = np.arange(config["patterns"]) + 1
            retained = np.sum(scores[r, s] >= args.threshold, axis=1)
            mean_quality = np.nansum(scores[r, s], axis=1) / learned
            valid = learned[mean_quality >= args.threshold]
            final = scores[r, s, -1]
            window = min(10, max(1, config["patterns"] // 2))
            summary.append(dict(rule=rule, seed=seed, threshold=args.threshold,
                max_retained=int(retained.max()), final_retained=int(retained[-1]),
                largest_prefix_mean_above_threshold=int(valid.max()) if len(valid) else 0,
                recent_minus_oldest=float(final[-window:].mean() - final[:window].mean())))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(args.output, scores, config)
    print(args.output)


if __name__ == "__main__":
    main()
