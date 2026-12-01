"""Generate the larger, single-seed CA1 population used in Figure 3B."""
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from experiments.cue_exchange import SETTINGS
from experiments.preprint_common import apply_reference_parameters, build_mtl, context_schedule, cue_track, run_mtl, train_autoencoder


def main():
    torch.set_num_threads(2)
    root = Path(os.environ.get("KAM_RESULTS", SRC / "results"))
    out = root / "preprint/figure3_circular_heatmap"
    out.mkdir(parents=True, exist_ok=True)

    reference = apply_reference_parameters(copy.deepcopy(SETTINGS))
    track = reference["track"]
    seed = reference["seeds"][0]
    neurons, probe_laps = 500, 20
    # Match the fraction of active CA1 cells in the quantitative experiment.
    active = round(neurons * reference["active"] / reference["autoencoder"]["latent_dimension"])
    settings = dict(dimension=track["size"], active=active,
                    autoencoder={**reference["autoencoder"], "latent_dimension": neurons})
    memory = {**reference["memory_by_rule"]["base"], "k_ca1": active}

    def sample(laps, schedule, stream):
        inputs = cue_track(laps, track, schedule, seed + stream)
        return inputs.reshape(-1, track["size"])

    train_laps = track["training_laps"]
    train = sample(train_laps, context_schedule(train_laps, track["swap_every"], True), 0)
    validation_laps = track["validation_laps"]
    valid = sample(validation_laps, context_schedule(validation_laps, 1, True), 1)
    encoder, mse = train_autoencoder(train, valid, settings, seed + 2)
    model = build_mtl(encoder, memory, seed + 3)
    run_mtl(model, train, learn=True)

    maps = []
    for context in ([0, 1], [1, 0]):
        # Pair the spatial samples across the two cue assignments.
        probes = sample(probe_laps, [context] * probe_laps, 4)
        _, ca1, _ = run_mtl(model, probes, learn=False)
        maps.append(ca1.reshape(probe_laps, track["lap_length"], neurons).mean(axis=0))
    np.savez_compressed(out / "arrays.npz", ca1_activity=np.stack(maps),
                        root_seed=seed, cue_positions=track["cue_positions"])
    config = dict(seed=seed, track=track, settings=settings, memory=memory,
                  encoder_validation_mse=mse, probe_laps_per_context=probe_laps)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
