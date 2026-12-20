"""Archiving and training utilities for the declared follow-up experiments."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
import sys

import numpy as np
import torch

from core.models import Autoencoder
from experiments.population_size.run import datasets, size_settings
from experiments.preprint_common import seed_value, train_autoencoder

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lock_design(output, config, sources):
    """Record the design before data generation; reject mixed resumed runs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "config.json").exists():
        if json.loads((output / "config.json").read_text()) != config:
            raise ValueError("Configuration changed; choose a fresh output directory")
        record = json.loads((output / "provenance.json").read_text())
        for path, digest in record["source_sha256"].items():
            if sha256(ROOT / path) != digest:
                raise ValueError(f"Simulation source changed: {path}; choose a fresh output directory")
        return
    write_json(output / "config.json", config)
    write_json(output / "provenance.json", dict(
        python=sys.version, torch=torch.__version__, numpy=np.__version__, platform=platform.platform(),
        source_sha256={str(Path(p).relative_to(ROOT)): sha256(p) for p in sources},
    ))


def core_sources():
    return [Path(__file__), ROOT / "src/experiments/preprint_common.py",
            ROOT / "src/experiments/population_size/run.py",
            *[ROOT / f"src/core/{name}.py" for name in ("models", "functions", "datagen", "ae_tools", "mtl_tools")]]


def prepare_graded(config, size, seed, folder):
    """Train once, with disjoint splits shared across sizes within a root seed."""
    folder = Path(folder)
    if (folder / "pretraining.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    settings = size_settings(config, size)
    training, validation, patterns = datasets(config, seed)
    ae, mse = train_autoencoder(training, validation, settings,
                               seed_value(seed, config["streams"]["pretraining"]))
    ae.requires_grad_(False)
    with torch.no_grad():
        direct, targets = ae(torch.from_numpy(patterns), ca1=True)
    if not torch.isfinite(direct).all():
        raise FloatingPointError("Nonfinite pretrained graded output")
    torch.save(ae.state_dict(), folder / "autoencoder.pt")
    np.savez_compressed(folder / "inputs.npz", training=training, validation=validation,
                        patterns=patterns, instructions=targets.numpy(), direct_output=direct.numpy())
    write_json(folder / "pretraining.json", dict(size=size, seed=seed, validation_mse=mse,
               checkpoint="final epoch", epochs=config["autoencoder"]["epochs"],
               autoencoder_sha256=sha256(folder / "autoencoder.pt"), inputs_sha256=sha256(folder / "inputs.npz")))


def load_graded(config, size, folder):
    settings = size_settings(config, size)
    ae = Autoencoder(dim_ei=config["dimension"], dim_ca1=size,
        K_ca1=settings["autoencoder"]["latent_active"], K_eo=config["active"],
        beta_ei=config["autoencoder"]["beta_latent"], beta_eo=config["autoencoder"]["beta_output"], use_bias=False)
    ae.load_state_dict(torch.load(Path(folder) / "autoencoder.pt", weights_only=True))
    ae.eval().requires_grad_(False)
    with np.load(Path(folder) / "inputs.npz") as data:
        inputs = {name: data[name] for name in data.files}
    return ae, inputs


def network_estimate(values):
    """Network-level mean/SEM and the declared ten-network t interval."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    sem = float(values.std(ddof=1) / np.sqrt(n)) if n > 1 else None
    ci = [float(values.mean() - 2.2621571628540993 * sem),
          float(values.mean() + 2.2621571628540993 * sem)] if n == 10 else None
    return dict(mean=float(values.mean()), sem=sem, ci95=ci, n_networks=n,
                individual=values.tolist())
