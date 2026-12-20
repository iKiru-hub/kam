"""Small, explicit helpers shared by the two preprint experiments.

The scientific model remains in :mod:`core.models` and the MEC/LEC stimulus
generator remains in :mod:`core.datagen`.  This file only makes those pieces
deterministic and writes simple, inspectable result artifacts.
"""

from __future__ import annotations

import csv
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from core import ae_tools, datagen, models, mtl_tools


# Shared controlled configuration used for the main representational and
# degradation comparisons. In reference mode, base and err2 differ only in
# their plasticity equation. Evolved mode is applied separately below.
REFERENCE_AE_PARAMETERS = {
    "K_ca1": 5,
    "beta_latent": 25.0,
    "beta_output": 25.0,
}
REFERENCE_MTL_PARAMETERS = {
    "ca3_inputs_per_unit": 29,
    "k_ca3": 3,
    "k_ca1": 5,
    "beta_ca3": 170.6,
    "beta_ca1": 41.8,
    "alpha": 0.092,
}
PARAMETER_MODES = ("reference", "evolved")


# Historical retention scale. A quality of zero denotes cosine 0.2.
QUALITY_ZERO_COSINE = 0.2


def recall_quality(cosine):
    return (cosine - QUALITY_ZERO_COSINE) / (1 - QUALITY_ZERO_COSINE)


def recall_cosine(quality):
    return QUALITY_ZERO_COSINE + (1 - QUALITY_ZERO_COSINE) * quality


def graded_model_settings():
    """Fresh model defaults for track assays, including the archived evolved parameters."""
    settings = {
        "seeds": list(range(51001, 51021)),
        "plasticity_rules": ["base", "err2"],
        "dimension": 50,
        "active": 5,
        "autoencoder": {
            "latent_dimension": 50,
            "beta_latent": 3.912370204925537,
            "beta_output": 25.333004221320152,
            "epochs": 256,
            "batch_size": 64,
            "learning_rate": 0.001,
        },
        "memory_by_rule": {
            "base": {
                "ca3_dimension": 50,
                "ca3_inputs_per_unit": 1,
                "k_ca3": 1,
                "k_ca1": 5,
                "beta_ca3": 260.9558969497681,
                "beta_ca1": 5.0,
                "alpha": 0.00890362691879272,
                "plasticity_rule": "base",
            },
            "err2": {
                "ca3_dimension": 50,
                "ca3_inputs_per_unit": 36,
                "k_ca3": 4,
                "k_ca1": 5,
                "beta_ca3": 49.61400566101074,
                "beta_ca1": 61.913451480865476,
                "alpha": 0.027140734910964956,
                "plasticity_rule": "err2",
            },
        },
    }
    settings["memory"] = settings["memory_by_rule"]["err2"].copy()
    return settings


def seed_value(root_seed: int, stream: int) -> int:
    """Derive a deterministic substream seed from a replicate and stream index."""
    return int(np.random.SeedSequence([root_seed, stream]).generate_state(1)[0])


def context_schedule(laps: int, swap_every: int, swap: bool) -> list[list[int]]:
    """Alternate the two cue identities in blocks under the exchange condition."""
    return [[1, 0] if swap and (lap // swap_every) % 2 else [0, 1] for lap in range(laps)]


def tuning_similarity(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Compute each cell's cosine after centring its tuning over track positions."""
    first = first - first.mean(axis=0, keepdims=True)
    second = second - second.mean(axis=0, keepdims=True)
    return row_cosine(first.T, second.T)


@contextmanager
def legacy_numpy_seed(seed: int):
    """Temporarily seed legacy helpers that use NumPy's global RNG."""

    state = np.random.get_state()
    np.random.seed(int(seed) % (2**32 - 1))
    try:
        yield
    finally:
        np.random.set_state(state)


def sparse_patterns(
    count: int,
    dimension: int,
    active: int,
    rng: np.random.Generator,
    seen: set[tuple[int, ...]] | None = None,
) -> tuple[np.ndarray, set[tuple[int, ...]]]:
    """Draw unique binary sparse patterns for encoder pretraining or recall."""

    seen = set() if seen is None else set(seen)
    rows = []
    while len(rows) < count:
        indices = tuple(sorted(rng.choice(dimension, size=active, replace=False)))
        if indices in seen:
            continue
        seen.add(indices)
        row = np.zeros(dimension, dtype=np.float32)
        row[list(indices)] = 1.0
        rows.append(row)
    return np.stack(rows), seen


def cue_track(
    laps: int,
    track: dict,
    assignments: list[list[int]],
    seed: int,
) -> np.ndarray:
    """Make MEC+LEC laps with an explicit cue-identity schedule."""

    with legacy_numpy_seed(seed):
        cues = datagen.make_cues(2, track["size"] // 2, fixed=True)
        arguments = {
            "n": laps,
            "length": track["lap_length"],
            "cues_positions": track["cue_positions"],
            "cues_patterns": cues,
            "cues_sequence": assignments,
            "cue_sigma": track["cue_sigma"],
            "cue_beta": track["cue_beta"],
            "cue_alpha": track["cue_alpha"],
            "mec_binarized": track["mec_binarized"],
        }
        values, _ = datagen.sparse_stimulus_generator_sensory(
            laps=arguments,
            mec_size=track["size"] // 2,
            mec_sigma=track["mec_sigma"],
            lec_sigma=track["lec_sigma"],
        )
    return values.astype(np.float32)


def pack_autoencoder(model: models.Autoencoder) -> dict:
    """Turn a pretrained AE into a small process-safe dictionary."""

    return {
        "state": {
            name: value.detach().cpu().numpy()
            for name, value in model.state_dict().items()
        },
        "dim_ei": model._dim_ei,
        "dim_ca1": model._dim_ca1,
        "K_ca1": model._K_ca1,
        "K_eo": model._K_eo,
        "beta_ei": model._beta_ei,
        "beta_eo": model._beta_eo,
        "use_bias": model._use_bias,
    }


def unpack_autoencoder(bundle: dict) -> models.Autoencoder:
    """Reconstruct the frozen AE inside a candidate-evaluation process."""

    model = models.Autoencoder(
        dim_ei=bundle["dim_ei"],
        dim_ca1=bundle["dim_ca1"],
        K_ca1=bundle["K_ca1"],
        K_eo=bundle["K_eo"],
        beta_ei=bundle["beta_ei"],
        beta_eo=bundle["beta_eo"],
        use_bias=bundle["use_bias"],
    )
    model.load_state_dict({
        name: torch.as_tensor(value, dtype=torch.float32)
        for name, value in bundle["state"].items()
    })
    model.eval()
    return model


def train_autoencoder(
    training: np.ndarray,
    validation: np.ndarray,
    settings: dict,
    seed: int,
) -> tuple[models.Autoencoder, float]:
    """Train the one-layer EC--CA1--EC encoder used as the frozen basis."""

    autoencoder_settings = settings["autoencoder"]
    torch.manual_seed(seed)
    model = models.Autoencoder(
        dim_ei=settings["dimension"],
        dim_ca1=autoencoder_settings["latent_dimension"],
        K_ca1=autoencoder_settings.get("latent_active", settings["active"]),
        K_eo=settings["active"],
        beta_ei=autoencoder_settings["beta_latent"],
        beta_eo=autoencoder_settings["beta_output"],
        use_bias=False,
    ).cpu()
    # Use the project's established trainer.  The paper only needs the final
    # frozen encoder, so validation is calculated once below instead of after
    # every epoch.
    ae_tools.train_autoencoder(
        training_data=training,
        test_data=validation,
        autoencoder=model,
        epochs=autoencoder_settings["epochs"],
        batch_size=autoencoder_settings["batch_size"],
        learning_rate=autoencoder_settings["learning_rate"],
        disable=True,
        test_every=None,
        device="cpu",
    )
    model.eval()
    with torch.no_grad():
        reconstruction = model(torch.as_tensor(validation, dtype=torch.float32)).numpy()
    mse = float(np.mean((reconstruction - validation) ** 2))
    return model, mse


def build_mtl(autoencoder: models.Autoencoder, memory: dict, seed: int) -> models.MTL:
    """Instantiate the existing CA3-key/CA1-plasticity model reproducibly."""

    encoder, decoder, _, _ = autoencoder.get_weights(bias=False)
    with legacy_numpy_seed(seed):
        return models.MTL(
            W_ei_ca1=encoder.detach().clone(),
            W_ca1_eo=decoder.detach().clone(),
            K_ca1=autoencoder._K_ca1,
            K_eo=autoencoder._K_eo,
            K_ca3=memory["k_ca3"],
            dim_ca3=memory["ca3_dimension"],
            beta_is=autoencoder._beta_ei,
            beta_ca3=memory["beta_ca3"],
            beta_ca1=memory["beta_ca1"],
            beta_eo=autoencoder._beta_eo,
            alpha=memory["alpha"],
            nb_ei_ca3=memory["ca3_inputs_per_unit"],
            plasticity=memory["plasticity_rule"],
        )


def run_mtl(model: models.MTL, inputs: np.ndarray, learn: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one sequence and return EC output, CA1 activity, and CA3 keys."""

    return mtl_tools.run_sequence(model, inputs, learn)


def row_cosine(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Cosine similarity for matching rows of two matrices."""

    numerator = np.sum(first * second, axis=-1)
    denominator = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    return numerator / np.maximum(denominator, 1e-12)


def write_artifact(output: Path, config: dict, arrays: dict[str, np.ndarray], rows: list[dict]) -> Path:
    """Write data required for plotting: arrays, parameters, and tidy rows."""

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "arrays.npz", **arrays)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if rows:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        with (output / "source_data.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    return output


def apply_reference_parameters(settings: dict) -> dict:
    """Apply one shared parameter point to every selected plasticity rule."""

    settings["active"] = REFERENCE_AE_PARAMETERS["K_ca1"]
    settings["autoencoder"]["beta_latent"] = REFERENCE_AE_PARAMETERS["beta_latent"]
    settings["autoencoder"]["beta_output"] = REFERENCE_AE_PARAMETERS["beta_output"]

    memory_defaults = settings.get("memory", {})
    shared_memory = {
        **memory_defaults,
        **REFERENCE_MTL_PARAMETERS,
    }
    rule_memories = {
        rule: {**shared_memory, "plasticity_rule": rule}
        for rule in settings.get("plasticity_rules", [])
    }
    settings["memory_by_rule"] = rule_memories
    if rule_memories:
        display_rule = "err2" if "err2" in rule_memories else next(iter(rule_memories))
        settings["memory"] = dict(rule_memories[display_rule])

    if "compatibility" in settings:
        settings["compatibility_by_rule"] = {
            rule: {
                **settings["compatibility"],
                "ca3_inputs_per_unit": memory["ca3_inputs_per_unit"],
                "k_ca3": memory["k_ca3"],
                "k_ca1": memory["k_ca1"],
                "beta_ca3": memory["beta_ca3"],
                "beta_ca1": memory["beta_ca1"],
                "beta_output": settings["autoencoder"]["beta_output"],
                "write_alpha": memory["alpha"],
            }
            for rule, memory in rule_memories.items()
        }
    return settings


def apply_evolved_parameters(settings: dict, root_dir: Path) -> dict:
    """Update preprint settings with the best available evolved parameters.

    The shared model settings include the archived defaults.  When evolution artifacts are present, this helper replaces those
    defaults with the selected autoencoder and rule-specific MTL parameters.
    Missing files are ignored, which keeps quick exploratory copies runnable.
    """

    ae_path = root_dir / "results/preprint/ae_evolution/best_parameters.json"
    if ae_path.exists():
        ae_best = json.loads(ae_path.read_text())
        settings["active"] = int(ae_best.get("K_ca1", settings["active"]))
        settings["autoencoder"]["beta_latent"] = float(
            ae_best.get("beta_latent", settings["autoencoder"]["beta_latent"]))
        settings["autoencoder"]["beta_output"] = float(
            ae_best.get("beta_output", settings["autoencoder"]["beta_output"]))

    memory_defaults = settings.get("memory", {})
    explicit_rule_memories = settings.get("memory_by_rule", {})
    rule_memories = {}
    compatibility_defaults = settings.get("compatibility")
    compatibility_by_rule = {}

    for rule in settings.get("plasticity_rules", []):
        # Prefer a rule-specific configuration written directly in the
        # experiment file.  The JSON artifact, when present, remains the
        # authoritative override.  This makes the figure scripts reproducible
        # even if the evolution output directory is moved or archived.
        memory = {
            **memory_defaults,
            **explicit_rule_memories.get(rule, {}),
            "plasticity_rule": rule,
        }
        best_path = root_dir / f"results/preprint/mtl_evolution/{rule}/best_parameters.json"
        if best_path.exists():
            best = json.loads(best_path.read_text())
            memory.update({
                "ca3_inputs_per_unit": int(best["ca3_inputs_per_unit"]),
                "k_ca3": int(best["k_ca3"]),
                "beta_ca3": float(best["beta_ca3"]),
                "beta_ca1": float(best["beta_ca1"]),
                "alpha": float(best["alpha"]),
            })
        memory["k_ca1"] = int(settings["active"])
        rule_memories[rule] = memory

        if compatibility_defaults is not None:
            config = dict(compatibility_defaults)
            config.update({
                "ca3_inputs_per_unit": memory["ca3_inputs_per_unit"],
                "k_ca3": memory["k_ca3"],
                "k_ca1": memory["k_ca1"],
                "beta_ca3": memory["beta_ca3"],
                "beta_ca1": memory["beta_ca1"],
                "beta_output": settings["autoencoder"]["beta_output"],
                "write_alpha": memory["alpha"],
            })
            compatibility_by_rule[rule] = config

    if rule_memories:
        settings["memory_by_rule"] = rule_memories
        display_rule = "err2" if "err2" in rule_memories else next(iter(rule_memories))
        settings["memory"] = dict(rule_memories[display_rule])
    if compatibility_by_rule:
        settings["compatibility_by_rule"] = compatibility_by_rule

    return settings
