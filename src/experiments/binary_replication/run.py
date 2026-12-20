"""Pretrain independent binary networks, then pair instruction conditions."""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

from core.binary import MTL, Track
from core.binary.utils import independent_inputs, random_patterns
from experiments.followup_common import ROOT, lock_design, sha256, write_json
from experiments.preprint_common import row_cosine, seed_value

CONFIG = Path(__file__).with_name("config.json")


def datasets(config, seed):
    counts = [config["training_patterns"], config["validation_patterns"], config["patterns"]]
    track = Track(**config["track"])
    stream = seed_value(seed, config["streams"]["data"])
    values, positions = independent_inputs(track, sum(counts), stream)
    # Exact whole-pattern uniqueness, not a split by identical track positions.
    unique, selected, seen = [], [], set()
    for row, position in zip(values, positions):
        key = row.numpy().tobytes()
        if key not in seen:
            unique.append(row)
            selected.append(position)
            seen.add(key)
    if len(unique) != sum(counts):
        raise RuntimeError("Unexpected duplicate in the large binary stimulus space; do not silently overlap splits")
    values, positions = torch.stack(unique), torch.stack(selected)
    training, validation, patterns = values.split(counts)
    return training, validation, patterns, positions


@torch.no_grad()
def probe(model, patterns, config, verify=False):
    """Frozen core retrieval, with scalar resolution of numerically close ranks.

    Scalar and matrix products can round differently at a hard rank boundary.
    Resolve close cases through the original scalar forward path, rather than
    letting batching choose an ensemble or a near-zero decoder classification.
    """
    continuous = model(patterns).clone()
    ca1 = model.ca1.clone()
    ordered = model.ca1_hat.sort(dim=-1, descending=True).values
    gap = ordered[:, model.ca1_k-1] - ordered[:, model.ca1_k]
    epsilon = torch.finfo(model.ecout_ca1.dtype).eps
    # Decoder has exactly K nonzero inputs; sign alone determines threshold .5.
    decoder_guard = max(1e-5, float(2 * model.ca1_k**2 * epsilon * model.ecout_ca1.abs().max()))
    ambiguous = (gap <= config["ca1_numeric_guard"]) | (model.ecout_hat.abs().min(-1).values <= decoder_guard)
    for index in torch.where(ambiguous)[0].tolist():
        continuous[index] = model(patterns[index])
        ca1[index] = model.ca1
    binary = (continuous >= config["storage"]["output_threshold"]).float()
    if verify:
        indices = range(len(patterns)) if verify == "all" else np.unique(np.linspace(0, len(patterns)-1, min(9, len(patterns))).astype(int))
        for index in indices:
            scalar = (model(patterns[index]) >= config["storage"]["output_threshold"]).float()
            if not torch.equal(model.ca1, ca1[index]) or not torch.equal(scalar, binary[index]):
                raise RuntimeError(f"Scalar/batch binary retrieval differs beyond the numerical guard, query={index}")
    return binary.numpy(), ca1.numpy(), int(ambiguous.sum())


@torch.no_grad()
def retention(model, patterns, instructions, config, verify_all=False):
    n = len(patterns)
    cosine = np.full((n, n), np.nan, dtype=np.float32)
    alignment = cosine.copy()
    exact = np.zeros((n, n), dtype=bool)
    immediate_output = np.empty_like(patterns.numpy())
    fallbacks, memories = [], []
    frozen = {name: p.clone() for name, p in model.state_dict().items() if name != "ca1_ca3"}
    for t, (pattern, instruction) in enumerate(zip(patterns, instructions)):
        model.store(pattern, alpha=config["storage"]["alpha"], R=config["storage"]["salience"], IS=instruction)
        before = model.ca1_ca3.clone()
        verify = "all" if verify_all else t + 1 in config["verification_loads"]
        output, ca1, fallback = probe(model, patterns[:t+1], config, verify)
        if not torch.equal(before, model.ca1_ca3):
            raise RuntimeError("Frozen binary probes changed associative memory")
        cosine[t, :t+1] = row_cosine(patterns[:t+1].numpy(), output)
        alignment[t, :t+1] = (ca1 * instructions[:t+1].numpy()).sum(-1) / model.ca1_k
        exact[t, :t+1] = np.equal(ca1, instructions[:t+1].numpy()).all(-1)
        immediate_output[t] = output[-1]
        fallbacks.append(fallback)
        if t + 1 in config["saved_memory_loads"]:
            memories.append(before.numpy())
    if any(not torch.equal(p, model.state_dict()[name]) for name, p in frozen.items()):
        raise RuntimeError("Frozen encoder, decoder, gains or projection changed")
    if not np.isfinite(cosine[np.tril_indices(n)]).all():
        raise FloatingPointError("Nonfinite binary recall")
    return dict(cosine=cosine, alignment=alignment, exact=exact, immediate_output=immediate_output,
                scalar_fallback_counts=np.array(fallbacks), memory_checkpoints=np.stack(memories),
                final_memory=model.ca1_ca3.clone().numpy())


def replicate(config, seed, folder, pilot=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    training, validation, patterns, positions = datasets(config, seed)
    torch.manual_seed(seed_value(seed, config["streams"]["pretraining"]))
    model = MTL(config["network"])
    if model.ca1_ca3.any():
        raise RuntimeError("Pretraining must start with zero associative memory")
    settings = config["pretraining"]
    pretraining_start = time.perf_counter()
    losses = model.pretrain(training, epochs=settings["epochs"], batch_size=settings["batch_size"], lr=settings["learning_rate"])
    pretraining_seconds = time.perf_counter() - pretraining_start
    model.eval().requires_grad_(False)
    with torch.no_grad():
        validation_output = model(validation, mode="autoencoder")
        validation_mse = float(F.mse_loss(validation_output, validation))
        graded_code = model.encode(patterns)
        graded_output = model.decode(graded_code)
        # Match the scalar historical instruction construction, including ties.
        encoder_instructions = torch.stack([model.instruct(x) for x in patterns])
        binary_output = torch.stack([model.decode(h) for h in encoder_instructions])
    if not all(torch.isfinite(value).all() for value in (graded_output, binary_output, validation_output)):
        raise FloatingPointError("Nonfinite pretrained output")
    torch.save(dict(params=model.params, state_dict=model.state_dict(), losses=losses,
                    validation_mse=validation_mse, zero_associative_memory=True), folder / "autoencoder.pt")
    torch.manual_seed(seed_value(seed, config["streams"]["projection"]))
    projection_model = MTL(config["network"])
    model.ca3_ecin.copy_(projection_model.ca3_ecin)
    model.reset_memory(None, seed_value(seed, config["streams"]["memory"]))
    initial = {name: p.clone() for name, p in model.state_dict().items()}
    torch.save(dict(params=model.params, state_dict=initial), folder / "initial.pt")
    generator = torch.Generator().manual_seed(seed_value(seed, config["streams"]["random_instruction"]))
    random_instructions = random_patterns(len(patterns), model.ca1_size, model.ca1_k, generator)
    instructions = [random_instructions, encoder_instructions]
    for value in instructions:
        assert torch.all(value.sum(-1) == model.ca1_k)
    inputs = dict(training=training.numpy(), validation=validation.numpy(), patterns=patterns.numpy(),
                  positions=positions.numpy(), instructions=torch.stack(instructions).numpy(),
                  direct_graded_output=graded_output.numpy(), direct_binary_output=binary_output.numpy(),
                  direct_graded_cosine=row_cosine(patterns.numpy(), graded_output.numpy()),
                  direct_graded_thresholded_cosine=row_cosine(patterns.numpy(), (graded_output >= .5).numpy()),
                  direct_binary_cosine=row_cosine(patterns.numpy(), (binary_output >= .5).numpy()),
                  direct_graded_mse=((graded_output.numpy() - patterns.numpy()) ** 2).mean(-1),
                  pretraining_loss=np.array(losses), projection=initial["ca3_ecin"].numpy(), initial_memory=initial["ca1_ca3"].numpy())
    np.savez_compressed(folder / "inputs.npz", **inputs)
    evaluation_start = time.perf_counter()
    results = []
    for condition, target in zip(config["storage"]["conditions"], instructions):
        model.load_state_dict(initial)
        # The same exact pretrained state and initial memory precede each condition.
        for name, p in model.state_dict().items():
            assert torch.equal(p, initial[name])
        results.append(retention(model, patterns, target, config, verify_all=pilot))
    generator = torch.Generator().manual_seed(seed_value(seed, config["streams"]["target_null"]))
    target_null = torch.cat([random_patterns(len(patterns), size, active, generator)
                             for size, active in ((100, 8), (160, 40))], -1).numpy()
    generator = torch.Generator().manual_seed(seed_value(seed, config["streams"]["output_null"]))
    shared_ranks = [torch.rand(len(patterns), size, generator=generator).argsort(-1).argsort(-1).numpy()
                    for size in (100, 160)]
    matched, null_cosines = [], []
    for result in results:
        output = result["immediate_output"]
        null = np.concatenate([(ranks < part.sum(-1, keepdims=True)).astype(np.float32)
                                for ranks, part in zip(shared_ranks, np.split(output, [100], axis=-1))], -1)
        matched.append(null)
        null_cosines.append(row_cosine(patterns.numpy(), null))
    np.savez_compressed(folder / "arrays.npz",
        **{name: np.stack([r[name] for r in results]) for name in results[0]},
        target_null=target_null, target_null_cosine=row_cosine(patterns.numpy(), target_null),
        output_null=np.stack(matched), output_null_cosine=np.stack(null_cosines),
        saved_memory_loads=np.array(config["saved_memory_loads"]), condition_names=np.array(config["storage"]["conditions"]))
    report = dict(seed=seed, status="complete", pretraining_seconds=pretraining_seconds,
        evaluation_seconds=time.perf_counter()-evaluation_start, total_seconds=time.perf_counter()-start,
        validation_mse=validation_mse, final_training_mse=losses[-1],
        learned_gains={name: float(model.temperature(name)) for name in ("is_beta", "ecout_beta")},
        memory_probability=model.ca1_ca3_p,
        artifact_sha256={name: sha256(folder / name) for name in ("autoencoder.pt", "initial.pt", "inputs.npz", "arrays.npz")})
    write_json(folder / "complete.json", report)
    print(f"binary seed={seed} training={pretraining_seconds:.1f}s total={report['total_seconds']:.1f}s "
          f"validation MSE={validation_mse:.5f}", flush=True)
    return report


def worker(job):
    config, seed, folder = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        return replicate(config, seed, folder)
    except Exception:
        write_json(Path(folder) / "failure.json", dict(seed=seed, reason=traceback.format_exc()))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = json.loads(args.config.read_text())
    if args.pilot:
        config.update(seeds=[config["pilot_seed"]], patterns=200, pilot=True)
        config["saved_memory_loads"] = [1, 100, 200]
        config["verification_loads"] = [1, 10, 100, 200]
    assert len(set(config["seeds"])) == len(config["seeds"])
    if not args.pilot:
        assert config["pilot_seed"] not in config["seeds"]
    output = args.output or ROOT / ("runs/binary_replication_pilot" if args.pilot else "src/results/binary_replication")
    sources = [Path(__file__), ROOT / "src/experiments/followup_common.py", ROOT / "src/experiments/preprint_common.py",
               *[ROOT / f"src/core/binary/{name}.py" for name in ("model", "utils", "track", "parameters")]]
    lock_design(output, config, sources)
    if args.pilot:
        report = replicate(config, config["pilot_seed"], output / f"seed_{config['pilot_seed']}", pilot=True)
        write_json(output / "pilot.json", dict(**report,
            estimated_full_network_seconds=report["pretraining_seconds"] + report["evaluation_seconds"] * 25,
            budget_decision="ten networks at CA1=512; no binary size extension; retain full pretraining and 1000-event horizon"))
        return
    jobs = [(config, seed, str(output / f"seed_{seed}")) for seed in config["seeds"]
            if not (output / f"seed_{seed}" / "complete.json").exists()]
    if jobs:
        with ProcessPoolExecutor(max_workers=config["workers"], mp_context=mp.get_context("spawn")) as pool:
            list(pool.map(worker, jobs))
    write_json(output / "completion.json", dict(networks=len(config["seeds"]), failed_seeds=[],
        included_seeds=config["seeds"], config_sha256=sha256(output / "config.json")))


if __name__ == "__main__":
    main()
