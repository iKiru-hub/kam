"""Select one common retention vector on development networks, then validate.

PYTHONPATH=src python -m experiments.retention_validation.run --stage pilot
PYTHONPATH=src python -m experiments.retention_validation.run --stage all
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from experiments.followup_common import (
    ROOT, core_sources, load_graded, lock_design, prepare_graded, sha256, write_json,
)
from experiments.population_size.run import frozen_probe
from experiments.preprint_common import build_mtl, row_cosine, run_mtl, seed_value
from experiments.retention_evolution.cma_es import CMAES

CONFIG = Path(__file__).with_name("config.json")
NAMES = ["ca3_inputs_per_unit", "k_ca3", "beta_ca3", "beta_ca1", "alpha"]


def coordinates(config, values=None, latent=None):
    low, high = np.array([config["bounds"][name] for name in NAMES], dtype=float).T
    if values is not None:
        return (np.log([values[name] for name in NAMES]) - np.log(low)) / (np.log(high) - np.log(low))
    decoded = np.exp(np.log(low) + np.clip(latent, 0, 1) * (np.log(high) - np.log(low)))
    decoded = np.clip(decoded, low, high)
    decoded[:2] = np.rint(decoded[:2])
    return {name: int(v) if i < 2 else float(v) for i, (name, v) in enumerate(zip(NAMES, decoded))}


def clear_recordings(model):
    for recording in model.recordings.values():
        recording.clear()


def evaluate_model(ae, inputs, memory, projection_seed, config, full=False):
    """Actual core storage updates; frozen batched probes at declared loads."""
    model = build_mtl(ae, memory, projection_seed)
    patterns = inputs["patterns"]
    n = len(patterns)
    cosine = np.full((n, n), np.nan, dtype=np.float32) if full else None
    alignment = cosine.copy() if full else None
    mse = cosine.copy() if full else None
    probes, snapshots = [], []
    frozen = {name: p.clone() for name, p in model.state_dict().items() if name != "W_ca3_ca1"}
    for t in range(n):
        run_mtl(model, patterns[t:t+1], learn=True)
        clear_recordings(model)
        if full or t + 1 in config["checkpoint_loads"]:
            before = model.W_ca3_ca1.detach().clone()
            output, ca1, _ = frozen_probe(model, patterns[:t+1])
            if not torch.equal(before, model.W_ca3_ca1):
                raise RuntimeError("Frozen probes changed associative weights")
            c = row_cosine(patterns[:t+1], output)
            if not np.isfinite(c).all():
                raise FloatingPointError("Nonfinite recall")
            if t + 1 in config["checkpoint_loads"]:
                probes.append(c)
            if full:
                cosine[t, :t+1] = c
                alignment[t, :t+1] = row_cosine(inputs["instructions"][:t+1], ca1)
                mse[t, :t+1] = ((output - patterns[:t+1]) ** 2).mean(-1)
                if t + 1 in config["saved_memory_loads"]:
                    snapshots.append(before.numpy())
    if any(not torch.equal(p, model.state_dict()[name]) for name, p in frozen.items()):
        raise RuntimeError("A frozen pathway changed during storage")
    return dict(probes=np.concatenate(probes), cosine=cosine, alignment=alignment, mse=mse,
                projection=model.W_ei_ca3.detach().numpy(), final_memory=model.W_ca3_ca1.detach().numpy(),
                memory_checkpoints=np.stack(snapshots) if full else None)


def objective(probes_by_rule, threshold):
    """Symmetric per-probe objective: one success outweighs all tie breaking."""
    per_rule, all_probes = {}, []
    for rule, parts in probes_by_rule.items():
        values = np.concatenate(parts)
        strict = int(np.sum(values >= threshold))
        near = np.clip(((values - .2) / .8 - .90) / .05, 0, 1)
        per_rule[rule] = dict(strict_count=strict, near_threshold_mean=float(near.mean()), probes=len(values))
        all_probes.append(values)
    values = np.concatenate(all_probes)
    count = sum(r["strict_count"] for r in per_rule.values())
    tie = float(np.clip(((values - .2) / .8 - .90) / .05, 0, 1).mean())
    return dict(score=count + .25 * tie, strict_count=count, near_threshold_mean=tie, per_rule=per_rule)


def candidate(parameters, prepared, config):
    probes = {rule: [] for rule in config["plasticity_rules"]}
    for seed, ae, inputs in prepared:
        for rule in config["plasticity_rules"]:
            memory = {**config["reference"], **parameters, "plasticity_rule": rule}
            result = evaluate_model(ae, inputs, memory, seed_value(seed, config["streams"]["projection"]), config)
            probes[rule].append(result["probes"])
    return objective(probes, config["cosine_threshold"])


def prepare_stage(output, config, stage):
    sizes = [config["selection_size"]] if stage == "development" else config["sizes"]
    seeds = config["development_seeds"] if stage == "development" else config["test_seeds"]
    for size in sizes:
        for seed in seeds:
            folder = output / stage / f"ca1_{size}" / f"seed_{seed}"
            start = time.perf_counter()
            existed = (folder / "pretraining.json").exists()
            prepare_graded(config, size, seed, folder)
            if not existed:
                print(f"prepared {stage} size={size} seed={seed} in {time.perf_counter()-start:.1f}s", flush=True)


def prepared_development(output, config):
    size = config["selection_size"]
    return [(seed, *load_graded(config, size, output / "development" / f"ca1_{size}" / f"seed_{seed}"))
            for seed in config["development_seeds"]]


_WORK = None


def initialize_worker(output, config):
    global _WORK
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _WORK = prepared_development(Path(output), config), config


def candidate_worker(parameters):
    return candidate(parameters, *_WORK)


def search(output, config):
    if (output / "selected.json").exists():
        return
    if (output / "test_opened.json").exists():
        raise ValueError("Cannot select after opening test networks")
    prepare_stage(output, config, "development")
    prepared = prepared_development(output, config)
    start = time.perf_counter()
    best = {name: config["reference"][name] for name in NAMES}
    best_metrics = candidate(best, prepared, config)
    history = [dict(generation=-1, candidate=-1, parameters=best.copy(), **best_metrics)]
    write_json(output / "history.json", history)
    settings = config["search"]
    optimizer = CMAES(coordinates(config, values=best), population=settings["population"],
                      sigma=settings["initial_sigma"], seed=settings["optimizer_seed"])
    with ProcessPoolExecutor(max_workers=settings["workers"], mp_context=mp.get_context("spawn"),
                             initializer=initialize_worker, initargs=(str(output), config)) as pool:
        for generation in range(settings["generations"]):
            samples = optimizer.ask()
            parameters = [coordinates(config, latent=value) for value in samples]
            metrics_list = list(pool.map(candidate_worker, parameters))
            for index, (parameter, metrics) in enumerate(zip(parameters, metrics_list)):
                history.append(dict(generation=generation, candidate=index, parameters=parameter, **metrics))
                if metrics["score"] > best_metrics["score"]:
                    best, best_metrics = parameter, metrics
            penalties = np.sum((samples - np.clip(samples, 0, 1)) ** 2, axis=1)
            optimizer.tell(samples, -np.array([m["score"] for m in metrics_list]) + penalties)
            write_json(output / "history.json", history)
            write_json(output / "progress.json", dict(generation=generation, best_parameters=best,
                       best_metrics=best_metrics, elapsed_seconds=time.perf_counter()-start))
            print(f"generation={generation+1}/{settings['generations']} shared strict={best_metrics['strict_count']} "
                  f"per-rule={[r['strict_count'] for r in best_metrics['per_rule'].values()]} "
                  f"elapsed={time.perf_counter()-start:.0f}s", flush=True)
    write_json(output / "selected.json", dict(parameters=best, development_metrics=best_metrics,
        frozen_at_utc=datetime.now(timezone.utc).isoformat(), config_sha256=sha256(output / "config.json"),
        history_sha256=sha256(output / "history.json"), candidates_evaluated=len(history),
        test_networks_prepared=False, search_seconds=time.perf_counter()-start))


def evaluate_stage(output, config, stage):
    selected = json.loads((output / "selected.json").read_text())
    if selected["config_sha256"] != sha256(output / "config.json"):
        raise ValueError("Selected parameters are not linked to this design")
    if selected["history_sha256"] != sha256(output / "history.json"):
        raise ValueError("Selection history was changed after freezing")
    if stage == "test":
        marker = output / "test_opened.json"
        if marker.exists():
            if json.loads(marker.read_text())["selected_sha256"] != sha256(output / "selected.json"):
                raise ValueError("Selected vector changed after test evaluation began")
        else:
            write_json(marker, dict(selected_sha256=sha256(output / "selected.json"),
                       opened_at_utc=datetime.now(timezone.utc).isoformat()))
        prepare_stage(output, config, stage)
    sizes = [config["selection_size"]] if stage == "development" else config["sizes"]
    seeds = config["development_seeds"] if stage == "development" else config["test_seeds"]
    for size in sizes:
        for seed in seeds:
            folder = output / stage / f"ca1_{size}" / f"seed_{seed}"
            if (folder / "arrays.npz").exists():
                continue
            ae, inputs = load_graded(config, size, folder)
            values = []
            for regime, parameters in (("reference", config["reference"]), ("selected", selected["parameters"])):
                for rule in config["plasticity_rules"]:
                    memory = {**config["reference"], **parameters, "plasticity_rule": rule}
                    values.append(evaluate_model(ae, inputs, memory,
                        seed_value(seed, config["streams"]["projection"]), config, full=True))
            np.savez_compressed(folder / "arrays.npz",
                **{name: np.stack([r[name] for r in values]) for name in
                   ("cosine", "alignment", "mse", "projection", "final_memory", "memory_checkpoints")},
                initial_memory=np.zeros((size, config["reference"]["ca3_dimension"]), dtype=np.float32),
                condition_names=np.array(["reference/base", "reference/err2", "selected/base", "selected/err2"]),
                saved_memory_loads=np.array(config["saved_memory_loads"]))
            write_json(folder / "evaluation.json", dict(selected_sha256=sha256(output / "selected.json"),
                       arrays_sha256=sha256(folder / "arrays.npz"), stage=stage, size=size, seed=seed))
            print(f"evaluated {stage} size={size} seed={seed}", flush=True)


def pilot(output, config):
    results = []
    for size in config["sizes"]:
        seed = config["pilot_seed"]
        folder = output / f"ca1_{size}" / f"seed_{seed}"
        start = time.perf_counter()
        prepare_graded(config, size, seed, folder)
        train_seconds = time.perf_counter() - start
        ae, inputs = load_graded(config, size, folder)
        start = time.perf_counter()
        for rule in config["plasticity_rules"]:
            value = evaluate_model(ae, inputs, {**config["reference"], "plasticity_rule": rule},
                                  seed_value(seed, config["streams"]["projection"]), config, full=True)
            assert value["cosine"].shape == (200, 200)
        full_seconds = time.perf_counter() - start
        start = time.perf_counter()
        score = candidate(config["reference"], [(seed, ae, inputs)], config)
        checkpoint_seconds = time.perf_counter() - start
        results.append(dict(size=size, pretraining_seconds=train_seconds, two_rule_full_seconds=full_seconds,
                            two_rule_checkpoint_seconds=checkpoint_seconds, metrics=score))
        print(f"pilot size={size}: pretraining={train_seconds:.2f}s, full two-rule={full_seconds:.2f}s, "
              f"checkpoint two-rule={checkpoint_seconds:.2f}s", flush=True)
    estimate = results[0]["two_rule_checkpoint_seconds"] * len(config["development_seeds"]) * (
        1 + config["search"]["generations"] * config["search"]["population"]) / config["search"]["workers"]
    write_json(output / "pilot.json", dict(results=results, estimated_search_seconds=estimate,
        budget_decision="retain 40 generations x 18 candidates, five development networks, four workers; ten new test networks per size"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["pilot", "search", "evaluate", "all"], default="all")
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = json.loads(args.config.read_text())
    assert not set(config["development_seeds"]) & set(config["test_seeds"])
    assert config["pilot_seed"] not in config["development_seeds"] + config["test_seeds"]
    output = args.output or ROOT / ("runs/retention_validation_pilot" if args.stage == "pilot" else "src/results/retention_validation")
    sources = core_sources() + [Path(__file__), ROOT / "src/experiments/retention_evolution/cma_es.py"]
    lock_design(output, config, sources)
    if args.stage == "pilot":
        pilot(output, config)
        return
    if args.stage in ("search", "all"):
        search(output, config)
    if args.stage in ("evaluate", "all"):
        evaluate_stage(output, config, "development")
        evaluate_stage(output, config, "test")


if __name__ == "__main__":
    main()
