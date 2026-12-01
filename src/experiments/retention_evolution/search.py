"""CMA-ES for high-fidelity sequential retention, with held-out evaluation."""
from pathlib import Path
import sys
SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
import atexit
import copy
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.retention_evolution.cma_es import CMAES
from experiments.cue_exchange import SETTINGS
from experiments.preprint_common import (
    REFERENCE_MTL_PARAMETERS, apply_reference_parameters, build_mtl,
    pack_autoencoder, recall_quality, row_cosine, run_mtl, sparse_patterns,
    train_autoencoder, unpack_autoencoder,
)
from experiments.accuracy_capacity import recall_matrix, plot

NAMES = ["ca3_inputs_per_unit", "k_ca3", "beta_ca3", "beta_ca1", "alpha"]
LOW = np.array([1, 1, 5, 5, .001])
HIGH = np.array([50, 20, 400, 200, .8])
BASE = np.array([REFERENCE_MTL_PARAMETERS[name] for name in NAMES])


def encode(values):
    return (np.log(values)-np.log(LOW))/(np.log(HIGH)-np.log(LOW))


def decode(latent):
    values = np.exp(np.log(LOW)+np.clip(latent, 0, 1)*(np.log(HIGH)-np.log(LOW)))
    values[:2] = np.rint(values[:2])
    return dict(zip(NAMES, [int(v) if i < 2 else float(v) for i, v in enumerate(values)]))


def prepare(seeds, config):
    prepared = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        train, seen = sparse_patterns(config["compatibility"]["training_patterns"], config["dimension"], config["active"], rng)
        validation, seen = sparse_patterns(config["compatibility"]["validation_patterns"], config["dimension"], config["active"], rng, seen)
        patterns, _ = sparse_patterns(config["patterns"], config["dimension"], config["active"], rng, seen)
        ae, mse = train_autoencoder(train, validation, config, seed)
        prepared.append((seed, ae, patterns))
        print(f"prepared seed={seed} AE MSE={mse:.6f}", flush=True)
    return prepared


def objective(qualities, threshold):
    """One extra strict success outweighs every possible tie-breaker gain."""
    strict = sum(int(np.sum(q >= threshold)) for q in qualities)
    # Give partial credit in the last 0.05 quality units below threshold.
    near_threshold_width = .05
    tie_weight = .25
    proximity = (np.concatenate(qualities) - (threshold - near_threshold_width)) / near_threshold_width
    return strict + tie_weight * float(np.clip(proximity, 0, 1).mean()), strict


def plot_retained(output, config):
    """Expose the strict counts that mean recall curves can hide."""
    fig, axes = plt.subplots(1, 2, figsize=(8,4), constrained_layout=True)
    loads = np.array(config["checkpoints"])
    for label in ("baseline", "optimized"):
        with np.load(output/label/"arrays.npz") as data:
            q = data["quality"]
        counts = np.sum(q[:,loads-1,:] >= config["threshold"],axis=-1)
        line, = axes[0].plot(loads, counts.mean(axis=0), label=label)
        if len(counts) > 1:
            sem = counts.std(axis=0,ddof=1)/np.sqrt(len(counts))
            axes[0].fill_between(loads,counts.mean(axis=0)-sem,counts.mean(axis=0)+sem,
                                 alpha=.15,color=line.get_color())
        axes[1].hist(q[:,-1,:].ravel(),bins=np.linspace(-.25,1,26),
                     histtype="step",label=label)
    axes[0].set(xlabel="Patterns stored",ylabel="Number recalled above threshold",
                title=f"Held-out strict retention (quality ≥ {config['threshold']})")
    axes[1].axvline(config["threshold"],color="0.4",ls=":")
    axes[1].set(xlabel="Final recall quality",ylabel="Memory count across test seeds",
                title="Final quality distribution")
    for ax in axes:
        ax.legend()
    fig.savefig(output/"strict_retention_comparison.png",dpi=180)
    plt.close(fig)


def evaluate(parameters, rule, prepared, config, full=False):
    qualities, matrices = [], []
    for seed, ae, patterns in prepared:
        memory = {**config["memory_by_rule"][rule], **parameters}
        model = build_mtl(ae, memory, seed+100)
        if full:
            matrix = recall_quality(recall_matrix(model, patterns))
            matrices.append(matrix)
            qualities.extend(matrix[i-1, :i] for i in config["checkpoints"])
            continue
        previous = 0
        for end in config["checkpoints"]:
            run_mtl(model, patterns[previous:end], learn=True)
            for record in model.recordings.values():
                record.clear()
            output, _, _ = run_mtl(model, patterns[:end], learn=False)
            qualities.append(recall_quality(row_cosine(patterns[:end], output)))
            for record in model.recordings.values():
                record.clear()
            previous = end
    score, count = objective(qualities, config["threshold"])
    return dict(score=score, strict_count=count,
                mean_count_per_checkpoint=count/(len(prepared)*len(config["checkpoints"]))), matrices


_WORK = None

def initialize_worker(prepared, config):
    global _WORK
    torch.set_num_threads(1)
    _WORK = ([(seed, unpack_autoencoder(ae), patterns) for seed, ae, patterns in prepared], config)


def evaluate_worker(job):
    parameters, rule = job
    return evaluate(parameters, rule, *_WORK)[0]


def plot_parameters(output, history):
    """Compare population exploration and generation winners in log bounds."""
    generations = sorted(set(h["generation"] for h in history))
    groups = [[h for h in history if h["generation"] == g] for g in generations]
    winners = [max(group, key=lambda h: h["score"]) for group in groups]
    values = np.array([[h["parameters"][name] for name in NAMES] for h in winners])
    normalized = (np.log(values)-np.log(LOW))/(np.log(HIGH)-np.log(LOW))
    population = np.array([np.mean([encode(np.array([h["parameters"][name] for name in NAMES]))
                                      for h in group], axis=0) for group in groups])
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), constrained_layout=True)
    for ax, matrix, title in zip(axes, (normalized, population),
                                ("Generation winner", "Population mean in search coordinates")):
        image = ax.imshow(matrix.T, aspect="auto", vmin=0, vmax=1, cmap="viridis",
                          interpolation="nearest")
        ax.set_yticks(range(len(NAMES)), NAMES)
        ticks = np.unique(np.linspace(0,len(generations)-1,min(10,len(generations))).astype(int))
        ax.set_xticks(ticks, [generations[i] for i in ticks])
        ax.set(xlabel="Generation",title=title)
        fig.colorbar(image,ax=ax,label="Position within log search bounds (0–1)")
    temporary = output/"parameters.tmp.png"
    fig.savefig(temporary,dpi=150)
    temporary.replace(output/"parameter_evolution.png")
    plt.close(fig)
    (output/"generation_winner_parameters.json").write_text(json.dumps([
        dict(generation=g, **h["parameters"]) for g,h in zip(generations,winners)],indent=2))


def update_live(output, history, best, best_metrics, rule, train, config, refresh_accuracy):
    plot_parameters(output, history)
    fig, ax = plt.subplots(figsize=(8,4))
    generations = sorted(set(h["generation"] for h in history))
    groups = [[h["score"] for h in history if h["generation"] == g] for g in generations]
    ax.plot(generations, [max(v) for v in groups], label="Generation best")
    ax.plot(generations, [np.mean(v) for v in groups], label="Generation mean")
    ax.plot(generations, np.maximum.accumulate([max(v) for v in groups]), label="Best sampled so far")
    ax.axhline(best_metrics["score"], ls=":", label="Incumbent (includes baseline)")
    ax.set(xlabel="Generation", ylabel="Strict retention objective", title=rule)
    ax.legend()
    temporary = output/"progress.tmp.png"
    fig.savefig(temporary,dpi=140)
    temporary.replace(output/"live_scores.png")
    plt.close(fig)
    if refresh_accuracy:
        _, matrices = evaluate(best,rule,train,config,full=True)
        folder = output/"live_best"
        folder.mkdir(exist_ok=True)
        pc = copy.deepcopy(config)
        pc.update(plasticity_rules=[rule], seeds=[s[0] for s in train])
        pc["memory_by_rule"][rule].update(best)
        plot(folder,np.stack(matrices)[None],pc)
    (output/"live.html").write_text(
        '<html><head><meta http-equiv="refresh" content="5"></head><body>'
        f'<h2>{rule}: generation {generations[-1]} — best score {best_metrics["score"]:.3f}</h2>'
        '<p>Search seeds only; accuracy updates when the incumbent changes.</p>'
        '<img width="800" src="live_scores.png">'
        '<img width="100%" src="parameter_evolution.png">'
        '<img width="100%" src="live_best/accuracy_capacity.png"></body></html>')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--generations", type=int, default=40)
    p.add_argument("--population", type=int, default=18)
    p.add_argument("--patterns", type=int, default=200)
    p.add_argument("--threshold", type=float, default=.95)
    p.add_argument("--seeds", nargs="+", type=int, default=[61001,61002,61003])
    p.add_argument("--test-seeds", nargs="+", type=int, default=[62001,62002,62003])
    p.add_argument("--rules", nargs="+", choices=["base","err2"], default=["base","err2"])
    p.add_argument("--optimizer-seed", type=int, default=74001)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--output", type=Path, default=SRC/"results/retention_evolution")
    a = p.parse_args()
    if a.workers < 1 or a.generations < 1 or a.population < 4 or a.patterns < 2 or not .5 < a.threshold <= 1:
        p.error("Require generations >=1, population >=4, patterns >=2 and .5 < threshold <=1")
    if set(a.seeds) & set(a.test_seeds):
        p.error("Search and test seeds must be disjoint")
    torch.set_num_threads(1)
    config = copy.deepcopy(SETTINGS)
    config.update(patterns=a.patterns, threshold=a.threshold, plasticity_rules=a.rules)
    apply_reference_parameters(config)
    if a.quick:
        a.generations, a.population = 2, 4
        a.seeds, a.test_seeds = a.seeds[:1], a.test_seeds[:1]
        config["patterns"] = 30
        config["autoencoder"]["epochs"] = 16
    config["checkpoints"] = sorted(set(range(20,config["patterns"]+1,10)) | {config["patterns"]})
    a.output.mkdir(parents=True, exist_ok=True)
    config["search"] = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    (a.output/"config.json").write_text(json.dumps(config,indent=2))
    train = prepare(a.seeds, config)
    test = prepare(a.test_seeds, config)
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"
    pool = ProcessPoolExecutor(max_workers=min(a.workers,a.population), mp_context=mp.get_context("spawn"),
                               initializer=initialize_worker, initargs=([(seed,pack_autoencoder(ae),patterns) for seed,ae,patterns in train],config)) if a.workers > 1 else None
    if pool:
        atexit.register(pool.shutdown)
    for rule in a.rules:
        output = a.output/rule
        output.mkdir(exist_ok=True)
        optimizer = CMAES(encode(BASE), a.population, sigma=.2, seed=a.optimizer_seed)
        baseline = decode(encode(BASE))
        best = baseline
        best_metrics, _ = evaluate(best,rule,train,config)
        history = []
        for generation in range(a.generations):
            samples = optimizer.ask()
            scores = []
            previous_best = best_metrics["score"]
            candidates = [decode(latent) for latent in samples]
            metrics_list = list(pool.map(evaluate_worker, [(parameters,rule) for parameters in candidates])) if pool else [evaluate(parameters,rule,train,config)[0] for parameters in candidates]
            for parameters, metrics in zip(candidates, metrics_list):
                scores.append(metrics["score"])
                history.append(dict(generation=generation,parameters=parameters,**metrics))
                if metrics["score"] > best_metrics["score"]:
                    best, best_metrics = parameters, metrics
            # Bounds penalize latent violations; never tell CMA clipped samples.
            penalty = np.sum((samples-np.clip(samples,0,1))**2,axis=1)
            optimizer.tell(samples, -np.array(scores)+penalty)
            (output/"history.json").write_text(json.dumps(history,indent=2))
            (output/"best_parameters.json").write_text(json.dumps(best,indent=2))
            update_live(output,history,best,best_metrics,rule,train,config, generation == 0 or best_metrics["score"] > previous_best)
            print(f"{rule} generation={generation} best={best_metrics}",flush=True)
        report = dict(search_best=best_metrics)
        for label, parameters in (("baseline",baseline),("optimized",best)):
            metrics, matrices = evaluate(parameters,rule,test,config,full=True)
            report[label] = metrics
            folder = output/label
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/"arrays.npz", quality=np.stack(matrices), seeds=a.test_seeds)
            plot_config = copy.deepcopy(config)
            plot_config.update(plasticity_rules=[rule],seeds=a.test_seeds)
            plot_config["memory_by_rule"][rule].update(parameters)
            plot(folder,np.stack(matrices)[None],plot_config)
        (output/"held_out_comparison.json").write_text(json.dumps(report,indent=2))
        plot_retained(output, config)
        fig, ax = plt.subplots()
        values = np.array([h["score"] for h in history])
        ax.plot(np.maximum.accumulate(values))
        ax.set(xlabel="Candidate evaluation",ylabel="Best strict-retention objective",title=rule)
        fig.savefig(output/"search_progress.png",dpi=150)
        plt.close(fig)

    if pool:
        pool.shutdown()


if __name__ == "__main__":
    main()
