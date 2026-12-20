"""Post-hoc reconstruction and query-information controls for the manuscript.

PYTHONPATH=src python article/reproducibility/posthoc_controls.py controls
PYTHONPATH=src python article/reproducibility/posthoc_controls.py legacy

The legacy phase reconstructs the three original optimized test networks before
probing disjoint nonstored inputs. The controls phase regenerates matched query
baselines and structured split overlaps. Neither phase selects or retunes any
parameters. Reference code and results are read only. New outputs default to
runs/manuscript_controls; --out selects a separate output directory.
"""
from pathlib import Path
import argparse
import itertools
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/manuscript_controls"
RESULTS = ROOT / "src/results"
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def read(path):
    return json.loads(Path(path).read_text())


def estimate(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    sem = x.std(ddof=1) / np.sqrt(n)
    critical = {3: 4.302652729911275, 10: 2.2621571628540993,
                20: 2.093024054408263}[n]
    result = dict(mean=float(x.mean()), sem=float(sem), n=n,
                  ci95=(x.mean() + np.array([-1, 1])*critical*sem).tolist(),
                  individual=x.tolist(), positive=int(np.sum(x > 0)))
    if n <= 10:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)))
        null = (signs*x).mean(axis=-1)
        result['two_sided_sign_flip_p'] = float(np.mean(np.abs(null) >= abs(x.mean()) - 1e-14))
    return result


def cosine(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return np.einsum('ij,ij->i', x, y) / np.maximum(
        np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1), 1e-12)


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x, -700, 700)))


def sparse(z, k, beta):
    ordered = np.sort(z, axis=-1)[..., ::-1]
    threshold = ordered[..., k-1:k+1].mean(axis=-1, keepdims=True)
    return sigmoid(beta*(z-threshold))


def numpy_probe(x, p, w, decoder, memory, size):
    keys = sparse(x.astype(float) @ p.astype(float).T,
                  memory['k_ca3'], memory['beta_ca3'])
    hidden = sparse(keys @ w.astype(float).T, size//10, memory['beta_ca1'])
    return sigmoid(25*(hidden @ decoder.astype(float).T)), keys


def legacy():
    from experiments.retention_evolution.search import prepare
    from experiments.preprint_common import build_mtl, run_mtl, sparse_patterns
    from experiments.accuracy_capacity import recall_matrix
    config = read(RESULTS/'retention_evolution/config.json')
    prepared = prepare(config['search']['test_seeds'], config)
    results = []
    for seed, ae, patterns in prepared:
        # Reconstruct the historical splits exactly; prepare() only returns storage.
        rng = np.random.default_rng(seed)
        _, seen = sparse_patterns(2000, 50, 5, rng)
        validation, seen = sparse_patterns(250, 50, 5, rng, seen)
        x, seen = sparse_patterns(200, 50, 5, rng, seen)
        np.testing.assert_array_equal(x, patterns)
        # New diagnostic set was never used by the autoencoder or memory.
        novel, _ = sparse_patterns(2000, 50, 5, rng, seen)
        with torch.no_grad():
            decoder = ae.decoder[0].weight.numpy().copy()
        for rule in ['base', 'err2']:
            settings = {**config['memory_by_rule'][rule],
                        **read(RESULTS/f'retention_evolution/{rule}/best_parameters.json')}
            model = build_mtl(ae, settings, seed+100)
            c = recall_matrix(model, patterns)
            old = np.load(RESULTS/f'retention_evolution/{rule}/optimized/arrays.npz')['quality']
            idx = config['search']['test_seeds'].index(seed)
            reconstructed = (c-.2)/.8
            max_error = float(np.nanmax(np.abs(reconstructed-old[idx])))
            record = dict(seed=seed, rule=rule, maximum_archived_quality_error=max_error,
                          parameters=settings)
            p = model.W_ei_ca3.detach().numpy()
            w = model.W_ca3_ca1.detach().numpy()
            for split, probes in [('stored', patterns), ('validation', validation), ('novel', novel)]:
                y, _ = numpy_probe(probes, p, w, decoder, settings, 50)
                scores = cosine(probes, y)
                record[split+'_cosine'] = float(scores.mean())
                record[split+'_fraction_096'] = float(np.mean(scores >= .96))
                np.savez_compressed(OUT/f'legacy_{rule}_{seed}_{split}.npz', inputs=probes, output=y, cosine=scores)
            results.append(record)
            print(json.dumps(record), flush=True)
    write('legacy_retention_diagnostic.json', results)


def controls():
    from experiments.preprint_common import cue_track, seed_value
    from experiments.input_dropout import degrade, position_accuracy, cue_accuracy
    from core.datagen import make_cues
    report = {}
    config = read(RESULTS/'preprint/figure_2/config.json')
    overlaps = []
    for seed in config['seeds']:
        rng = np.random.default_rng(seed_value(seed, 1))
        arrays = []
        for count, stream in [(2000, 40), (250, 41), (28, 42)]:
            laps = max(2, int(np.ceil(count/50)))
            schedule = [[0, 1] if lap % 2 == 0 else [1, 0] for lap in range(laps)]
            values = cue_track(laps, config['track'], schedule, seed_value(seed, stream)).reshape(-1, 50)
            arrays.append(values[rng.permutation(len(values))[:count]])
        train, validation, memories = [{row.tobytes() for row in x} for x in arrays]
        overlaps.append(dict(seed=seed, memories_repeated_in_pretraining=sum(row.tobytes() in train for row in arrays[2]),
            unique_memory_vectors=len(memories), n_memory_presentations=28,
            validation_vectors_repeated_in_pretraining=sum(row.tobytes() in train for row in arrays[1])))
    report['compatibility_structured_split_overlaps'] = overlaps
    config = read(RESULTS/'preprint/figure_3/config.json')
    results = []
    for seed in config['seeds']:
        track = config['track']
        target = cue_track(track['training_laps'], track,
            [[0, 1]]*track['training_laps'], seed_value(seed, 1))[-1]
        values = []
        for f, fraction in enumerate(config['degradation']['fractions']):
            position, cue = [], []
            for mask in range(config['degradation']['masks_per_fraction']):
                for modality, metric, destination, substream in [
                        ('mec', position_accuracy, position, 1), ('lec', cue_accuracy, cue, 0)]:
                    rng = np.random.default_rng(np.random.SeedSequence([seed, 0, f, mask, substream]))
                    query, _ = degrade(target, fraction, modality, rng)
                    if modality == 'mec':
                        destination.append(metric(query, target))
                    else:
                        destination.append(metric(query, make_cues(2, 25, fixed=True), track['cue_positions']))
            values.append(dict(position_accuracy=float(np.mean(position)), cue_accuracy=float(np.mean(cue))))
        results.append(values)
    position = np.array([[r['position_accuracy'] for r in v] for v in results])
    cue = np.array([[r['cue_accuracy'] for r in v] for v in results])
    with np.load(RESULTS/'preprint/figure_3/arrays.npz') as data:
        model = data['mec_position_accuracy'][:, :, 0].mean(-1)
        report['input_copy_control'] = dict(position_accuracy_mean=position.mean(0).tolist(),
            cue_accuracy_mean=cue.mean(0).tolist(),
            model_minus_copy_by_dropout={rule: {str(dropped): estimate(model[r, :, f]-position[:, f])
                for f, dropped in enumerate([0, 6, 12, 19, 22, 25])}
                for r, rule in enumerate(['base', 'err2'])},
            interpretation='Retrospective information-in-query baseline using the published target templates and masks')
    write('additional_controls.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["legacy", "controls"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[args.phase]()
