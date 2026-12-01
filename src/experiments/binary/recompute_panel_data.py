"""Rerun only the manuscript experiments using the included frozen model.

Read-only probes run immediately after each write, without saving 1,000 full
network copies. Scalar recall and the original write order are preserved.
Every retained tensor is checked against the final source result before saving.
"""
from pathlib import Path
import argparse
import json
import time
import torch
import torch.nn.functional as F
from core.binary import MTL, Track
from core.binary.utils import independent_inputs, random_patterns

ROOT = Path(__file__).resolve().parents[2] / 'results' / 'binary'
LEARNED = ['ca1_ecin', 'ecout_ca1', 'log_is_beta', 'log_ecout_beta']


def assert_frozen(net, initial):
    for key, value in net.state_dict().items():
        if key != 'ca1_ca3':
            if not torch.equal(value, initial[key]):
                raise RuntimeError(f'Frozen pathway changed: {key}')


@torch.no_grad()
def run(output=None):
    output = Path(output) if output else ROOT/'Recomputed_data'
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    torch.set_num_threads(1)
    started = time.monotonic()
    ae = torch.load(ROOT/'autoencoder.pt', map_location='cpu', weights_only=True)
    cfg = json.loads((ROOT/'configs.json').read_text())
    familiar = cfg['familiarization']
    torch.manual_seed(familiar['projection_seed'])
    model = MTL(familiar['net_params']).eval()
    model.reset_memory(familiar['p_initial'], familiar['memory_seed'])
    for key in LEARNED:
        getattr(model, key).copy_(ae['state_dict'][key])
    initial = {key: value.clone() for key, value in model.state_dict().items()}

    def network(params):
        net = MTL(params).eval()
        net.load_state_dict(initial)
        return net

    track = Track(**familiar['track_parameters'])
    laps = track.sample(familiar['n_laps'], familiar['sample_seed'])
    for inputs, salience in zip(laps['X'], laps['R']):
        model.store(inputs, alpha=familiar['alpha'], R=salience)
    data = {'input_lap': laps['X'][0]}

    c = cfg['field']
    net = network(c['net_params'])
    net.ca1_ca3.copy_(model.ca1_ca3)
    neuron = c['neuron']
    net.ca1_ca3[neuron].copy_(initial['ca1_ca3'][neuron])
    other = torch.arange(net.ca1_size) != neuron
    background = net.ca1_ca3[other].clone()
    activity = torch.zeros(c['n_laps'], len(data['input_lap']))
    rows = [net.ca1_ca3[neuron].clone()]
    events = set(map(tuple, c['events']))
    for lap in range(c['n_laps']):
        for t, x in enumerate(data['input_lap']):
            pulse = (lap+1, t) in events
            q = torch.zeros(net.ca1_size)
            q[neuron] = float(pulse)
            previous = net.ca1_ca3.clone()
            net.store(x, alpha=c['alpha'], R=c['R_induction'] if pulse else c['R_base'], IS=q)
            if pulse:
                rows.append(net.ca1_ca3[neuron].clone())
            else:
                if not torch.equal(previous, net.ca1_ca3):
                    raise RuntimeError('Weights changed without an induction pulse')
            net(x)
            activity[lap, t] = net.ca1[neuron]
    if not torch.equal(net.ca1_ca3[other], background):
        raise RuntimeError('Field induction changed the background neurons')
    assert_frozen(net, initial)
    data['field'] = dict(activity=activity, target_rows=torch.stack(rows))
    print('Recomputed Figure 1 F1/F2.', flush=True)

    # Each condition starts at the same original memory, then writes sequentially.
    immediate_matches = {}
    for mode in ['random', 'encoder']:
        c = cfg[mode]
        net = network(c['net_params'])
        X, _ = independent_inputs(Track(**c['track_parameters']), c['n'], c['input_seed'])
        n = len(X)
        IS = (random_patterns(n, net.ca1_size, net.ca1_k,
                              torch.Generator().manual_seed(c['instruction_seed']))
              if mode == 'random' else torch.stack([net.instruct(x) for x in X]))
        decoded = torch.empty_like(X)
        matches = 0
        for i, (x, q) in enumerate(zip(X, IS)):
            net.store(x, alpha=c['alpha'], R=c['R_induction'], IS=q if mode == 'random' else None)
            stored = net.ca1_ca3.clone()
            decoded[i] = (net(x) >= .5).float()
            matches += int(torch.equal(net.ca1, q))
            if not torch.equal(net.ca1_ca3, stored):
                raise RuntimeError('Replay modified memory')
        immediate_matches[mode] = dict(matches=matches, trials=n)
        assert_frozen(net, initial)
        g = torch.Generator().manual_seed(c['null_seed'])
        null = torch.cat([random_patterns(n, size, k, g)
                          for size, k in zip(c['modality_sizes'], c['input_active'])], -1)
        g = torch.Generator().manual_seed(c['null_seed']+1)
        matched = []
        for part in decoded.split(c['modality_sizes'], -1):
            ranks = torch.rand(part.shape, generator=g).argsort(-1).argsort(-1)
            matched.append((ranks < part.sum(-1, keepdim=True)).float())
        matched = torch.cat(matched, -1)
        data[mode] = dict(X=X, decoded=decoded)
        for label, value in [('replay', decoded), ('null_target_k', null), ('null_output_counts', matched)]:
            data[mode]['cosine_'+label] = F.cosine_similarity(X, value, dim=-1)
        print(f'Recomputed {mode} replay: mean {data[mode]["cosine_replay"].mean():.6f}.', flush=True)

    c = cfg['retention']
    X = data['encoder']['X'][:c['n_patterns']]
    if len(X) != c['n_patterns']:
        raise ValueError('Retention protocol requests more inputs than the encoder bank contains')
    net = network(c['net_params'])
    IS = torch.stack([net.instruct(x) for x in X])
    n = len(X)
    D, A = [torch.full((n, n), float('nan')) for _ in range(2)]
    for j, x in enumerate(X):
        net.store(x, alpha=c['alpha'], R=c['R_induction'])
        stored = net.ca1_ca3.clone()
        decoded = torch.empty(j+1, net.ecin_size)
        ca1 = torch.empty(j+1, net.ca1_size)
        # Scalar calls match the original notebook's floating-point evaluation.
        for i in range(j+1):
            decoded[i] = (net(X[i]) >= .5).float()
            ca1[i] = net.ca1
        if not torch.equal(net.ca1_ca3, stored):
            raise RuntimeError('Retention probes modified memory')
        D[:j+1, j] = F.cosine_similarity(decoded, X[:j+1], dim=-1)
        A[:j+1, j] = F.cosine_similarity(ca1, IS[:j+1], dim=-1)
        if (j+1) % 100 == 0:
            print(f'Retention checkpoint {j+1}/{n}; elapsed {time.monotonic()-started:.0f}s', flush=True)
    assert_frozen(net, initial)
    data['retention'] = dict(valid=torch.ones(n, n, dtype=torch.bool).triu(),
                             cosine_replay=D, cosine_ca1_IS=A)

    checked = []
    def compare(new, old, name):
        if isinstance(new, dict):
            if new.keys() != old.keys():
                raise ValueError(f'{name}: computed and reference fields differ')
            for key in new: compare(new[key], old[key], name+'.'+key)
        else:
            torch.testing.assert_close(new, old, atol=0, rtol=0, equal_nan=True,
                                       msg=lambda msg: name+'\n'+msg)
            checked.append(name)
    start = torch.load(ROOT/'experiment_start.pt', map_location='cpu', weights_only=True)
    torch.testing.assert_close(initial, start['state_dict'], atol=0, rtol=0)
    torch.testing.assert_close(model.ca1_ca3, start['familiar_ca1_ca3'], atol=0, rtol=0)
    reference = torch.load(ROOT/'panel_data.pt', map_location='cpu', weights_only=True)
    compare(data, reference, 'panel_data')
    output.mkdir(parents=True)
    torch.save(data, output/'panel_data.pt')
    report = dict(exact_source_match=True, tensors_checked=checked,
                  immediate_instruction_matches=immediate_matches,
                  retention_probes=int(data['retention']['valid'].sum()),
                  frozen_pathways_verified=True, read_only_probes_verified=True,
                  seconds=time.monotonic()-started)
    (output/'validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print('All panel tensors match the source exactly. Saved', output, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='New directory; defaults to Recomputed_data/')
    args = parser.parse_args()
    run(args.out)
