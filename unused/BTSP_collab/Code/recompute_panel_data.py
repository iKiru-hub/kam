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
from src import MTL, Track
from src.utils import independent_inputs, random_patterns

ROOT = Path(__file__).resolve().parents[1]
LEARNED = ['ca1_ecin', 'ecout_ca1', 'log_is_beta', 'log_ecout_beta']


def assert_frozen(net, initial):
    for key, value in net.state_dict().items():
        if key != 'ca1_ca3':
            assert torch.equal(value, initial[key]), f'Frozen pathway changed: {key}'


@torch.no_grad()
def run(output=None):
    output = Path(output) if output else ROOT/'Recomputed_data'
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    torch.set_num_threads(1)
    started = time.monotonic()
    saved = torch.load(ROOT/'Data/panel_data.pt', map_location='cpu', weights_only=True)
    start = torch.load(ROOT/'Data/experiment_start.pt', map_location='cpu', weights_only=True)
    ae = torch.load(ROOT/'Data/autoencoder.pt', map_location='cpu', weights_only=True)
    cfg = json.loads((ROOT/'Data/configs.json').read_text())
    initial = start['state_dict']
    for key in LEARNED:
        assert torch.equal(initial[key], ae['state_dict'][key]), key

    def network(params):
        net = MTL(params).eval()
        net.load_state_dict(initial)
        return net

    # Reproduce the bank's spatial sampling and independent sensory patterns.
    X, _ = independent_inputs(Track(**cfg['encoder']['track_parameters']),
                              cfg['encoder']['n'], cfg['encoder']['input_seed'])
    assert torch.equal(X, saved['encoder']['X']), 'Input bank differs from original'
    data = {'input_lap': saved['input_lap'].clone()}

    c = cfg['field']
    net = network(c['net_params'])
    net.ca1_ca3.copy_(start['familiar_ca1_ca3'])
    neuron = c['neuron']
    net.ca1_ca3[neuron].copy_(initial['ca1_ca3'][neuron])
    other = torch.arange(net.ca1_size) != neuron
    background = net.ca1_ca3[other].clone()
    activity = torch.zeros(c['n_laps'], len(data['input_lap']))
    rows = [net.ca1_ca3[neuron].clone()]
    events = set(map(tuple, c['events']))
    for lap in range(c['n_laps']):
        for t, x in enumerate(data['input_lap']):
            net(x)
            pulse = (lap+1, t) in events
            q = torch.zeros(net.ca1_size)
            q[neuron] = float(pulse)
            previous = net.ca1_ca3.clone()
            net.store(x, alpha=c['alpha'], R=c['R_induction'] if pulse else c['R_base'], IS=q)
            if pulse:
                rows.append(net.ca1_ca3[neuron].clone())
            else:
                assert torch.equal(previous, net.ca1_ca3)
            net(x)
            activity[lap, t] = net.ca1[neuron]
    assert torch.equal(net.ca1_ca3[other], background)
    assert_frozen(net, initial)
    data['field'] = dict(activity=activity, target_rows=torch.stack(rows))
    print('Recomputed Figure 1 F1/F2.', flush=True)

    # Each condition starts at the same original memory, then writes sequentially.
    for mode in ['random', 'encoder']:
        c = cfg[mode]
        net = network(c['net_params'])
        n = len(X)
        IS = (random_patterns(n, net.ca1_size, net.ca1_k,
                              torch.Generator().manual_seed(c['instruction_seed']))
              if mode == 'random' else torch.stack([net.instruct(x) for x in X]))
        decoded = torch.empty_like(X)
        for i, (x, q) in enumerate(zip(X, IS)):
            net(x)
            net.store(x, alpha=c['alpha'], R=c['R_induction'], IS=q if mode == 'random' else None)
            stored = net.ca1_ca3.clone()
            decoded[i] = (net(x) >= .5).float()
            assert torch.equal(net.ca1, q), 'Immediate CA1 must match instruction'
            assert torch.equal(net.ca1_ca3, stored), 'Replay modified memory'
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
        assert torch.equal(net.ca1_ca3, stored), 'Retention probes modified memory'
        assert torch.equal(ca1[j], IS[j])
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
            assert new.keys() == old.keys()
            for key in new: compare(new[key], old[key], name+'.'+key)
        else:
            torch.testing.assert_close(new, old, atol=0, rtol=0, equal_nan=True,
                                       msg=lambda msg: name+'\n'+msg)
            checked.append(name)
    compare(data, saved, 'panel_data')
    output.mkdir(parents=True)
    torch.save(data, output/'panel_data.pt')
    report = dict(exact_source_match=True, tensors_checked=checked,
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
