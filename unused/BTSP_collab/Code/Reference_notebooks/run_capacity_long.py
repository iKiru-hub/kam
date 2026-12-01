"""The same retention protocol, recording scores without huge activity arrays."""
from pathlib import Path
import json
import shutil
import time
import torch
import torch.nn.functional as F
from . import MTL
from .hopfield import SparseHopfield


@torch.no_grad()
def run(n_patterns=1000, source='runs/figure_2_encoder_is'):
    torch.set_num_threads(1)
    started = time.monotonic()
    source = Path(source)
    mtl_folder = Path(f'runs/figure_2_retention_{n_patterns}')
    hop_folder = Path(f'runs/figure_2_hopfield_{n_patterns}')
    if mtl_folder.exists() or hop_folder.exists():
        raise FileExistsError('Choose an unused pattern count/run directory')
    old = torch.load(source/'results.pt', weights_only=True)
    cfg = json.loads((source/'config.json').read_text())
    if not 1 <= n_patterns <= len(old['X']):
        raise ValueError('Requested more patterns than the saved input bank contains')
    X = old['X'][:n_patterns].clone()
    n, size = X.shape
    k = int(X[0].sum())
    net = MTL(cfg['net_params']).eval()
    initial = torch.load(source/'initial.pt', weights_only=True)['state_dict']
    net.load_state_dict(initial)
    hop = SparseHopfield(size, k).eval()
    IS = torch.stack([net.instruct(x) for x in X])
    keys = torch.stack([net.key(x) for x in X])
    assert torch.equal(IS, old['IS'][:n]) and torch.equal(keys, old['ca3'][:n])
    assert (X.sum(-1) == k).all()
    for folder in [mtl_folder, hop_folder]:
        (folder/'checkpoints').mkdir(parents=True)
        shutil.copytree(Path(__file__).parent, folder/'source/src',
                        ignore=shutil.ignore_patterns('__pycache__'))
    torch.save(dict(params=net.params, state_dict=initial), mtl_folder/'initial.pt')

    # Save a complete, independent network state immediately after every write.
    for j, x in enumerate(X, 1):
        net.store(x, alpha=cfg['alpha'], R=cfg['R_induction'])
        hop.store(x)
        assert all(torch.equal(v, initial[key]) for key, v in net.state_dict().items()
                   if key != 'ca1_ca3')
        torch.save(dict(params=net.params, state_dict=net.state_dict(), n_stored=j),
                   mtl_folder/f'checkpoints/after_{j:03d}.pt')
        torch.save(dict(params=dict(size=size, k=k), state_dict=hop.state_dict(), n_stored=j),
                   hop_folder/f'checkpoints/after_{j:03d}.pt')
        if j % 100 == 0:
            print(f'Stored {j}/{n} patterns in both networks', flush=True)

    valid = torch.ones(n, n, dtype=torch.bool).triu()
    D, A, H = [torch.full((n, n), float('nan')) for _ in range(3)]
    exact = torch.full((n, n), float('nan'))
    hamming = torch.full((n, n, len(cfg['modality_sizes'])), float('nan'))
    diagonal_ecout = torch.empty(n, size)
    diagonal_ca1 = torch.empty(n, net.ca1_size)
    old_ret = torch.load('runs/figure_2_retention_100/results.pt', weights_only=True)
    old_hop = torch.load('runs/figure_2_hopfield_100/results.pt', weights_only=True)
    reference_n = min(n, len(old_ret['X']))
    assert torch.equal(X[:reference_n], old_ret['X'][:reference_n])
    max_weight_error = 0.
    for j in range(n):
        mtl_state = torch.load(mtl_folder/f'checkpoints/after_{j+1:03d}.pt',
                               weights_only=True)['state_dict']
        hop_state = torch.load(hop_folder/f'checkpoints/after_{j+1:03d}.pt',
                               weights_only=True)['state_dict']
        net.load_state_dict(mtl_state)
        hop.load_state_dict(hop_state)
        assert torch.equal(hop.wrec, hop.wrec.T) and (hop.wrec.diag() == 0).all()
        z = X[:j+1] - hop.a
        expected = z.T @ z / (size * hop.a * (1-hop.a))
        expected.fill_diagonal_(0)
        max_weight_error = max(max_weight_error, float((hop.wrec-expected).abs().max()))
        torch.testing.assert_close(hop.wrec, expected, atol=1e-5, rtol=1e-5)
        ecout = torch.empty(j+1, size)
        ca1 = torch.empty(j+1, net.ca1_size)
        recalled = torch.empty(j+1, size)
        for i in range(j+1):
            ecout[i] = net(X[i], mode='recall')
            ca1[i] = net.ca1
            recalled[i] = hop(X[i], num_pattern_completions=1)
        assert all(torch.equal(v, mtl_state[key]) for key, v in net.state_dict().items())
        assert torch.equal(hop.wrec, hop_state['wrec'])
        assert (ca1.sum(-1) == net.ca1_k).all() and (recalled.sum(-1) == k).all()
        decoded = (ecout >= .5).float()
        D[:j+1, j] = F.cosine_similarity(decoded, X[:j+1], dim=-1)
        A[:j+1, j] = F.cosine_similarity(ca1, IS[:j+1], dim=-1)
        H[:j+1, j] = F.cosine_similarity(recalled, X[:j+1], dim=-1)
        exact[:j+1, j] = (recalled == X[:j+1]).all(-1).float()
        hamming[:j+1, j] = torch.stack([part.abs().sum(-1) for part in
            (decoded-X[:j+1]).split(cfg['modality_sizes'], -1)], -1)
        diagonal_ecout[j], diagonal_ca1[j] = ecout[j], ca1[j]
        assert torch.equal(ecout[j], old['after'][j])
        assert torch.equal(ca1[j], old['IS'][j])
        if j < reference_n:
            assert torch.equal(ecout, old_ret['ecout'][:j+1, j])
            assert torch.equal(ca1, old_ret['ca1'][:j+1, j])
            assert torch.equal(recalled, old_hop['recalled'][:j+1, j])
        if (j+1) % 50 == 0:
            print(f'Probed checkpoint {j+1}/{n}: MTL={D[:j+1,j].mean():.3f}, '
                  f'Hopfield={H[:j+1,j].mean():.3f} ({time.monotonic()-started:.0f}s)', flush=True)

    loads = torch.arange(1, n+1)
    mtl_mean, hop_mean = [torch.stack([a[:j+1,j].mean() for j in range(n)]) for a in [D,H]]
    decoder_reference = D.diag().cumsum(0) / loads
    for a in [D,A,H]:
        assert torch.isfinite(a[valid]).all() and torch.isnan(a[~valid]).all()
    for new, previous in [(D,old_ret['cosine_replay']), (A,old_ret['cosine_ca1_IS']),
                          (H,old_hop['cosine_hopfield'])]:
        torch.testing.assert_close(new[:reference_n,:reference_n],
            previous[:reference_n,:reference_n], atol=0, rtol=0, equal_nan=True)
    ret = dict(X=X, IS=IS, ca3=keys, position=old['position'][:n].clone(), valid=valid,
        cosine_replay=D, cosine_ca1_IS=A, hamming=hamming,
        diagonal_ecout=diagonal_ecout, diagonal_ca1=diagonal_ca1,
        final_ecout=ecout, final_ca1=ca1)
    cap = dict(X=X, valid=valid, loads=loads, cosine_hopfield=H, cosine_mtl=D,
        hopfield_mean=hop_mean, mtl_mean=mtl_mean, decoder_reference=decoder_reference,
        exact_recall=exact, final_recalled=recalled)
    mtl_cfg = json.loads(Path('runs/figure_2_retention_100/config.json').read_text())
    hop_cfg = json.loads(Path('runs/figure_2_hopfield_100/config.json').read_text())
    mtl_cfg.update(n_patterns=n, record_activity=False,
        recording='All score matrices and full checkpoints; diagonal/final activity only')
    hop_cfg.update(n_patterns=n, source=str(mtl_folder), record_activity=False,
        recording='All score matrices and full checkpoints; final activity only',
        limitations=f'One shared {n}-pattern sequence; intact cues; model parameter counts differ')
    ret_summary = dict(n_patterns=n, n_checkpoints=n, n_probes=int(valid.sum()),
        frozen_pathways_verified=True, read_only_probes_verified=True,
        immediate_replay_matches_source=True)
    for name, a in [('cosine_replay',D), ('cosine_ca1_IS',A)]:
        ret_summary[name] = dict(first_pattern_initial=float(a[0,0]),
            first_pattern_final=float(a[0,-1]), diagonal_mean=float(a.diag().mean()),
            final_checkpoint_mean=float(a[:,-1].mean()), matrix_mean=float(a[valid].mean()))
    cap_summary = dict(n_patterns=n, n_probes=int(valid.sum()), final_mean_hopfield=float(hop_mean[-1]),
        final_mean_mtl=float(mtl_mean[-1]), final_decoder_reference=float(decoder_reference[-1]),
        hopfield_exact_recall_final=int(exact[:,-1].sum()), no_self_connections_verified=True,
        no_probe_plasticity_verified=True, centered_hebbian_prefix_weights_verified=True,
        max_covariance_weight_error=max_weight_error)
    checks = dict(saved_networks_reloaded_for_all_probes=True, probes_do_not_write=True,
        fixed_pathways_unchanged=True, inputs_and_initial_state_match_previous=True,
        diagonal_matches_previous_immediate_replay=True, future_patterns_masked=True,
        first_100_activity_and_score_matrices_unchanged=True, exact_one_step_hopfield=True,
        centered_hebbian_prefix_weights_verified=True)
    for folder, result, config, summary in [(mtl_folder,ret,mtl_cfg,ret_summary),
                                            (hop_folder,cap,hop_cfg,cap_summary)]:
        torch.save(result, folder/'results.pt')
        for filename, value in [('config.json',config), ('summary.json',summary), ('checks.json',checks)]:
            (folder/filename).write_text(json.dumps(value, indent=2))
    print(json.dumps(ret_summary, indent=2), flush=True)
    print(json.dumps(cap_summary, indent=2), flush=True)
    return mtl_folder, hop_folder


if __name__ == '__main__':
    run()
