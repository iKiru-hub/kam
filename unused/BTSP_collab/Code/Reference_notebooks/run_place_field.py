"""Two imposed BTSP instructions to one cell, with no instruction in between."""
from pathlib import Path
import hashlib
import json
import shutil
import torch
from . import MTL


@torch.no_grad()
def run(out='runs/figure_1_g_alpha08', source='runs/btsp_circular_forward_x2',
        neuron=0, n_laps=16, events=((3,25),(10,70)), alpha=.8, R_base=.1, R_induction=1.):
    torch.set_num_threads(1)
    out, source = Path(out), Path(source)
    if out.exists():
        raise FileExistsError('Choose a new run directory')
    trained = torch.load(source/'final.pt',weights_only=True)
    random = torch.load(source/'initial.pt',weights_only=True)
    inputs = torch.load(source/'input.pt',weights_only=True)
    net = MTL(trained['params'] | dict(ca1_ca3_lmbda=alpha))
    net.load_state_dict(trained['state_dict'])
    net.eval()
    # Familiar track, but the example cell starts with its original random row.
    net.ca1_ca3[neuron].copy_(random['ca1_ca3'][neuron])
    initial = {k:v.clone() for k,v in net.state_dict().items()}
    X = inputs['X'][0].repeat(n_laps,1,1)
    R = torch.full(X.shape[:2],R_base)
    IS = torch.zeros(n_laps,X.shape[1],net.ca1_size)
    for lap,t in events:  # Laps are numbered from 1; time within each lap from 0.
        IS[lap-1,t,neuron], R[lap-1,t] = 1.,R_induction

    activity, before, drive = [torch.zeros(X.shape[:2]) for _ in range(3)]
    rows, changed = [net.ca1_ca3[neuron].clone()], []
    for lap in range(n_laps):
        for t,x in enumerate(X[lap]):
            net(x)
            before[lap,t] = net.ca1[neuron]
            w = net.ca1_ca3.clone()
            net.store(x,alpha=alpha,R=R[lap,t],IS=IS[lap,t])
            if IS[lap,t].any():
                rate = alpha*R[lap,t]
                expected = (1-rate)*w[neuron]+rate*net.key(x)
                assert torch.allclose(net.ca1_ca3[neuron],expected,atol=1e-7)
                rows.append(net.ca1_ca3[neuron].clone())
                changed.append([lap+1,t])
            else:
                assert torch.equal(net.ca1_ca3,w)
            net(x)
            activity[lap,t],drive[lap,t] = net.ca1[neuron],net.ca1_hat[neuron]
            assert net.ca1.sum()==net.ca1_k and net.ca3.sum()==net.ca3_k

    others = torch.arange(net.ca1_size)!=neuron
    assert torch.equal(net.ca1_ca3[others],initial['ca1_ca3'][others])
    assert all(torch.equal(net.state_dict()[k],v) for k,v in initial.items() if k!='ca1_ca3')
    # Probe complete laps in each weight state, separately from the causal raster.
    final_row = net.ca1_ca3[neuron].clone()
    profiles,drives = [],[]
    for row in rows:
        net.ca1_ca3[neuron].copy_(row)
        net(X[0])
        profiles.append(net.ca1[:,neuron].clone())
        drives.append(net.ca1_hat[:,neuron].clone())
    net.ca1_ca3[neuron].copy_(final_row)
    profiles,drives = torch.stack(profiles),torch.stack(drives)
    config = dict(source=str(source),neuron=neuron,n_laps=n_laps,events=events,
        alpha=alpha,R_base=R_base,R_induction=R_induction,
        R='R_induction at the imposed pulses; R_base at every other timestep',
        background='Other CA1 rows frozen at the end of the previous four-lap run',
        target_initialization='Original random row from the same run, not a fitted field',
        input='Exact replay of the first saved lap, including its spatial realization',
        instruction='One-hot imposed IS at the two events; all cells receive zero IS otherwise',
        timing='Activity after the current update; no retrospective rewriting of induction laps',
        net_params=net.params,
        source_sha256={name:hashlib.sha256((source/name).read_bytes()).hexdigest()
                       for name in ['final.pt','initial.pt','input.pt']})
    summary = dict(weight_update_events=changed,other_synapses_frozen=True,
        no_instruction_no_weight_change=True,
        baseline_active_positions=torch.where(profiles[0]>0)[0].tolist(),
        active_positions=[torch.where(p>0)[0].tolist() for p in profiles[1:]],
        drive_peak_positions=drives[1:].argmax(-1).tolist(),
        activity_at_instruction_positions=profiles[:,[t for _,t in events]].tolist())
    out.mkdir(parents=True)
    torch.save(dict(X=X,R=R,IS=IS,activity=activity,before=before,drive=drive,
                    target_rows=torch.stack(rows),profiles=profiles,profile_drives=drives),out/'activity.pt')
    torch.save(dict(params=net.params,state_dict=initial),out/'initial.pt')
    torch.save(dict(params=net.params,state_dict=net.state_dict()),out/'final.pt')
    (out/'config.json').write_text(json.dumps(config,indent=2))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    shutil.copytree(Path(__file__).parent,out/'source/src',ignore=shutil.ignore_patterns('__pycache__'))
    print(json.dumps(summary,indent=2))
    return out


if __name__ == '__main__':
    run()
