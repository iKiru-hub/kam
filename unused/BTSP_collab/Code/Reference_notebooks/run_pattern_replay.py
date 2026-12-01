"""Present, imprint a CA1 instruction, then replay the identical input."""
from pathlib import Path
import json
import shutil
import torch
import torch.nn.functional as F
from . import MTL, Track
from .utils import independent_inputs, random_patterns


@torch.no_grad()
def run(out='runs/figure_1_h_random_is', source='runs/btsp_circular_forward_x2',
        n=1000, alpha=.8, input_seed=37, instruction_seed=41, null_seed=43,
        instruction_mode='random'):
    if instruction_mode not in ('random','encoder'):
        raise ValueError('instruction_mode must be random or encoder')
    torch.set_num_threads(1)
    out,source = Path(out),Path(source)
    if out.exists():
        raise FileExistsError('Choose a new run directory')
    source_cfg = json.loads((source/'config.json').read_text())
    net = MTL(source_cfg['net_params'] | dict(ca1_ca3_lmbda=alpha))
    net.load_state_dict(torch.load(source/'initial.pt',weights_only=True))
    net.eval()
    initial = {k:v.clone() for k,v in net.state_dict().items()}
    track_params = source_cfg['track_parameters'] | dict(landmarks=[])
    track = Track(**track_params)
    X,position = independent_inputs(track,n,input_seed)
    IS = (random_patterns(n,net.ca1_size,net.ca1_k,
                          torch.Generator().manual_seed(instruction_seed))
          if instruction_mode=='random' else torch.stack([net.instruct(x) for x in X]))
    sizes = [track.n_space,track.n_sensory]
    ks = [track.spatial_k,track.sensory_k]
    records = {k:[] for k in ['before','after','ca1','ca3','encoder_IS']}
    for x,q in zip(X,IS):
        before = net(x,mode='recall').clone()  # First presentation, without plasticity.
        key = net.ca3.clone()
        expected = net.ca1_ca3+alpha*q[:,None]*(key[None,:]-net.ca1_ca3)
        # None uses the model's normal encoder-derived biological instruction.
        net.store(x,alpha=alpha,R=1.,IS=q if instruction_mode=='random' else None)
        assert torch.allclose(net.ca1_ca3,expected,atol=1e-7)
        stored = net.ca1_ca3.clone()
        after = net(x,mode='recall').clone()   # Second presentation, without instruction.
        assert torch.equal(net.ca1_ca3,stored)
        for name,value in dict(before=before,after=after,ca1=net.ca1.clone(),
                               ca3=net.ca3.clone(),encoder_IS=net.instruct(x)).items():
            records[name].append(value)
    r = {k:torch.stack(v) for k,v in records.items()}
    assert all(torch.equal(net.state_dict()[k],v) for k,v in initial.items() if k!='ca1_ca3')
    assert (r['ca1'].sum(-1)==net.ca1_k).all() and (r['ca3'].sum(-1)==net.ca3_k).all()
    assert (X[:,:sizes[0]].sum(-1)==ks[0]).all() and (X[:,sizes[0]:].sum(-1)==ks[1]).all()
    decoded = (r['after']>=.5).float()
    g = torch.Generator().manual_seed(null_seed)
    null = torch.cat([random_patterns(n,size,k,g) for size,k in zip(sizes,ks)],-1)
    # Extra control for the fact that sigmoid-thresholded outputs need not have target K.
    g = torch.Generator().manual_seed(null_seed+1)
    matched = []
    for part in decoded.split(sizes,-1):
        rank = torch.rand(part.shape,generator=g).argsort(-1).argsort(-1)
        matched.append((rank<part.sum(-1,keepdim=True)).float())
    matched = torch.cat(matched,-1)
    r.update(X=X,position=position,IS=IS,decoded=decoded,null_target_k=null,
             null_output_counts=matched,direct_IS_decode=net.decode(IS))
    for label,y in [('replay',decoded),('null_target_k',null),('null_output_counts',matched)]:
        r['cosine_'+label] = F.cosine_similarity(X,y,dim=-1)
    r['cosine_ca1_IS'] = F.cosine_similarity(r['ca1'],IS,dim=-1)
    r['cosine_IS_encoder'] = F.cosine_similarity(IS,r['encoder_IS'],dim=-1)
    wrong = decoded!=X.bool()
    r['hamming'] = torch.stack([part.sum(-1) for part in wrong.split(sizes,-1)],-1)
    config = dict(source=str(source),n=n,alpha=alpha,R_induction=1.,R_presentations=.1,
        input_seed=input_seed,instruction_seed=instruction_seed if instruction_mode=='random' else None,
        null_seed=null_seed,instruction_mode=instruction_mode,
        track_parameters=track_params,net_params=net.params,modality_sizes=sizes,input_active=ks,
        instruction=('Independent uniform random CA1 binary patterns with K=64; not encoder-generated'
                     if instruction_mode=='random' else
                     'Actual encoder-derived biological IS: strict binary top-K CA1 code (K=64)'),
        protocol=f'Present x; one BTSP update with {instruction_mode} IS; replay identical x without IS; then next x',
        memory='Original random CA3->CA1 weights initially; sequential stream, no resets between patterns',
        decoding='Frozen autoencoder decoder; sigmoid threshold .5, no output top-K',
        null='Independent uniform binary outputs with exactly 8 spatial and 40 sensory active cells',
        extra_null='Independent uniform binary outputs preserving each decoded modality active count',
        cosine='Binary input versus thresholded EC-out; zero-output cosine defined as zero',
        example='First sampled pattern, chosen before observing reconstruction')
    summary = dict(n=n,mean_CA1_IS_cosine=float(r['cosine_ca1_IS'].mean()),
        exact_CA1_IS_matches=int((r['ca1']==IS).all(-1).sum()),
        mean_IS_encoder_cosine=float(r['cosine_IS_encoder'].mean()),
        decoded_active_means=[float(p.sum(-1).mean()) for p in decoded.split(sizes,-1)],
        hamming_means=r['hamming'].float().mean(0).tolist(),zero_outputs=int((decoded.sum(-1)==0).sum()),
        expected_target_k_null_mean=sum(k*k/size for k,size in zip(ks,sizes))/sum(ks),
        frozen_encoder_decoder_verified=True,read_only_replay_verified=True)
    for name in ['replay','null_target_k','null_output_counts']:
        scores=r['cosine_'+name]
        summary[name]=dict(mean=float(scores.mean()),std=float(scores.std()),
            median=float(scores.median()),quantiles=torch.quantile(scores,torch.tensor([.025,.975])).tolist())
    out.mkdir(parents=True)
    torch.save(r,out/'results.pt')
    torch.save(dict(params=net.params,state_dict=initial),out/'initial.pt')
    torch.save(dict(params=net.params,state_dict=net.state_dict()),out/'final.pt')
    (out/'config.json').write_text(json.dumps(config,indent=2))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    shutil.copytree(Path(__file__).parent,out/'source/src',ignore=shutil.ignore_patterns('__pycache__'))
    print(json.dumps(summary,indent=2))
    return out


if __name__=='__main__':
    run()
