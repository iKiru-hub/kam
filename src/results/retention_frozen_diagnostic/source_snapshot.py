"""Post-hoc frozen selected/error-driven probes; no training or selection.

PYTHONPATH=src python -m experiments.retention_frozen_diagnostic
"""
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np
import torch
from experiments.followup_common import ROOT,load_graded,network_estimate,sha256,write_json
from experiments.preprint_common import build_mtl,seed_value


def run(archive, output, exploratory):
    config=json.loads((archive/'config.json').read_text())
    selected=json.loads((archive/'selected.json').read_text())['parameters']
    output.mkdir(parents=True,exist_ok=True)
    design=dict(status='exploratory post-hoc same-distribution diagnostic; not OOD or a prespecified endpoint',
        condition='selected/err2',sizes=config['sizes'],seeds=config['test_seeds'],
        protocol='Frozen final weights after 200 storage events; all 200 stored and 250 disjoint validation inputs; scalar core calls; no training or retuning',
        threshold=config['cosine_threshold'],source_archive=str(archive.relative_to(ROOT)))
    write_json(output/'config.json',design)
    hashes={str(p.relative_to(ROOT)):sha256(p) for p in [archive/'config.json',archive/'selected.json',Path(__file__),ROOT/'src/core/models.py',ROOT/'src/core/functions.py',ROOT/'src/core/datagen.py',ROOT/'src/experiments/followup_common.py',ROOT/'src/experiments/preprint_common.py',ROOT/'src/experiments/population_size/run.py']}
    original=json.loads(exploratory.read_text())
    report,rows={},[]
    max_numpy_error=0.;exploratory_fraction_differences=[]
    for size in config['sizes']:
        individuals=[]
        for seed in config['test_seeds']:
            folder=archive/'test'/f'ca1_{size}'/f'seed_{seed}'
            ae,data=load_graded(config,size,folder)
            with np.load(folder/'arrays.npz') as saved:
                projection=saved['projection'][3].copy();memory=saved['final_memory'][3].copy()
                historical_final=saved['cosine'][3,-1].copy()
            for name in ['autoencoder.pt','inputs.npz','arrays.npz']:hashes[str((folder/name).relative_to(ROOT))]=sha256(folder/name)
            assert np.all((projection!=0).sum(0)==1) and np.all((projection!=0).sum(1)==1)
            np.testing.assert_array_equal(projection[projection!=0],np.full(50,np.float32(1/50)))
            assert len(np.unique(np.concatenate([data['training'],data['validation'],data['patterns']]),axis=0))==2450
            model=build_mtl(ae,{**config['reference'],**selected,'plasticity_rule':'err2'},seed_value(seed,config['streams']['projection']))
            np.testing.assert_array_equal(model.W_ei_ca3.detach().numpy(),projection)
            with torch.no_grad():model.W_ca3_ca1.copy_(torch.from_numpy(memory))
            model.pause_lr();model.eval();before={n:p.clone() for n,p in model.state_dict().items()}
            arrays={};record=dict(seed=seed,projection_one_to_one=True)
            for label,inputs in [('stored',data['patterns']),('nonstored',data['validation'])]:
                outputs=[];keys=[]
                with torch.no_grad():
                    for x in inputs:
                        model(torch.from_numpy(x).reshape(-1,1),test=True)
                        outputs.append(model._eo.flatten().numpy().copy());keys.append(model._ca3.flatten().numpy().copy())
                        for recording in model.recordings.values():recording.clear()
                y=np.stack(outputs);key=np.stack(keys)
                cosine=np.sum(inputs*y,axis=1)/(np.linalg.norm(inputs,axis=1)*np.linalg.norm(y,axis=1))
                assert np.all((key==.5).sum(-1)==5)
                inactive=1/(1+np.exp(selected['beta_ca3']/50))
                np.testing.assert_allclose(key[key!=.5],inactive,rtol=2e-6)
                # Separate NumPy float64 implementation of the frozen pathway.
                def activation(z,k,beta):
                    ordered=np.sort(z,axis=-1)[:,::-1];theta=ordered[:,k-1:k+1].mean(-1,keepdims=True)
                    return 1/(1+np.exp(-np.clip(beta*(z-theta),-700,700)))
                nk=activation(inputs.astype(float)@projection.astype(float).T,1,selected['beta_ca3'])
                h=activation(nk@memory.astype(float).T,size//10,selected['beta_ca1'])
                decoder=model.W_ca1_eo.detach().numpy().astype(float)
                ny=1/(1+np.exp(-np.clip(config['autoencoder']['beta_output']*(h@decoder.T),-700,700)))
                max_numpy_error=max(max_numpy_error,float(np.max(np.abs(ny-y))))
                np.testing.assert_allclose(ny,y,atol=2e-5,rtol=2e-5)
                arrays.update({label+'_inputs':inputs,label+'_output':y,label+'_ca3':key,label+'_cosine':cosine})
                record[label+'_cosine']=float(cosine.mean())
                record[label+'_threshold_fraction']=float(np.mean(cosine>=config['cosine_threshold']))
                rows.append(dict(size=size,seed=seed,split=label,mean_cosine=float(cosine.mean()),threshold_fraction=float(np.mean(cosine>=.96))))
            assert all(torch.equal(value,model.state_dict()[name]) for name,value in before.items())
            np.testing.assert_allclose(arrays['stored_cosine'],historical_final,atol=1e-5)
            record['mean_ca3_equal_half']=5.
            prior=next(r for r in original['sizes'][str(size)]['individual'] if r['seed']==seed)
            for field in ['stored_cosine','nonstored_cosine']:
                np.testing.assert_allclose(record[field],prior[field],atol=2e-6,rtol=0)
            for field in ['stored_threshold_fraction','nonstored_threshold_fraction']:
                if record[field]!=prior[field]:exploratory_fraction_differences.append(dict(size=size,seed=seed,metric=field,old=prior[field],new=record[field]))
            destination=output/f'ca1_{size}'/f'seed_{seed}';destination.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(destination/'arrays.npz',**arrays,projection=projection,final_memory=memory)
            individuals.append(record)
        stats={field:network_estimate([r[field] for r in individuals]) for field in ['stored_cosine','nonstored_cosine','stored_threshold_fraction','nonstored_threshold_fraction']}
        stats['paired_stored_minus_nonstored']={metric:network_estimate([r['stored_'+metric]-r['nonstored_'+metric] for r in individuals]) for metric in ['cosine','threshold_fraction']}
        report[str(size)]=dict(individual=individuals,estimates=stats)
    # Independently re-read raw arrays and recompute network summaries in float64.
    for size,result in report.items():
        for r in result['individual']:
            with np.load(output/f'ca1_{size}'/f"seed_{r['seed']}"/'arrays.npz') as data:
                for label in ['stored','nonstored']:
                    x,y=data[label+'_inputs'].astype(float),data[label+'_output'].astype(float)
                    c=np.einsum('ij,ij->i',x,y)/(np.sqrt((x*x).sum(1))*np.sqrt((y*y).sum(1)))
                    np.testing.assert_allclose(c.mean(),r[label+'_cosine'],atol=2e-7)
                    assert np.mean(data[label+'_cosine']>=.96)==r[label+'_threshold_fraction']
    for path,digest in hashes.items():assert sha256(ROOT/path)==digest,path
    write_json(output/'summary.json',report)
    with (output/'source_data.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(output/'audit.json',dict(status='passed',networks=30,scalar_core_probes=13500,all_weights_unchanged=True,all_projections_scaled_permutations=True,
        independent_numpy_max_output_difference=max_numpy_error,exploratory_fraction_differences=exploratory_fraction_differences,
        source_and_input_sha256=hashes,torch=torch.__version__,numpy=np.__version__,diagnostic_source_sha256=sha256(exploratory)))
    print(json.dumps({size:{key:round(value['mean'],7) for key,value in data['estimates'].items() if key!='paired_stored_minus_nonstored'} for size,data in report.items()},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,default=ROOT/'src/results/retention_validation');p.add_argument('--output',type=Path,default=ROOT/'src/results/retention_frozen_diagnostic');p.add_argument('--exploratory',type=Path,default=ROOT/'src/results/retention_frozen_diagnostic/exploratory_original.json');a=p.parse_args()
    torch.set_num_threads(1);run(a.archive,a.output,a.exploratory)
