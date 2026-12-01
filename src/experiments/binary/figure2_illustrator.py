"""Reformat existing Figure_2 notebook a, b, g as Illustrator panels B, C, D.
No network training, storage, recall, sampling, or changes to scientific data.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def export_panels(r, ret, output, config=None):
    if config is None:
        path = Path(__file__).resolve().parents[2] / "results/binary/configs.json"
        config = json.loads(path.read_text())["encoder"]
    space_size, sensory_size = config['modality_sizes']
    size = space_size + sensory_size
    active = sum(config['input_active'])
    OUT = Path(output)
    OUT.mkdir(parents=True, exist_ok=True)
    purple, green, orange = '#7754a1', '#27864b', '#e58327'
    positions = dict(B=[8,-312,175,205], C=[185,-312,210,205], D=[400,-312,190,205])
    manifest = dict(source_notebook='Figure_2.ipynb', notebook_panels=dict(B='a',C='b',D='g'),
                    panel_bounds=positions, exports={}, scientific_data_unchanged=True)
    style = {'font.family':'DejaVu Sans','font.size':7,'axes.labelsize':7,
             'axes.titlesize':8,'xtick.labelsize':6.4,'ytick.labelsize':6.4,
             'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,
             'xtick.major.size':2,'ytick.major.size':2,'axes.spines.top':False,
             'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':3}

    def new(panel):
        return plt.figure(figsize=(positions[panel][2]/72, positions[panel][3]/72))

    def save(fig,panel):
        fig.canvas.draw()
        # Check every text bounding box at its final physical size before export.
        renderer=fig.canvas.get_renderer()
        escaped=[]
        for t in fig.findobj(matplotlib.text.Text):
            if not t.get_visible() or not t.get_text(): continue
            box=t.get_window_extent(renderer)
            if box.x0 < -.5 or box.y0 < -.5 or box.x1 > fig.bbox.width+.5 or box.y1 > fig.bbox.height+.5:
                escaped.append(t.get_text())
        if escaped: raise ValueError((panel,'Text outside panel page',escaped))
        for ext in ['png','svg','pdf']:
            p=OUT/f'Figure_2_{panel}.{ext}'
            fig.savefig(p,dpi=600,facecolor='white')
            manifest['exports'][p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        plt.close(fig)

    with plt.rc_context(style):
        fig=new('B')
        fig.text(.12,.98,'Input and reconstruction',fontsize=8,va='top')
        fig.text(.12,.91,'Encoder-derived instruction\nOne write, then immediate replay',fontsize=6.6,va='top',linespacing=1.5)
        values=[r['X'][0].numpy(),r['decoded'][0].numpy()]
        assert all(np.isin(v,[0,1]).all() for v in values)
        for y,v,label in zip([.63,.35],values,['EC-in','EC-out']):
            ax=fig.add_axes([.13,y,.79,.13])
            for j in np.flatnonzero(v):
                ax.add_patch(Rectangle((j-.5,0),1,1,facecolor=green if j<space_size else orange,edgecolor='none'))
            ax.axvline(space_size-.5,color='#66616b',lw=.5)
            ax.set(xlim=(-.5,size-.5),ylim=(0,1),yticks=[])
            ax.text(0,1.08,label,transform=ax.transAxes,fontsize=7,va='bottom')
            for spine in ax.spines.values():
                spine.set_visible(True); spine.set_color('#b7b2bc'); spine.set_linewidth(.5)
            if label=='EC-in': ax.set_xticks([])
            else:
                ax.set(xticks=[0,space_size,space_size+sensory_size//2,size-1],xlabel='EC neuron index')
                ax.tick_params(pad=2); ax.xaxis.labelpad=3
        fig.text(.13,.55,'Spatial',color=green,fontsize=6.8)
        fig.text(.53,.55,'Sensory',color=orange,fontsize=6.8)
        fig.text(.13,.11,f'Input-output cosine: {float(r["cosine_replay"][0]):.3f}',fontsize=6.8)
        save(fig,'B')

        fig=new('C')
        ax=fig.add_axes([.16,.20,.80,.52])
        bins=(np.arange(active+2)-.5)/active
        values=[r['cosine_'+k].numpy() for k in ['replay','null_target_k','null_output_counts']]
        ax.hist(values[1],bins=bins,density=True,histtype='stepfilled',color='#b9b6be',alpha=.35,
                label=f'Null: target K ({values[1].mean():.3f})',zorder=1)
        ax.hist(values[2],bins=bins,density=True,histtype='step',color='#586777',ls='--',lw=.8,
                label=f'Null: output counts ({values[2].mean():.3f})',zorder=2)
        ax.hist(values[0],bins=bins,density=True,histtype='step',color=purple,lw=1.1,
                label=f'Encoder IS replay ({values[0].mean():.3f})',zorder=3)
        for v,c in [(values[0],purple),(values[1],'#88828f')]:ax.axvline(v.mean(),color=c,lw=.6,ls=':',alpha=.8)
        ax.set(xlim=(0,1),xticks=[0,.2,.4,.6,.8,1],
               xlabel='Input-output cosine similarity',ylabel='Probability density')
        ax.tick_params(pad=2);ax.xaxis.labelpad=4;ax.yaxis.labelpad=3
        ax.grid(axis='y',color='#eeebf1',lw=.4,zorder=0)
        ax.legend(loc='upper left',bbox_to_anchor=(0,1.28),frameon=False,fontsize=5.9,
                  handlelength=1.6,borderpad=.1,labelspacing=.4,handletextpad=.4)
        fig.text(.16,.98,'Immediate reconstruction',fontsize=8,va='top')
        fig.text(.16,.91,f"{len(r['X']):,} sequential write-and-replay trials",fontsize=6.6,va='top')
        save(fig,'C')

        fig=new('D')
        ax=fig.add_axes([.20,.20,.61,.60])
        valid=ret['valid'].numpy()
        memories = valid.shape[0]
        if not np.array_equal(valid, np.triu(np.ones((memories, memories), dtype=bool))):
            raise ValueError('Retention mask must include every stored memory after each write')
        A=ret['cosine_ca1_IS'].numpy()[valid]
        D=ret['cosine_replay'].numpy()[valid]
        pattern,checkpoint=np.nonzero(valid)
        age=checkpoint-pattern
        order=np.argsort(age)[::-1]
        if not (np.isfinite(A).all() and np.isfinite(D).all()):
            raise ValueError('Missing score for a stored memory')
        # Same complete point set, order, opacity and color scale as notebook panel g.
        # Rasterize the dense point cloud as in the notebook; axes/text stay vector.
        scale=(positions['D'][2]/(13.5*72/2))**2
        sc=ax.scatter(A[order],D[order],c=age[order],cmap='viridis',vmin=0,vmax=age.max(),
                      s=2*scale,alpha=.15,edgecolors='none',rasterized=True)
        ax.set(xlim=(0,1.04),ylim=(0,1.04),xticks=[0,.5,1],yticks=[0,.5,1],
               xlabel='CA1-original IS alignment\n(cosine similarity)',
               ylabel='Input-output cosine similarity')
        ax.tick_params(pad=2);ax.xaxis.labelpad=4;ax.yaxis.labelpad=3
        ax.grid(color='#eeebf1',lw=.4)
        cb=fig.colorbar(sc,cax=fig.add_axes([.855,.20,.025,.60]),ticks=[0,memories//2,memories-1])
        cb.solids.set_rasterized(False);cb.solids.set_edgecolor('face')
        cb.ax.tick_params(labelsize=5.5,length=1.5,pad=2)
        fig.text(.855,.82,'Later\nwrites',fontsize=5.8,ha='center',va='bottom')
        fig.text(.20,.98,'Alignment and reconstruction',fontsize=7.5,va='top')
        fig.text(.20,.91,f'Across storage checkpoints\n{memories:,} memories; {len(A):,} probes',fontsize=6.5,va='top',linespacing=1.5)
        save(fig,'D')

    manifest['checks']=dict(first_example_cosine=float(r['cosine_replay'][0]),
        encoder_replay_mean=float(r['cosine_replay'].mean()),
        target_null_mean=float(r['cosine_null_target_k'].mean()),
        output_null_mean=float(r['cosine_null_output_counts'].mean()),
        retention_probes=len(A),retention_alignment_range=[float(A.min()),float(A.max())],
        scatter_is_rasterized_as_in_notebook=True,scatter_export_dpi=600,
        correlation_is_descriptive_only=float(np.corrcoef(A,D)[0,1]))
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest
