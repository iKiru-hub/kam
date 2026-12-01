"""Render the five Figure 3 panels from saved full, reference-mode runs.

Run: MPLCONFIGDIR=/tmp/kam-mpl python3 src/experiments/restyle_figure_3.py
B uses the separate 500-CA1 circular-track illustration. Run
figure3_circular_heatmap.py first to generate its source data.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'src/media/figure3plots'
PURPLE, GREY, TEAL, ORANGE = '#7446a5', '#777c86', '#138b87', '#df8740'
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
    'axes.titlesize':12, 'axes.titleweight':'semibold', 'axes.labelsize':10,
    'axes.spines.top':False, 'axes.spines.right':False,
    'axes.edgecolor':'#555560', 'xtick.color':'#555560', 'ytick.color':'#555560',
    'savefig.facecolor':'white', 'svg.fonttype':'none'})

def band(ax, x, values, color, label):
    mean = values.mean(0)
    sem = values.std(0, ddof=1) / np.sqrt(len(values))
    ax.plot(x, mean, color=color, lw=2, label=label)
    ax.fill_between(x, mean-sem, mean+sem, color=color, alpha=.16, lw=0)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'src/results/preprint/figure_2'
    dyn_source = ROOT / 'src/results/preprint/remapping_dynamics'
    a, d = np.load(source/'arrays.npz'), np.load(dyn_source/'arrays.npz')
    config = json.loads((source/'config.json').read_text())
    cues = config['track']['cue_positions']
    ri = a['plasticity_rules'].tolist().index('base')
    di = d['plasticity_rules'].tolist().index('base')
    figs=[]
    def panel(letter, title, size=(5.4,3.8)):
        fig, ax = plt.subplots(figsize=size, layout='constrained')
        fig.suptitle(f'{letter.upper()}   {title}', x=.025, ha='left', fontsize=13, fontweight='bold')
        figs.append((letter,fig))
        return fig,ax

    fig,ax=panel('a','Spatial and cue inputs')
    ax.set(xlim=(0,50),ylim=(-1,3.5)); ax.axis('off')
    ax.add_patch(Ellipse((25,.2),43,1.4,fill=False,lw=2,color=GREY))
    ax.text(3,.2,'Start',ha='center',va='center',bbox={'facecolor':'white','edgecolor':GREY,'pad':3})
    for x,label,col,y in [(10,'Cue A',ORANGE,-.4),(30,'Cue B',TEAL,.8)]:
        ax.scatter(x,y,s=300,marker='*',color=col,edgecolor='white',zorder=3)
        ax.text(x,y-.55 if y<0 else y+.4,label,ha='center',color=col,fontweight='bold')
    x=np.arange(50); spatial=np.exp(-.5*((x-33)/5)**2)
    ax.imshow(spatial[None,:],extent=(5,45,2.5,2.85),cmap='Greys',aspect='auto',vmin=0,vmax=1)
    ax.text(25,3,'MEC · spatial input',ha='center')
    ax.add_patch(Rectangle((5,1.6),40,.35,fill=False,color=GREY))
    for cue,col in zip(cues,[ORANGE,TEAL]): ax.add_patch(Rectangle((5+cue*.8,1.6),2,.35,color=col))
    ax.text(25,2.1,'LEC · cue identity',ha='center')

    fields=a['probe_ca1'][ri]
    circular_source = ROOT / 'src/results/preprint/figure3_circular_heatmap'
    circular = np.load(circular_source/'arrays.npz')['ca1_activity']
    # Sort once by preferred position in context A, retaining neuron identities.
    order_b = np.argsort(circular[0].argmax(0), kind='stable')
    fig,axes = plt.subplots(1,2,figsize=(8.2,3.8),layout='constrained',sharey=True)
    fig.suptitle('B   CA1 activity along the circular track',x=.025,ha='left',fontsize=13,fontweight='bold')
    for ci,ax in enumerate(axes):
        im=ax.imshow(circular[ci][:,order_b].T,origin='upper',aspect='auto',
                     interpolation='nearest',cmap='plasma',vmin=0,vmax=circular.max(),
                     extent=(-.5,49.5,499.5,-.5))
        for cue in cues: ax.axvline(cue,color='white',lw=1.2,alpha=.7)
        ax.set(xlabel='Track position',title=f'Cue context {chr(65+ci)}',
               xticks=[0,10,30,49],yticks=[0,250,499])
    axes[0].set_ylabel('CA1 neuron (shared order)')
    fig.colorbar(im,ax=axes,label='Mean CA1 activity',shrink=.82)
    figs.append(('b',fig))

    fig,ax=panel('c','Cue-schedule transitions')
    x=np.arange(2,41)
    for si,s in enumerate(a['schedule_conditions'].tolist()):
        band(ax,x,a['transition_similarity'][ri,:,si],PURPLE if s=='swap' else GREY,'Cue exchange' if s=='swap' else 'No-swap control')
    si=a['schedule_conditions'].tolist().index('swap')
    for boundary in x[a['cue_changed'][ri,0,si]]: ax.axvline(boundary,color=PURPLE,ls='--',lw=.8,alpha=.4)
    ax.set(xlabel='Probe after lap',ylabel='CA1 tuning similarity',ylim=(0,1.02))
    ax.legend(frameon=False,fontsize=8,loc='lower right')

    fig,ax=panel('d','Event-aligned reconfiguration')
    for si,s in enumerate(d['schedule_conditions'].tolist()):
        band(ax,d['relative_laps'],d['step_similarity'][di,:,si].mean(1),PURPLE if s=='swap' else GREY,'Cue exchange' if s=='swap' else 'No-swap control')
    ax.axvline(0,color=PURPLE,ls='--',lw=1,alpha=.5)
    ax.set(xlabel='Laps relative to cue exchange',ylabel='Consecutive-lap tuning similarity',ylim=(0,1.02))
    ax.legend(frameon=False,fontsize=8,loc='lower right')

    scores=np.column_stack([a['spatial_stability'][ri].mean(1),a['cue_modulation'][ri].mean(1)])
    selected=int(np.argmin(((scores-np.median(scores,axis=0))**2).sum(1)))
    f=fields[selected]; order=np.argsort(f.mean(0).argmax(0)); vmax=np.quantile(f,.97)
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.8),layout='constrained',sharey=True)
    fig.suptitle('E   Instructive-model CA1 activity',x=.025,ha='left',fontsize=13,fontweight='bold')
    for ci,ax in enumerate(axes):
        im=ax.imshow(f[ci][:,order].T,origin='lower',aspect='auto',cmap='magma',vmin=0,vmax=vmax,extent=(-.5,49.5,-.5,49.5))
        for cue in cues: ax.axvline(cue,color='white',ls='--',lw=.8,alpha=.75)
        ax.set(xlabel='Track position',title=f'Cue context {chr(65+ci)}')
    axes[0].set_ylabel('CA1 unit (shared order)')
    fig.colorbar(im,ax=axes,label='CA1 activity',shrink=.82)
    figs.append(('e',fig))
    for letter,fig in figs:
        for ext in ['png','svg']: fig.savefig(OUT/f'plot_{letter}.{ext}',dpi=300)
        plt.close(fig)
    (OUT/'provenance.json').write_text(json.dumps({'model':'Instructive-driven (base)','sources':[str(source.relative_to(ROOT)),str(dyn_source.relative_to(ROOT))],'seeds':a['root_seeds'].tolist(),'representative_seed':int(a['root_seeds'][selected]),'cue_positions':cues,'panel_b':{'source':str(circular_source.relative_to(ROOT)), 'description':'Single-seed 500-CA1 circular-track illustration; mean over 20 frozen probe laps per context; sorted by context A peak, same neurons and raw color scale in both contexts. No enrichment claim.'},'panel_e':'Representative seed closest to median stability/modulation; same unit order and color scale across contexts.'},indent=2)+'\n')

if __name__=='__main__': main()
