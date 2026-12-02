"""Compose Figure 4 from existing matched-reference experiments; no simulations."""
from pathlib import Path
import os
import csv, json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.preprint_common import recall_cosine
from experiments.figure4_parameter_sensitivity import sweep_values
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];MEDIA=Path(os.environ.get('KAM_PLOTS', ROOT/'runs/plots'));OUT=MEDIA/'figure4plots'
RESULTS = Path(os.environ.get('KAM_RESULTS', ROOT/'src/results'))
COLORS=['#7446a5','#138b87'];LABELS=['Rule 1','Rule 2']
plt.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':7,'axes.labelsize':7,
 'axes.titlesize':7,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
 'xtick.major.size':2,'ytick.major.size':2,'svg.fonttype':'none','pdf.fonttype':42})

def band(ax,x,v,c,label):
 m=v.mean(0);se=v.std(0,ddof=1)/np.sqrt(len(v))
 ax.plot(x,m,color=c,lw=1.1,label=label)
 ax.fill_between(x,m-se,m+se,color=c,alpha=.16,lw=0)

def heading(fig,x,y,letter,title):
 fig.text(x,y,letter,weight='bold',fontsize=12,va='top')
 fig.text(x+.027,y-.001,title,fontsize=8,va='top')

def main():
    fig=plt.figure(figsize=(180/25.4,190/25.4),facecolor='white')
    heading(fig,.52,.97,'B','Retention · optimized regimes')
    retention=[np.load(RESULTS/f'retention_evolution/{rule}/optimized/arrays.npz')['quality'] for rule in ['base','err2']]
    for i,left in enumerate([.58,.775]):
     ax=fig.add_axes([left,.705,.16,.205])
     # Not-yet-stored memories are masked, not assigned zero recall.
     values=np.ma.masked_invalid(recall_cosine(retention[i].mean(0)))
     cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#eeeeee')
     writes, memories = values.shape
     im=ax.imshow(values,origin='upper',aspect='auto',vmin=0,vmax=1,cmap=cmap,
      extent=(.5,memories+.5,writes+.5,.5),rasterized=True)
     ax.set_title(LABELS[i],pad=4)
     ax.set(xlabel='Memory',xticks=[1,memories//2,memories],yticks=[1,writes//2,writes])
     if i==0:ax.set_ylabel('Memories written')
     else:ax.tick_params(labelleft=False)
    cb=fig.colorbar(im,cax=fig.add_axes([.95,.705,.008,.205]),ticks=[0,.5,1])
    cb.ax.set_title('Cosine',fontsize=6,pad=5);cb.outline.set_linewidth(.5)

    heading(fig,.025,.59,'C','Cue recall · LEC dropout')
    heading(fig,.36,.59,'D','Spatial output · LEC dropout')
    heading(fig,.695,.59,'E','Position recall · MEC dropout')
    a=np.load(RESULTS/'preprint/figure_3/arrays.npz')
    track = json.loads((RESULTS/'preprint/figure_3/config.json').read_text())['track']
    modality_size = track['size'] // 2
    x = 100 * np.rint(a['fractions'] * modality_size) / modality_size
    key=a['key_modes'].tolist().index('normal')
    for k,(metric,ylabel,chance) in enumerate([('lec_cue_accuracy','Cue accuracy',1 / len(track['cue_positions'])),('lec_mec_cosine','MEC output–target cosine',None),('mec_position_accuracy','Position accuracy',1 / track['lap_length'])]):
     ax=fig.add_axes([.085+.335*k,.385,.23,.16])
     for i,rule in enumerate(['base','err2']):
      ri=a['plasticity_rules'].tolist().index(rule)
      band(ax,x,a[metric][ri,:,key].mean(-1),COLORS[i],LABELS[i])
     if chance is not None:ax.axhline(chance,color='.6',lw=.6,ls=':')
     ax.set(xlabel='Input units removed (%)',ylabel=ylabel,xlim=(0,100),ylim=(0,1.02),xticks=[0,50,100],yticks=[0,.5,1])
     if k==0:ax.legend(frameon=False,loc='lower left',handlelength=1.4)

    heading(fig,.025,.29,'F','Parameter sensitivity · full-output cosine similarity')
    sweep = RESULTS/'preprint/figure4_parameter_sensitivity'
    with (sweep/'source_data.csv').open() as stream:
     rows = list(csv.DictReader(stream))
    sweep_config = json.loads((sweep/'config.json').read_text())
    for j,(p,label) in enumerate([('alpha','Learning rate α'),('beta_ca1','CA1 gain β')]):
     ref = sweep_config['reference'][p]
     ax=fig.add_axes([.085+.48*j,.07,.37,.16])
     for i,rule in enumerate(['base','err2']):
      x, values = sweep_values(rows, p, rule, sweep_config)
      band(ax,x,values,COLORS[i],LABELS[i])
     ax.axvline(ref,color='.6',ls=':',lw=.7)
     ax.set(xscale='log',xlabel=label,ylabel='Output–target cosine',ylim=(0,1.02),yticks=[0,.5,1])
     if j==0:ax.legend(frameon=False,loc='lower left',handlelength=1.4)
    body_path = OUT/'figure_4_body.svg'
    fig.savefig(body_path,dpi=600)
    body_path.write_text('\n'.join(line.rstrip() for line in body_path.read_text().splitlines()) + '\n')
    plt.close(fig)

    # Embed the diagram as vector groups, preserving editable text and unique IDs.
    NS='http://www.w3.org/2000/svg';ET.register_namespace('',NS);ET.register_namespace('xlink','http://www.w3.org/1999/xlink')
    body=ET.parse(OUT/'figure_4_body.svg');root=body.getroot()
    diagram=ET.parse(OUT/'plot_a_concept.svg').getroot()
    ids={n.get('id'):'diagram_'+n.get('id') for n in diagram.iter() if n.get('id')}
    for n in diagram.iter():
     for attr,value in list(n.attrib.items()):
      if attr=='id':n.set(attr,ids[value])
      else:
       for old,new in ids.items():
        value=value.replace(f'url(#{old})',f'url(#{new})')
        if value=='#'+old:value='#'+new
       n.set(attr,value)
    # Remove the schematic canvas: it must not paint over panel B's label.
    for parent in diagram.iter():
     for child in list(parent):
      if child.get('id') == 'diagram_patch_1':
       parent.remove(child)
    # Place the 90 × 70 mm diagram at top-left.
    pt=72/25.4
    g=ET.SubElement(root,f'{{{NS}}}g',{'transform':f'translate(0,{3*pt})'})
    for child in diagram:g.append(child)
    path=MEDIA/'figure_4.svg'
    body.write(path,encoding='utf-8',xml_declaration=True)
    (OUT/'composition_sources.json').write_text(json.dumps({
     'B': 'retention_evolution/{base,err2}/optimized/arrays.npz',
     'CDE': 'preprint/figure_3/arrays.npz',
     'F': 'preprint/figure4_parameter_sensitivity/source_data.csv',
     'results_root': str(RESULTS),
    }, indent=2) + '\n')


if __name__ == "__main__":
    main()
