"""Compose Figure 3 from frozen-probe activity and cue-exchange measurements."""
from pathlib import Path
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle

ROOT=Path(__file__).resolve().parents[2]
MEDIA=Path(os.environ.get('KAM_PLOTS', ROOT/'runs/plots'))
RESULTS = Path(os.environ.get('KAM_RESULTS', ROOT/'src/results'))
PURPLE='#7446a5';GREY='#70747c';TEAL='#138b87';ORANGE='#df8740';INK='#222222'
plt.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':7.5,'axes.labelsize':7.5,
 'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6.5,
 'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,
 'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.spines.top':False,
 'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,
 'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK})

def heading(fig,x,y,letter,title):
 fig.text(x,y,letter,fontweight='bold',fontsize=12,va='top')
 fig.text(x+.024,y-.001,title,fontsize=8,va='top')

def band(ax,x,v,c,label):
 m=v.mean(0);se=v.std(0,ddof=1)/np.sqrt(len(v))
 ax.plot(x,m,color=c,lw=1.15,label=label)
 ax.fill_between(x,m-se,m+se,color=c,alpha=.16,lw=0)

def main():
 a=np.load(RESULTS/'preprint/figure_2/arrays.npz')
 d=np.load(RESULTS/'preprint/remapping_dynamics/arrays.npz')
 with np.load(RESULTS/'preprint/figure3_circular_heatmap/arrays.npz') as illustration:
  b = illustration['ca1_activity']
  cues = illustration['cue_positions']
 _, positions, neurons = b.shape
 ri=a['plasticity_rules'].tolist().index('base');di=d['plasticity_rules'].tolist().index('base')
 fig=plt.figure(figsize=(180/25.4,128/25.4),facecolor='white')
 # Equal lower panels, aligned baselines; equal upper heatmap dimensions.
 heading(fig,.025,.975,'A','Spatial and cue inputs')
 heading(fig,.365,.975,'B','Cue-dependent CA1 activity')
 heading(fig,.025,.473,'C','Cue exchange')
 heading(fig,.365,.473,'D','Event-aligned response')
 heading(fig,.705,.473,'E','Cross-context tuning')

 ax=fig.add_axes([.045,.575,.265,.32]);ax.set(xlim=(0,50),ylim=(-1.3,3.6));ax.axis('off')
 ax.text(25,3.15,'MEC spatial input',ha='center',fontsize=7.5)
 z=np.exp(-.5*((np.arange(100)-65)/10)**2)
 ax.imshow(z[None,:],extent=(4,46,2.48,2.88),cmap='Greys',vmin=0,vmax=1,aspect='auto',rasterized=True)
 ax.add_patch(Rectangle((4,2.48),42,.4,fill=False,ec=GREY,lw=.6))
 ax.text(25,1.95,'LEC cue input',ha='center',fontsize=7.5)
 ax.add_patch(Rectangle((4,1.29),42,.4,fill=False,ec=GREY,lw=.6))
 ax.add_patch(Rectangle((12,1.29),2.8,.4,color=ORANGE,lw=0))
 ax.add_patch(Rectangle((28,1.29),2.8,.4,color=TEAL,lw=0))
 ax.add_patch(Ellipse((25,-.05),44,1.1,fill=False,ec=GREY,lw=1))
 ax.annotate('Start',xy=(3,-.05),xytext=(0,.65),fontsize=7,arrowprops={'arrowstyle':'-','lw':.6,'color':GREY})
 for x,y,label,c,ty in [(15,-.54,'Cue A',ORANGE,-1.15),(31,.48,'Cue B',TEAL,.78)]:
  ax.scatter(x,y,s=95,marker='*',color=c,edgecolor='white',linewidth=.5,zorder=3)
  ax.text(x,ty,label,ha='center',fontsize=7,color=INK)

 order=np.argsort(b[0].argmax(0),kind='stable')
 for ci,left in enumerate([.408,.666]):
  ax=fig.add_axes([left,.565,.232,.32])
  im=ax.imshow(b[ci][:,order].T,origin='upper',aspect='auto',interpolation='nearest',
      cmap='plasma',vmin=0,vmax=b.max(),extent=(-.5,positions-.5,neurons-.5,-.5),rasterized=True)
  for cue in cues:ax.axvline(cue,color='white',lw=.6,alpha=.7)
  ax.set(xlabel='Track position',xticks=[0,*cues,positions-1],yticks=[0,neurons//2,neurons-1])
  ax.set_title(f'Context {chr(65+ci)}',pad=5,fontweight='normal',fontsize=7.5)
  if ci==0:ax.set_ylabel('CA1 neuron')
  else:ax.tick_params(labelleft=False)
 cb=fig.colorbar(im,cax=fig.add_axes([.913,.565,.011,.32]),ticks=[0,.5,1])
 cb.set_label('Mean activity',labelpad=3);cb.outline.set_linewidth(.5)

 ax=fig.add_axes([.085,.115,.225,.285])
 x=np.arange(a['transition_similarity'].shape[-1]) + 2
 for si,s in enumerate(a['schedule_conditions'].tolist()):
  band(ax,x,a['transition_similarity'][ri,:,si],PURPLE if s=='swap' else GREY,'Exchange' if s=='swap' else 'No exchange')
 si=a['schedule_conditions'].tolist().index('swap')
 for event in x[a['cue_changed'][ri,0,si]]:ax.axvline(event,color=PURPLE,ls='--',lw=.55,alpha=.45)
 ax.set(xlabel='Lap',ylabel='Tuning similarity',ylim=(0,1.02),xlim=(1,x[-1]),
        xticks=[1,10,20,30,x[-1]],yticks=[0,.5,1])
 ax.legend(frameon=False,loc='lower right',handlelength=1.5,borderpad=.2,labelspacing=.3)

 ax=fig.add_axes([.425,.115,.225,.285])
 for si,s in enumerate(d['schedule_conditions'].tolist()):
  band(ax,d['relative_laps'],d['step_similarity'][di,:,si].mean(1),PURPLE if s=='swap' else GREY,'Exchange' if s=='swap' else 'No exchange')
 ax.axvline(0,color=PURPLE,ls='--',lw=.55,alpha=.45)
 ax.set(xlabel='Laps from cue exchange',ylabel='Tuning similarity',ylim=(0,1.02),
        xlim=(d['relative_laps'].min(),d['relative_laps'].max()),xticks=[-3,0,3,6,9],yticks=[0,.5,1])

 ax=fig.add_axes([.765,.115,.19,.285])
 stability=a['spatial_stability'][ri].ravel()
 modulation=a['cue_modulation'][ri].ravel()
 ax.scatter(stability,modulation,s=3.5,color=PURPLE,alpha=.3,linewidths=0,rasterized=True)
 ax.axvline(0,color=GREY,ls=':',lw=.6)
 ax.set(xlabel='Spatial tuning similarity',ylabel='Cue modulation',
        xlim=(-1.05,1.05),xticks=[-1,0,1],ylim=(0,None))
 MEDIA.mkdir(parents=True,exist_ok=True)
 for ext in ['svg','png','pdf']:
  fig.savefig(MEDIA/f'figure_3.{ext}',dpi=600,facecolor='white')
 plt.close(fig)
if __name__=='__main__':main()
