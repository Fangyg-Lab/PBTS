"""Reproduce Figure 4 from the arrays in data/."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import json,hashlib,os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
H=Path(__file__).resolve().parents[1];z=np.load(H/'data/FIG4.npz');a=json.loads((H/'reports/FIG4_DEFINITIONS.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':14,'xtick.labelsize':12,'ytick.labelsize':12,'legend.fontsize':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','savefig.facecolor':'white'})
cc=['#7D858B','#238594','#D27C3F','#25384A'];sc=['#D55E00','#0072B2','#8A67A9'];markers=['o','s','^']
def label(ax,s):ax.annotate('('+s+')',xy=(0,1),xycoords='axes fraction',xytext=(-20,12),textcoords='offset points',fontsize=16,fontweight='bold',ha='left',va='bottom',annotation_clip=False)
def save(fig,name):
    for ext in ['png','svg']:fig.savefig(H/'figures'/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(13.5,4.8));fig.subplots_adjust(left=.075,right=.985,bottom=.19,top=.90,wspace=.29)
ax=axs[0]
for k,col in enumerate(cc):
    # The first two components are deterministic, shared across repetitions.
    reps=[0] if k<2 else range(3)
    for rep in reps:
        offset=0 if k<2 else (rep-1)*.055;mark='D' if k<2 else markers[rep]
        x0=k-.15+offset;x1=k+.15+offset;y0=z['baseline_components'][rep,k];y1=z['narrow_components'][rep,k]
        ax.plot([x0,x1],[y0,y1],color=col,alpha=.4,lw=.9)
        ax.scatter(x0,y0,s=48,marker=mark,facecolor=col,edgecolor=col,zorder=3)
        ax.scatter(x1,y1,s=50,marker=mark,facecolor='white',edgecolor=col,lw=1.5,zorder=3)
ax.set(xticks=range(4),xticklabels=['Spatial\nreconstruction','Finite\nwindow','Finite\ntrajectory','Total'],ylabel=r'Component RMS ($k_BT$)',ylim=(-.004,.335),xlim=(-.48,3.48));ax.grid(axis='y',alpha=.14);label(ax,'a')
handles=[Line2D([],[],marker='o',ls='none',markeredgecolor='#404C55',markerfacecolor=fc,label=lb) for fc,lb in [('#404C55','Baseline'),('white','Narrower windows')]]
handles+=[Line2D([],[],marker='D',ls='none',color='#404C55',label='Deterministic')]
handles+=[Line2D([],[],marker=m,ls='none',color='#404C55',label=f'Repeat {r+1}') for r,m in enumerate(markers)]
ax.legend(handles=handles,frameon=False,ncol=3,fontsize=10.5,loc='upper right',columnspacing=.85,handletextpad=.4)
ax=axs[1]
for rep,col in enumerate(sc):
    ax.plot(z['total_md_ns'],z['baseline_rmse'][rep],color=col,lw=1.6)
    ax.plot(z['narrow_time_ns'],z['narrow_rmse'][rep],color=col,lw=1.8,ls='--')
for val,ls,name in [(a['baseline']['population_FES_RMSE'],'-.','Baseline'),(a['scaled_half']['population_FES_RMSE'],':','Narrower windows')]:
    ax.axhline(val,color='#4C5962',ls=ls,lw=1.3,zorder=1)
    ax.annotate(f'{name} exact-root: {val:.3f}',xy=(.03,val),xycoords=('axes fraction','data'),xytext=(0,6),textcoords='offset points',fontsize=10.5,color='#4C5962',va='bottom',bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1))
ax.set(xlim=(0,200),ylim=(0,.4),xlabel='Cumulative MD time (ns)',ylabel=r'Global RMSE ($k_BT$)');ax.grid(alpha=.14);label(ax,'b')
handles=[Line2D([],[],color=c,label=f'Repeat {i+1}') for i,c in enumerate(sc)]
handles+=[Line2D([],[],color='#4C5962',ls=ls,label=lb) for ls,lb in [('-','Baseline'),('--','Narrower windows')]]
ax.legend(handles=handles,frameon=False,ncol=3,fontsize=10.5,loc='upper right',columnspacing=.85,handletextpad=.4)
save(fig,'Fig4_window_localization')
