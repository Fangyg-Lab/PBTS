"""Reproduce Figure 7 from the arrays in data/."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
H=Path(__file__).resolve().parents[1];W=H.parent
d=np.load(H/'data/PLOT_DATA.npz')
x=d['phi_deg'];t=d['time_ns'];F=d['fes'];ref=d['reference'];lo=d['low'];hi=d['high'];res=d['residual'];K=d['roots'];pt=d['prefix_time_ns'];klow=d['root_low'];khigh=d['root_high']
times=[1,3,5];selected=[int(np.argmin(abs(t-v))) for v in times]
COL=['#0d47a1','#d97835','#7a5195'];MARK=['o','s','^']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.labelsize':16,'xtick.labelsize':13,'ytick.labelsize':13,'legend.fontsize':12,'axes.linewidth':1.,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
def tag(a,l):a.annotate(f'({l})',xy=(0,1),xycoords='axes fraction',xytext=(-24,12),textcoords='offset points',fontsize=18,fontweight='bold',annotation_clip=False)
def grid(a):a.grid(axis='y',alpha=.16);a.set_axisbelow(True)
def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(H/'figures'/f'{name}.{ext}',dpi=250,facecolor='white')
    plt.close(fig)
def fes(ax,r):
    offset=-F[r,-1].min()
    ax.fill_between(x,lo[r]+offset,hi[r]+offset,color=COL[r],alpha=.18,lw=0)
    for tm,idx,col,ls in zip(times,selected,['#9aa3aa','#74a9cf',COL[r]],['--','-','-']):ax.plot(x,F[r,idx]+offset,color=col,ls=ls,lw=2.3 if tm==5 else 1.8,label=f'{tm} ns')
    handles,labels=ax.get_legend_handles_labels();handles.append(Patch(facecolor=COL[r],alpha=.18));labels.append('5 ns bootstrap interval')
    ax.legend(handles,labels,frameon=False,ncol=2,loc='upper left',columnspacing=1.,handlelength=2.4)
    ax.text(.98,.84,f'Repeat {r+1}',ha='right',va='top',transform=ax.transAxes,fontsize=13)
    ax.set(xlim=(-180,180),ylim=(-1,32),xticks=[-180,-90,0,90,180],xlabel=r'$\phi$ (°)',ylabel=r'Free energy ($k_BT$)');grid(ax)

fig=plt.figure(figsize=(14.6,10.3));gs=fig.add_gridspec(2,2,left=.082,right=.982,bottom=.093,top=.948,wspace=.30,hspace=.37)
ax=fig.add_subplot(gs[0,0]);tag(ax,'a');fes(ax,0)
sub=gs[0,1].subgridspec(3,1,hspace=.19)
limits=(float(np.min(lo-ref)),float(np.max(hi-ref)));pad=.18*(limits[1]-limits[0])
for r in range(3):
    ax=fig.add_subplot(sub[r]);ax.fill_between(x,lo[r]-ref,hi[r]-ref,color=COL[r],alpha=.20,lw=0)
    ax.plot(x,res[r],color=COL[r],lw=1.8);ax.axhline(0,color='#45515d',ls='--',lw=1)
    ax.text(.98,.92,f'Repeat {r+1}',ha='right',va='top',transform=ax.transAxes,color=COL[r],fontsize=13)
    ax.set(xlim=(-180,180),ylim=(limits[0]-pad,limits[1]+pad),xticks=[-180,-90,0,90,180]);grid(ax)
    if r==0:tag(ax,'b')
    if r==1:ax.set_ylabel(r'PBTS $-$ OPES reference ($k_BT$)')
    if r<2:ax.tick_params(labelbottom=False)
    else:ax.set_xlabel(r'$\phi$ (°)')
sub=gs[1,0].subgridspec(2,1,hspace=.26)
for j,win in enumerate([1,22]):
    ax=fig.add_subplot(sub[j])
    for r in range(3):
        ax.fill_between(pt,klow[r,j],khigh[r,j],color=COL[r],alpha=.12,lw=0)
        ax.plot(t,K[r,:,win-1],color=COL[r],lw=1.8,label=f'Repeat {r+1}')
    ax.text(.98,.92,f'w{win:02d}: '+('−180°' if win==1 else '122.4°'),transform=ax.transAxes,ha='right',va='top',fontsize=13)
    ax.set(xlim=(0,5),ylabel=r'$\widehat K$ ($k_BT\,\mathrm{rad}^{-1}$)');grid(ax)
    low,high=ax.get_ylim();ax.set_ylim(low,high+.20*(high-low))
    if j==0:tag(ax,'c');ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel('Cumulative MD time (ns)');ax.legend(frameon=False,loc='lower right',ncol=3,fontsize=11,columnspacing=.65,handlelength=1.25)
# (d) Two matched distributions within one panel; common binning and scale.
from matplotlib.lines import Line2D
dist_source=H/'data/PSI_DISTRIBUTIONS.npz'
histdata=np.load(dist_source);edges=histdata['bin_edges_deg'];hists=histdata['bin_fraction_percent']
assert histdata['windows'].tolist()==[1,22]
assert np.allclose(hists.sum(axis=-1),100)
np.savez_compressed(H/'data/PSI_DISTRIBUTIONS.npz',**{k:histdata[k] for k in histdata.files})
outer=gs[1,1].subgridspec(2,1,height_ratios=[.14,1],hspace=.06)
legend_ax=fig.add_subplot(outer[0]);legend_ax.set_axis_off();tag(legend_ax,'d')
handles=[Line2D([],[],color=COL[r],lw=2,ls=['-','--',':'][r],label=f'Repeat {r+1}') for r in range(3)]
legend_ax.legend(handles=handles,loc='center',frameon=False,ncol=3,fontsize=12,columnspacing=1.,handlelength=2.)
pair=outer[1].subgridspec(1,2,wspace=.30);left=None
for j,win in enumerate([1,22]):
    ax=fig.add_subplot(pair[j],sharey=left)
    if j==0:left=ax
    for r in range(3):ax.stairs(hists[j,r],edges,color=COL[r],ls=['-','--',':'][r],lw=1.9)
    ax.text(.04,.96,f'w{win:02d}: φ = '+('−180°' if win==1 else '122.4°'),transform=ax.transAxes,ha='left',va='top',fontsize=12)
    ax.set(xlim=(-180,180),ylim=(0,47),xticks=[-180,0,180],yticks=[0,10,20,30,40],xlabel='ψ (°)');grid(ax)
    if j==0:ax.set_ylabel('Sample fraction per 10° bin (%)',fontsize=14)
    else:ax.tick_params(labelleft=False)
save(fig,'Fig7_AD_uncertainty_psi_comparison')

