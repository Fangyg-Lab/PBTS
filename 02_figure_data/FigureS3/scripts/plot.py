"""Reproduce Figure S3 from the arrays in data/."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import sys
D=Path(__file__).resolve().parents[1];R=D.parents[1]
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':14,'legend.fontsize':10,'xtick.labelsize':12,'ytick.labelsize':12,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
COL=['#0d47a1','#d97835','#7a5195']
def tag(ax,l):ax.text(-.15,1.045,f'({l})',transform=ax.transAxes,fontsize=17,weight='bold')
def save(fig,n):
 for ext in ['png','pdf','svg']:fig.savefig(D/f'figures/Figure_S{n:02d}.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)
p=np.load(D/'data/AD_1D/PLOT_DATA.npz');c=np.load(D/'data/AD_1D/COMPARISON.npz');w=np.load(D/'data/condensed_si/WQ_bootstrap.npz')
fig,axs=plt.subplots(3,2,figsize=(11,11),layout='constrained')
xw=w['grid'];refw=c['WQ_1D_reference'];refw=refw-refw.mean();xa=p['phi_deg'];time=p['time_ns'];fa=p['fes']
for r in range(3):
 ax=axs[r,0];y=c['WQ_1D_PBTS_fes'][r,-1];y=y-np.mean(y-refw);off=-refw.min()
 ax.plot(xw,refw+off,'--',color='#263746',lw=1.4,label='Exact PMF');ax.plot(xw,y+off,color=COL[r],lw=1.8,label='PBTS');ax.plot(w['centers'],np.interp(w['centers'],xw,y+off),'o',ms=3,color=COL[r])
 ax.set(xlabel='$x$',ylabel=r'Free energy ($k_BT$)');ax.legend(frameon=False,loc='upper left');tag(ax,'abc'[r]);ax.text(.78,.9,f'Repeat {r+1}',ha='right',transform=ax.transAxes);ax.grid(axis='y',alpha=.15)
 ax=axs[r,1];end=fa[r,-1];off=-end.min();ax.fill_between(xa,p['low'][r]+off,p['high'][r]+off,color=COL[r],alpha=.2,lw=0)
 for tm,ls,alpha in [(1,':',.55),(3,'--',.8),(5,'-',1)]:ax.plot(xa,fa[r,np.argmin(abs(time-tm))]+off,color=COL[r],ls=ls,alpha=alpha,lw=1.8,label=f'{tm} ns')
 ax.plot(xa,p['reference']+np.mean(end-p['reference'])+off,'--',color='#263746',lw=1.3,label='OPES reference')
 ax.set(xlabel=r'$\phi$ (°)',ylabel=r'Free energy ($k_BT$)',xticks=[-180,-90,0,90,180],xlim=(-180,180),ylim=(-1,33));ax.legend(frameon=False,ncol=2,loc='upper left');tag(ax,'def'[r]);ax.text(.78,.9,f'Repeat {r+1}',ha='right',transform=ax.transAxes);ax.grid(axis='y',alpha=.15)
save(fig,3)
