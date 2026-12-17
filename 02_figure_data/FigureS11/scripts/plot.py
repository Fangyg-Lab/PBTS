"""Reproduce Figure S11 from the arrays in data/."""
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
z=np.load(D/'data/AD_window_roots/ROOTS.npz');t=z['time_ps'];k=z['root_kBT_per_rad']
fig=plt.figure(figsize=(12,10),layout='constrained');gs=fig.add_gridspec(3,4)
colors=['#0d47a1','#d97835','#278c87','#7a5195','#b34860'];styles=['-','--','-.',':',(0,(5,1,1,1))]
for group in range(5):
 row,col=divmod(group,2);ax=fig.add_subplot(gs[row,col*2:col*2+2] if group<4 else gs[2,1:3]);ax.set_box_aspect(.5)
 ax.axvspan(160,200,color='#eef0f2',zorder=0)
 for j in range(5):
  i=5*group+j;ax.plot(t,k[:,i],color=colors[j],ls=styles[j],lw=1.7,label=f'w{i+1:02d}')
 ax.set(xlim=(0,200),xlabel='MD time per window (ps)',ylabel=r'$\widehat K$ ($k_BT\,\mathrm{rad}^{-1}$)',xticks=[0,50,100,150,200]);ax.grid(axis='y',alpha=.15);tag(ax,'abcde'[group]);ax.margins(y=.18)
 ax.legend(frameon=False,ncol=5,loc='lower center',bbox_to_anchor=(.5,1.01),fontsize=10,columnspacing=.7,handlelength=1.6)
save(fig,11)
print('Figure S11 saved.')

