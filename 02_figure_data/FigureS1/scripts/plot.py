"""Reproduce Figure S1 from the arrays in data/."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parents[1]
F=D/'figures';A=D/'data/condensed_si'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':14,'legend.fontsize':10,'xtick.labelsize':12,'ytick.labelsize':12,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
C=['#0d47a1','#d97835','#7a5195'];B=['#0d47a1','#d97835']
def save(fig,n):
 for ext in ['png','pdf','svg']:fig.savefig(F/f'Figure_S{n:02d}.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)
def tidy(ax,letter):
 ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
 ax.text(-.14,1.06,'('+letter+')',transform=ax.transAxes,weight='bold',fontsize=16)
u=np.load(D/'data/AD_1D/UNCERTAINTY.npz');p=np.load(D/'data/AD_1D/PLOT_DATA.npz')
w=np.load(A/'WQ_bootstrap.npz');cmp=np.load(D/'data/AD_1D/COMPARISON.npz')
xw=w['grid'];xa=p['phi_deg'];refw=cmp['WQ_1D_reference'];refw=refw-refw.mean();refa=p['reference'];refa=refa-refa.mean()
fig,axs=plt.subplots(3,3,figsize=(14,10),layout='constrained')
for r in range(3):
 for row,z,x,ref,block in [(0,w,xw,refw,100),(1,u,xa,refa,20)]:
  ax=axs[row,r];point=z[f'rep{r+1}_point'];lo=z[f'rep{r+1}_block{block}_low'];hi=z[f'rep{r+1}_block{block}_high']
  ax.fill_between(x,lo-ref,hi-ref,color=C[r],alpha=.20,lw=0);ax.plot(x,point-ref,color=C[r],lw=1.6);ax.axhline(0,color='#555',ls='--',lw=.8)
  ax.set(xlabel='x' if row==0 else r'$\phi$ (°)',ylabel=r'FES residual ($k_BT$)')
  ax.text(.98,.96,('Wolfe–Quapp' if row==0 else 'AD')+f' | Repeat {r+1}',transform=ax.transAxes,ha='right',va='top',fontsize=11)
  tidy(ax,'abcdef'[row*3+r])
 ax=axs[2,r]
 for block,ls in [(10,':'),(20,'-'),(40,'--')]:ax.plot(xa,u[f'rep{r+1}_block{block}_high']-u[f'rep{r+1}_block{block}_low'],ls=ls,color=C[r],label=f'{block} ps',lw=1.6)
 ax.set(xlabel=r'$\phi$ (°)',ylabel=r'Interval width ($k_BT$)');ax.legend(frameon=False,ncol=3,fontsize=10);tidy(ax,'ghi'[r])
save(fig,1)
