"""Reproduce Figure S5 from the arrays in data/."""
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
for model,n,file in [(False,5,'AD_2D_fixed500/AD_2D_fixed500.npz')]:
 z=np.load(D/'data'/file);axis=z['axis'] if model else np.degrees(z['axis']);ref=z['reference']
 fig,axs=plt.subplots(3,2,figsize=(9.2,11.4),layout='constrained')
 for col,r in enumerate([1,2]):
  f=z['fes'][r];aligned=f-np.mean(f-ref)
  assert z['valid'][r]
  for row,v in enumerate([ref,aligned,aligned-ref]):
   ax=axs[row,col];diff=row==2;levels=np.linspace(-1,1,41) if diff else np.linspace(0,30,61)
   mask=(ref>30) if model and not diff else np.zeros_like(ref,dtype=bool)
   im=ax.contourf(axis,axis,np.ma.clip(np.ma.masked_where(mask,v),levels[0],levels[-1]).T,levels=levels,cmap='RdBu_r' if diff else 'YlGnBu_r',extend='neither')
   cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.025,ticks=[-1,-.5,0,.5,1] if diff else [0,10,20,30]);cb.ax.set_title(r'($k_BT$)',fontsize=11,pad=8)
   if model and diff:ax.contour(axis,axis,ref.T,levels=[30],colors='#333',linestyles='--',linewidths=.8)
   ax.set_aspect('equal');tag(ax,'abcdef'[col*3+row])
   if row==0:ax.set_title(f'Repeat {r+1}',fontsize=14,pad=14)
   if model:ax.set(xlabel='$x$',ylabel='$y$',xlim=(-3,3),ylim=(-3,3),xticks=[-3,0,3],yticks=[-3,0,3])
   else:ax.set(xlabel=r'$\phi$ (°)',ylabel=r'$\psi$ (°)',xticks=[-180,0,180],yticks=[-180,0,180])
 save(fig,n)
