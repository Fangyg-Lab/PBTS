"""Reproduce Figure S7 from the arrays in data/. Use the original paired runs."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter
H=Path(__file__).resolve().parents[1]
A=np.load(H/'data/paired_curves.npz');ys=A['rmse'];t=A['time_ns']
fig,ax=plt.subplots(figsize=(6.6,4.5));fig.subplots_adjust(left=.15,right=.97,bottom=.16,top=.96)
for j,col,label in [(0,'#0d47a1','Population balance'),(1,'#d97835','Mean balance')]:
    for y in ys[j]:ax.plot(t,y,color=col,alpha=.22,lw=.8)
    ax.plot(t,np.sqrt(np.mean(ys[j]**2,axis=0)),color=col,lw=2.2,label=label)
ax.set(xlabel='Cumulative MD time (ns)',ylabel=r'Global RMSE ($k_BT$)',yscale='log',xlim=(0,5),ylim=(.065,1.5))
ax.yaxis.set_major_locator(FixedLocator([.1,.2,.5,1]));ax.yaxis.set_major_formatter(FuncFormatter(lambda y,p:f'{y:g}'));ax.yaxis.set_minor_formatter(NullFormatter())
ax.axhline(.5,color='#666',ls='--',lw=1);ax.text(4.95,.52,r'0.5 ($k_BT$)',ha='right',color='#666',fontsize=12);ax.grid(alpha=.14);ax.legend(frameon=False,loc='lower left')
for ext in ['svg','png','pdf']:fig.savefig(H/f'figures/Figure_S07.{ext}',dpi=300)
plt.close(fig)
