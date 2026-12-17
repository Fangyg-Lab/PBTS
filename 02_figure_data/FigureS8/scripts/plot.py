"""Plot RMSE in the low-free-energy region."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
z=np.load(ROOT/'data/COMPARISON.npz')
fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
for ax,family in zip(axes,['WQ_1D','AD_1D']):
    t=z[family+'_time_ns']
    for method,label,color in [('PBTS','PBTS','black'),('OPES','OPES','#009e73'),('UI_k200','UI','#08519c'),('eABF','eABF','#8c6d31')]:
        values=z[family+'_'+method+'_low_rmse']
        for run in values:ax.plot(t,run,color=color,alpha=.23,lw=.8)
        ax.plot(t,np.sqrt(np.mean(values**2,axis=0)),color=color,label=label,lw=2)
    ax.axhline(.5,color='gray',ls='--',lw=1)
    ax.set(xlim=(0,t[-1]),yscale='log',xlabel='Cumulative MD time (ns)',ylabel=r'Low-region FES RMSE ($k_BT$)')
    ax.legend(frameon=False,ncol=2);ax.grid(alpha=.15)
for ext in ['png','pdf','svg']:fig.savefig(ROOT/f'figures/Figure_S08.{ext}',dpi=250)
