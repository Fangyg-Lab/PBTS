"""Illustrate the exact region boundaries and fixed barrier positions used in scoring."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
z=np.load(ROOT/'data/COMPARISON.npz')
settings=json.loads((ROOT/'data/COMPARISON.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
for ax,family in zip(axes,['WQ_1D','AD_1D']):
    x=z[family+'_grid'];f=z[family+'_reference'];d=settings[family]
    if family=='AD_1D':x=np.degrees(x)
    for region,color in [('A','#64a7c3'),('B','#e6a16e')]:
        ax.axvspan(*d['region_'+region],color=color,alpha=.2,label='Region '+region)
    ax.plot(x,f-f.min(),color='#263746',lw=2)
    for key in ['barrier_start','barrier_top']:ax.axvline(d[key],color='gray',ls='--')
    ax.set(xlabel='x' if family=='WQ_1D' else r'$\phi$ (degrees)',ylabel=r'Free energy ($k_BT$)')
    ax.legend(frameon=False)
for ext in ['png','pdf','svg']:fig.savefig(ROOT/f'figures/Figure_S09.{ext}',dpi=250)
