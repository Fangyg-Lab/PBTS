"""Reproduce Figure S10 from the arrays in data/."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import sys
HERE=Path(__file__).resolve()
R=HERE.parents[1]
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=HERE.parents[1] if HERE.parent.name=='scripts' else R/'pbts_supporting_materials_20261024_v21/PBTS_Supporting_Information'
z=np.load(D/'data/Same_history_WHAM/FIGURE_DATA.npz')
plt.rcParams.update({'font.family':'Arial','font.size':14,'axes.labelsize':15,'legend.fontsize':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for j,system in enumerate(['WQ','AD']):
    g=z[system+'_grid'];ref=z[system+'_reference'];offset=ref.min();gx=g if system=='WQ' else np.rad2deg(g)
    ax=axs[0,j]
    ax.plot(gx,ref-offset,color='.55',lw=2.5,label='Reference')
    ax.plot(gx,z[system+'_1_PBTS']-offset,color='black',lw=1.7,label='PBTS')
    ax.plot(gx,z[system+'_1_WHAM 2000 bw0.02']-offset,color='#0d47a1',lw=1.7,ls='--',label='WHAM')
    ax.text(.04,.94,'Wolfe–Quapp' if system=='WQ' else 'Alanine dipeptide',transform=ax.transAxes,va='top')
    ax.set(xlabel='Collective variable x' if system=='WQ' else r'$\phi$ (deg)',ylabel=r'Free energy ($k_{\mathrm{B}}T$)')
    ax.legend(loc='lower center',frameon=False)
    ax=axs[1,j]
    methods=['PBTS']+[f'WHAM 2000 bw{bw}' for bw in [.01,.02,.04]]
    vals=np.array([[np.std(z[f'{system}_{r}_{method}']-ref) for r in [1,2,3]] for method in methods])
    pooled=np.sqrt(np.mean(vals**2,axis=1))
    ax.bar(range(4),pooled,color=['black']+['#0d47a1']*3,alpha=.8,width=.65)
    for r,mark in enumerate(['o','s','^']):
        ax.plot(np.arange(4)+(r-1)*.13,vals[:,r],mark,ms=6,mfc='white',mec='.25',ls='none')
    labels=['PBTS']+['WHAM\n'+rf'$\sigma={bw}$' for bw in [.01,.02,.04]]
    ax.set_xticks(range(4),labels)
    ax.set_ylabel(r'FES RMSE ($k_{\mathrm{B}}T$)')
    ax.set_ylim(0,vals.max()*1.23);ax.grid(axis='y',alpha=.15)
for label,ax in zip('abcd',axs.ravel()):
    ax.text(-.13,1.03,f'({label})',transform=ax.transAxes,fontweight='bold',fontsize=18)
for suffix in ['png','pdf','svg']:fig.savefig(D/'figures'/f'Figure_S10.{suffix}',dpi=240)

