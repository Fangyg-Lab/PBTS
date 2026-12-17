"""Reproduce Figure S2 from the arrays in data/."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import numpy as np
H=Path(__file__).resolve().parent.parent
allarr=np.load(H/'data/update_interval/RMSE_plot_data.npz')
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.labelsize':16,'legend.fontsize':13,'xtick.labelsize':13,'ytick.labelsize':13,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(12.7,5.1),layout='constrained')
for ax,fam,letter,name in zip(axes,['WQ_1D','AD_1D'],['(a)','(b)'],['Wolfe–Quapp model','Vacuum AD']):
    for seg,col in [(1,'#d55e00'),(2,'#0d47a1'),(4,'#009e73')]:
        prefix=f'{fam}_{seg}ps';t=allarr[prefix+'_time_ns'];y=allarr[prefix+'_rmse']
        for v in y:ax.plot(t,v,color=col,alpha=.24,lw=.8)
        ax.plot(t,allarr[prefix+'_pooled'],color=col,lw=2.2,label=f'{seg} ps')
    ax.axhline(.5,color='#555555',ls=(0,(5,4)),lw=1.1);ax.text(.98,.5,r'0.5 $k_{\mathrm{B}}T$',transform=ax.get_yaxis_transform(),ha='right',va='bottom',fontsize=11)
    ax.set(xlabel='Cumulative MD time (ns)',ylabel=r'RMSE ($k_{\mathrm{B}}T$)',yscale='log',xlim=(0,t[-1]));ax.grid(alpha=.15);ax.legend(frameon=False)
    ax.text(-.12,1.03,letter,transform=ax.transAxes,fontsize=17,fontweight='bold');ax.text(.04,.05,name,transform=ax.transAxes,fontsize=13)
for ext in ['png','pdf','svg']:fig.savefig(H/'figures'/f'Figure_S02.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
