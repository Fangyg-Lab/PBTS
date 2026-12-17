"""Reproduce Figure 6 from the arrays in data/."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import os,json
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parents[1]
H=O
z=np.load(H/'data/COMPARISON.npz');r=json.loads((H/'reports/COMPARISON.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':14,'xtick.labelsize':12,'ytick.labelsize':12,'legend.fontsize':12,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
methods=['PBTS','OPES','UI_k200','eABF'];colors=['#000000','#009E73','#08519C','#8C6D31'];labels=['PBTS','OPES','UI','eABF']
fig,axs=plt.subplots(2,2,figsize=(13.5,9))
fig.subplots_adjust(left=.095,right=.985,bottom=.09,top=.94,hspace=.40,wspace=.30)
spec=[('WQ_1D','rmse',0,r'FES RMSE ($k_BT$)'),('AD_1D','rmse',0,r'FES RMSE ($k_BT$)'),('AD_1D','deltaF',r['AD_1D']['reference_region_deltaF'],r'Absolute $\Delta F_{B-A}$ error ($k_BT$)'),('AD_1D','barrier',r['AD_1D']['reference_barrier'],r'Absolute barrier error ($k_BT$)')]
for i,(ax,(family,key,target,ylabel)) in enumerate(zip(axs.ravel(),spec)):
    t=z[family+'_time_ns']
    for m,col,lab in zip(methods,colors,labels):
        if m=='ABF' and family=='AD_1D':m='eABF';lab='eABF'
        if not np.isfinite(z[family+'_'+m+'_'+key]).any():continue
        y=np.abs(z[family+'_'+m+'_'+key]-target)
        for yy in y:ax.plot(t,yy,color=col,lw=.8,alpha=.22)
        ax.plot(t,np.sqrt(np.mean(y*y,axis=0)),color=col,lw=2.2,label=lab,zorder=5 if m=='PBTS' else 3)
    ax.set(yscale='log',xlim=(0,t[-1]),xlabel='Cumulative MD time (ns)',ylabel=ylabel)
    ax.grid(alpha=.14,which='major');ax.axhline(.5,color='#505050',ls=(0,(5,4)),lw=1.2,zorder=1.5)
    ax.annotate(r'$0.5$ ($k_BT$)',xy=(.985,.5),xycoords=('axes fraction','data'),xytext=(0,5),textcoords='offset points',ha='right',va='bottom',fontsize=12,color='#404040',bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1))
    ax.annotate('('+chr(97+i)+')',xy=(0,1),xycoords='axes fraction',xytext=(-20,12),textcoords='offset points',fontsize=16,fontweight='bold',ha='left',va='bottom',annotation_clip=False)
    ax.legend(ncol=2,loc='upper right',frameon=True,facecolor='white',edgecolor='none',framealpha=.87,fontsize=12)
for ext in ['png','pdf','svg']:fig.savefig(O/'figures'/f'Fig6_equal_budget_eABF.{ext}',dpi=300,bbox_inches='tight',pad_inches=.06)
plt.close(fig)
