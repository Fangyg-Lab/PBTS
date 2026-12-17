"""Plot the window-scale tests in Figure S6."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import sys,json
D=Path(__file__).resolve().parents[1]
R=D.parents[1]
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':14,'legend.fontsize':11,'xtick.labelsize':12,'ytick.labelsize':12,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
S=json.loads((D/'data/unified/SCALE_LAW.json').read_text())
alpha=np.array(S['scales']);bias=np.array(S['RMS_bias']);err=np.array(S['leading_prediction_relative_L2_error'])
sc=np.load(D/'data/condensed_si/window_scales.npz')
o=np.load(D/'data/condensed_si/window_oracle.npz')
fig,axes=plt.subplots(1,3,figsize=(14.8,4.4),layout='constrained')
colors=['#0d47a1','#d97835'];labels=['Population balance','Mean balance']
for j,(color,label) in enumerate(zip(colors,labels)):
 axes[0].loglog(alpha,bias[:,j],'-o',color=color,lw=1.8,ms=4,label=label)
 axes[0].loglog(alpha,bias[0,j]*(alpha/alpha[0])**2,'--',color=color,lw=1.2)
 axes[1].loglog(alpha,err[:,j],'-o',color=color,lw=1.8,ms=4)
 y=sc['rmse'][:,j]
 for r in range(3):axes[2].plot(sc['epsilon'],y[:,r],color=color,alpha=.25,lw=.8,marker=['o','s','^'][r],ms=3)
 axes[2].plot(sc['epsilon'],np.sqrt(np.mean(y*y,axis=1)),'o-',color=color,lw=2,ms=4)
 axes[2].plot(o['epsilon'],np.std(o['fes'][:,j]-o['reference'],axis=-1),'s--',color=color,lw=1.6,ms=4)
axes[0].set(ylabel=r'Root bias RMS ($k_BT$ / unit $x$)')
axes[0].legend(frameon=False,loc='upper left')
axes[0].text(.98,.03,r'Dashed: $\alpha^2$',ha='right',va='bottom',transform=axes[0].transAxes,fontsize=12)
axes[1].set(ylabel='Leading-order relative error')
axes[2].set(ylabel=r'FES RMSE ($k_BT$)',xticks=[.5,1,1.5],ylim=(0,None))
axes[2].legend(handles=[Line2D([],[],color='#444',lw=2,label='MD'),Line2D([],[],color='#444',lw=1.6,ls='--',label='Deterministic roots')],frameon=False,loc='upper center',bbox_to_anchor=(.5,.82))
for i,ax in enumerate(axes):
 ax.set_xlabel(r'Window scale $\alpha$');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
 ax.text(-.15,1.04,'('+chr(97+i)+')',transform=ax.transAxes,weight='bold',fontsize=17)
for ext in ['png','svg','pdf']:fig.savefig(D/f'figures/Figure_S06.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
print('Figure S6 saved.')
