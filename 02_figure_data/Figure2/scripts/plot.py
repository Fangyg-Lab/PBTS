"""Reproduce Figure 2 from the arrays in data/."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import os,json,hashlib
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
H=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':14,'xtick.labelsize':12,'ytick.labelsize':12,'legend.fontsize':12,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.85,'svg.fonttype':'none','savefig.facecolor':'white'})
z=np.load(H/'data/WQ_1D_panels.npz');s=np.load(H/'data/WQ_2D.npz')
fig=plt.figure(figsize=(12,7))
refcol='#263746';pb='#d97835';grad='#23798c'
top=[fig.add_axes([.075,.600,.390,.37]),fig.add_axes([.578,.600,.390,.37])]
def letter(ax,x):ax.annotate('('+x+')',xy=(0,1),xycoords='axes fraction',xytext=(-20,12),textcoords='offset points',fontsize=16,fontweight='bold',ha='left',va='bottom',annotation_clip=False)
a=top[0];a.plot(z['x'],z['gradient_reference'],color=refcol,ls='--',lw=1.6,label='Exact PMF gradient');a.plot(z['x'],z['gradients'][0],color=grad,lw=1.7,label='Reconstructed gradient');a.scatter(z['centers'],z['roots'][0],s=23,color=pb,zorder=4,label=r'Window root $\widehat K_i$')
a.set(xlabel='$x$',ylabel=r'$dF/dx$ ($k_BT$)',xlim=(-3.1,3.1),xticks=[-3,-2,-1,0,1,2,3]);a.legend(frameon=False,loc='upper left');letter(a,'a')
a=top[1];a.plot(z['x'],z['reference'],color=refcol,ls='--',lw=1.6,label='Exact PMF');a.plot(z['x'],z['curves'][0],color='#0d47a1',lw=1.8,label='PBTS reconstruction');a.scatter(z['centers'],z['points'][0],s=21,color=pb,zorder=4,label='PBTS at window centers')
a.set(xlabel='$x$',ylabel=r'Free energy ($k_BT$)',xlim=(-3.1,3.1),xticks=[-3,-2,-1,0,1,2,3]);a.legend(frameon=False,loc='upper center');a.text(.5,.52,f'RMSE = {np.std(z["curves"][0]-z["reference"]):.3f} '+r'($k_BT$)',ha='center',transform=a.transAxes,fontsize=12);letter(a,'b')
for a in top:a.grid(axis='y',alpha=.15);a.yaxis.set_major_locator(MaxNLocator(5))
axis=s['axis'];ref=s['reference'];f=s['fes'][0];assert bool(s['valid'][0]);f=f-np.mean(f-ref)
for j,(left,v) in enumerate(zip([.075,.390,.705],[ref,f,f-ref])):
    # Panels c and d each carry the same 0–30 energy colorbar.
    a=fig.add_axes([left,.108,.218,.218*12/7])
    for spine in a.spines.values():spine.set_visible(True)
    error=j==2;levels=np.linspace(-1,1,41) if error else np.linspace(0,30,61)
    mask=np.zeros_like(ref,dtype=bool) if error else ref>30
    view=np.ma.clip(np.ma.masked_where(mask,v),levels[0],levels[-1])
    im=a.contourf(axis,axis,view.T,levels=levels,cmap='RdBu_r' if error else 'YlGnBu_r',extend='neither')
    # Prevent seams in vector output.
    if hasattr(im,'set_edgecolor'):im.set_edgecolor('face')
    else:
        for collection in im.collections:collection.set_edgecolor('face')
    if True:
        ca=fig.add_axes([left+.226,.108,.011,.218*12/7])
        cb=fig.colorbar(im,cax=ca,ticks=[-1,-.5,0,.5,1] if error else [0,5,10,15,20,25,30]);ca.text(.5,1.025,r'($k_BT$)',transform=ca.transAxes,ha='center',va='bottom',fontsize=12)
    if error:
        a.contour(axis,axis,ref.T,levels=[30],colors='#333333',linestyles='--',linewidths=.9)
        a.text(.04,.035,f'RMSE = {np.std(f-ref):.3f} '+r'($k_BT$)',transform=a.transAxes,fontsize=12,bbox=dict(facecolor='white',alpha=.86,edgecolor='none',pad=2))
    a.set(xlabel='$x$',ylabel='$y$',xlim=(-3,3),ylim=(-3,3),xticks=[-3,0,3],yticks=[-3,0,3],aspect='equal');letter(a,'cde'[j])
for ext in ['png','pdf','svg']:fig.savefig(H/'figures'/f'Fig2_polynomial_core_validation.{ext}',dpi=300,bbox_inches='tight',pad_inches=.06)
plt.close(fig)
report={'source_repetition':1,'RMSE_1D':float(np.std(z['curves'][0]-z['reference'])),'RMSE_2D':float(np.std(f-ref)),'inputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (H/'data').glob('*.npz')}}
print(json.dumps(report,indent=2))
