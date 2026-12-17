"""Reproduce Figure 5 from the arrays in data/. The OPES reference is at 300 K."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import json,hashlib,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

O=Path(__file__).resolve().parents[1]
H=O
z=np.load(H/'data/AD_1D_panels.npz');v=np.load(H/'data/AD_2D.npz')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':14,'xtick.labelsize':12,'ytick.labelsize':12,
 'legend.fontsize':12,'axes.linewidth':.9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
PB='#0d47a1';REF='#263746';G='#23798c';ORANGE='#d97835'
fig=plt.figure(figsize=(16,9.2))
gs=fig.add_gridspec(2,3,left=.058,right=.974,bottom=.09,top=.94,wspace=.36,hspace=.40)
axs=np.array([[fig.add_subplot(gs[i,j]) for j in range(3)] for i in range(2)])
def letter(a,l):a.annotate(f'({l})',xy=(0,1),xycoords='axes fraction',xytext=(-20,12),textcoords='offset points',fontsize=16,fontweight='bold',ha='left',va='bottom',annotation_clip=False)
a=axs[0,0]
a.axis('off')
mol=a.inset_axes([.04,0,.92,1])
mol.imshow(plt.imread(O/'assets/AD_phi_psi_annotated.png'))
mol.axis('off')
x=np.degrees(z['x']);c=np.degrees(z['centers']);rep=0
a=axs[0,1]
a.plot(x,z['gradients'][rep],color=G,lw=2,label='Periodic FES gradient')
a.scatter(c,z['roots'][rep],s=27,color=ORANGE,label=r'Cumulative roots $\widehat{K}_i$')
a.set(xlabel=r'$\phi$ (°)',ylabel=r'$dF/d\phi$ ($k_BT\,\mathrm{rad}^{-1}$)',xlim=(-180,180),xticks=[-180,0,180],ylim=(-35,42))
a.legend(frameon=False,loc='upper left');a.grid(axis='y',alpha=.18)
a=axs[0,2]
a.plot(x,z['reference'],color=REF,ls='--',lw=1.8,label='100 ns OPES reference')
a.plot(x,z['curves'][rep],color=PB,lw=2,label='PBTS reconstruction')
a.scatter(c,z['points'][rep],s=25,color=PB,label='PBTS at window centers')
a.set(xlabel=r'$\phi$ (°)',ylabel=r'Free energy ($k_BT$)',xlim=(-180,180),xticks=[-180,0,180],ylim=(-1,32))
a.legend(frameon=False,loc='upper left');a.grid(axis='y',alpha=.18)
rmse=float(np.std(z['curves'][rep]-z['reference']))
a.text(.05,.55,f'RMSE = {rmse:.3f} '+r'($k_BT$)',transform=a.transAxes,fontsize=12)
assert bool(v['valid'][0])
ref=v['reference'];raw=v['fes'][0];aligned=raw-np.mean(raw-ref);axis=np.degrees(v['axis'])
for i,a in enumerate(axs[1]):
 error=i==2;values=[ref,aligned,aligned-ref][i]
 levels=np.linspace(-1,1,41) if error else np.linspace(0,30,61)
 cmap='RdBu_r'
 im=a.contourf(axis,axis,np.clip(values,*[levels[0],levels[-1]]).T,levels=levels,cmap=cmap,extend='neither')
 cb=fig.colorbar(im,ax=a,fraction=.046,pad=.028,ticks=[-1,-.5,0,.5,1] if error else [0,5,10,15,20,25,30])
 cb.set_label(r'($k_BT$)',labelpad=3);cb.ax.tick_params(labelsize=12)
 a.set(xlabel=r'$\phi$ (°)',ylabel=r'$\psi$ (°)',xlim=(-180,180),ylim=(-180,180),xticks=[-180,0,180],yticks=[-180,0,180]);a.set_aspect('equal')
 for spine in a.spines.values():spine.set_visible(True)
 if error:a.text(.035,.04,f'RMSE = {np.std(raw-ref):.3f} '+r'($k_BT$)',transform=a.transAxes,fontsize=12,bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=2))
# Anchor panel labels to the shared layout grid, not aspect-adjusted axes.
label_positions={}
for i,l in enumerate('abcdef'):
    row,col=divmod(i,3)
    box=gs[row,col].get_position(fig)
    xx=box.x0-20/72/fig.get_figwidth()
    yy=box.y1+12/72/fig.get_figheight()
    fig.text(xx,yy,f'({l})',fontsize=16,fontweight='bold',ha='left',va='bottom')
    label_positions[l]=[xx,yy]
assert all(abs(label_positions[u][0]-label_positions[v][0])<1e-12 for u,v in zip('abc','def'))
assert len({label_positions[l][1] for l in 'abc'})==1
assert len({label_positions[l][1] for l in 'def'})==1
for ext in ['png','pdf','svg']:fig.savefig(O/'figures'/f'Figure5.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
plt.close(fig)
report={'1D_repeat':1,'2D_repeat':1,'source_new_pair':4,'RMSE_1D_kBT':rmse,'RMSE_2D_kBT':float(np.std(raw-ref)),
 'panel_order':['molecule','gradient','1D FES','2D OPES','2D PBTS','signed difference'],
 'colormaps':{'d/e':'RdBu_r, 0 to 30 kBT, separate colorbars','f':'RdBu_r, -1 to 1 kBT, separate colorbar'},
 'data_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (H/'data').glob('*.npz')}}
print(json.dumps(report,indent=2))
