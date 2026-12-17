"""Reproduce Figure 3 from the arrays in data/."""
from pathlib import Path
(Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
import json, shutil, hashlib
import numpy as np
trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, FixedLocator, FuncFormatter, NullFormatter

H=Path(__file__).resolve().parents[1];W=H.parent
for n in ['data','figures','reports']:(H/n).mkdir(exist_ok=True)
z=np.load(H/'data/EXPERIMENT.npz');o=np.load(H/'data/ORACLE.npz');B=np.load(H/'data/COMPARISON.npz')
D=np.load(H/'data/SCAN_AND_FES.npz')
COL=['#0d47a1','#d97835'];LAB=['Population balance','Mean balance'];N=z['N'];ids=z['indices']+1
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':14,'xtick.labelsize':12,'ytick.labelsize':12,'legend.fontsize':12,'axes.linewidth':.9,'mathtext.fontset':'dejavusans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig=plt.figure(figsize=(16,10.0))
gs=fig.add_gridspec(2,3,left=.063,right=.985,bottom=.083,top=.955,wspace=.36,hspace=.39)
def tag(a,l):a.annotate(f'({l})',xy=(0,1),xycoords='axes fraction',xytext=(-20,12),textcoords='offset points',fontsize=16,fontweight='bold',annotation_clip=False)
def grid(a):a.grid(axis='y',alpha=.15)

# (a) Exact marginal PMF and the three windows used in the sampling comparison.
a=fig.add_subplot(gs[0,0]);tag(a,'a')
xx=D['grid'];ff=D['reference']-D['reference'].min()
a.plot(xx,ff,color='#263746',lw=2.3,label='Exact PMF')
window_colors=['#218599','#8760a8','#bf5651']
offsets=[(-12,46),(-30,42),(30,42)]
for i,xc in enumerate(z['centers']):
    yc=float(np.interp(xc,xx,ff));col=window_colors[i]
    a.axvspan(xc-.125,xc+.125,color=col,alpha=.10,zorder=0)
    a.scatter([xc],[yc],s=42,color=col,zorder=4)
    a.annotate(f'w{ids[i]}',xy=(xc,yc),xytext=offsets[i],textcoords='offset points',
               fontsize=13,color=col,ha='center',arrowprops=dict(arrowstyle='-',color=col,lw=1.2))
a.set(xlabel=r'Collective variable $x$',ylabel=r'Free energy ($k_BT$)',xlim=(-2.7,2.7),ylim=(-.7,23))
grid(a)

# (b) Equilibrium distributions at the existing barrier window.
sub=gs[0,1].subgridspec(2,1,hspace=.25);q=z['w1_proposal_q'];p0=z['w1_proposal_density'];g=z['gradient'][1]
for j in range(2):
    a=fig.add_subplot(sub[j]);p=p0*np.exp((z['roots'][1,j]-g)*q);p/=trapezoid(p,q)
    pl=trapezoid(p[q<=0],q[q<=0]);mean=trapezoid(p*q,q)
    a.plot(q,p,color=COL[j],lw=2);a.fill_between(q,p,where=q<=0,color=COL[j],alpha=.30);a.fill_between(q,p,where=q>=0,color=COL[j],alpha=.10)
    a.axvline(0,color='#666',ls='--',lw=1);a.axvline(mean,color=COL[j],ls=':',lw=2)
    a.text(.025,.97,LAB[j],va='top',color=COL[j],transform=a.transAxes,fontsize=12)
    a.text(.025,.77,f'Left {pl:.1%} | Right {1-pl:.1%}',va='top',transform=a.transAxes,fontsize=12,bbox=dict(facecolor='white',edgecolor='none',pad=1.0))
    a.text(.98,.96,r'$\langle q\rangle$ = '+('0' if abs(mean)<1e-7 else f'{mean:.4f}'),ha='right',va='top',transform=a.transAxes,fontsize=12)
    a.set(xlim=(-.34,.34),ylim=(0,5.4),ylabel=r'$p(q)$',xticks=[-.2,0,.2])
    if j==0:tag(a,'b');a.tick_params(labelbottom=False)
    else:a.set_xlabel(r'Local displacement $q$ (w13)')

# (c) All 28 deterministic equilibrium roots.
a=fig.add_subplot(gs[0,2]);tag(a,'c');bias=abs(o['roots'][1]-o['exact_gradient'])
for j in range(2):a.plot(o['centers'],bias[j],color=COL[j],marker=['o','s'][j],ms=3.5,lw=1.6,label=LAB[j])
for i,xx in enumerate(z['centers']):
    a.axvline(xx,color='#8f969b',ls=':',lw=.8);a.text(xx,.94,f'w{ids[i]}',ha='center',transform=a.get_xaxis_transform(),fontsize=12)
a.set(xlabel=r'Window center $x_i$',ylabel=r'Equilibrium root bias $|K^*-F\prime|$ ($k_BT$)',xlim=(-3.1,3.1),ylim=(0,.75))
a.legend(frameon=False,loc='upper right',bbox_to_anchor=(1.02,.88));grid(a)

# (e) Center at the true gradient so all three windows have the same zero reference.
sub=gs[1,1].subgridspec(3,1,hspace=.22)
for i in range(3):
    a=fig.add_subplot(sub[i]);mean=z[f'w{i}_mean']-z['gradient'][i];sd=z[f'w{i}_sd']
    for j in range(2):
        a.fill_between(N,mean[:,j]-sd[:,j],mean[:,j]+sd[:,j],color=COL[j],alpha=.18,linewidth=0)
        a.plot(N,mean[:,j],color=COL[j],marker=['o','s'][j],ms=3,lw=1.6)
    a.axhline(0,color='#263746',ls='--',lw=1.2)
    a.set(xscale='log',xlim=(27,2600),xticks=[32,128,512,2048],ylim=(-2.9,3.0),yticks=[-2,0,2])
    a.xaxis.set_major_formatter(ScalarFormatter());a.minorticks_off()
    a.text(.98,.96,f'w{ids[i]}: '+['Left basin','Barrier','Right flank'][i],ha='right',va='top',transform=a.transAxes,fontsize=12);grid(a)
    if i==0:
        tag(a,'e');a.text(.025,.025,r'Shade: $\pm1$ SD',transform=a.transAxes,fontsize=12,color='#555')
    if i==1:a.set_ylabel(r'$\widehat K-F\prime(x_i)$ ($k_BT$)')
    if i<2:a.tick_params(labelbottom=False)
    else:a.set_xlabel(r'Independent sample count $N$')

res=D['residual'];rm=np.sqrt(np.mean(res**2,axis=1))

def md_panel(slot,letter,t,r,annotation):
    a=fig.add_subplot(slot);tag(a,letter)
    for j in range(2):
        for row in r[j]:a.plot(t,row,color=COL[j],lw=.85,alpha=.25)
        a.plot(t,np.sqrt(np.mean(r[j]**2,axis=0)),color=COL[j],lw=2.3,label=LAB[j])
    a.axhline(.5,color='#777',ls='--',lw=1)
    a.text(.98,.5,r'0.5 $k_BT$',transform=a.get_yaxis_transform(),ha='right',va='bottom',fontsize=12,color='#666')
    a.set(xlabel='Cumulative MD time (ns)',ylabel=r'FES RMSE ($k_BT$)',yscale='log',xlim=(0,t[-1]),ylim=(.065,6))
    a.yaxis.set_major_locator(FixedLocator([.1,.2,.5,1,2,5]));a.yaxis.set_major_formatter(FuncFormatter(lambda y,p:f'{y:g}'));a.yaxis.set_minor_formatter(NullFormatter())
    a.legend(frameon=False,loc='lower left');grid(a)
md_panel(gs[1,2],'f',B['WQ_1D_time_ns'],B['WQ_1D_rmse'],'WQ model')
# (d) Deterministic reconstruction: exact gradient, population root, mean root.
a=fig.add_subplot(gs[1,0]);tag(a,'d')
a.bar(range(3),rm,color=['#687681',COL[0],COL[1]],width=.62)
for i,value in enumerate(rm):a.text(i,value+.004,f'{value:.4f}' if i==0 else f'{value:.3f}',ha='center')
a.set(xticks=range(3),xticklabels=['Exact\ngradient','Population\nbalance','Mean\nbalance'],ylabel=r'Global RMSE ($k_BT$)',ylim=(0,.165));grid(a)
for ext in ['png','pdf','svg']:fig.savefig(H/'figures'/f'Figure3.{ext}',dpi=220,facecolor='white')
plt.close(fig)
