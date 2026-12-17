from pathlib import Path
import json,hashlib
import numpy as np
from scipy.interpolate import CubicSpline
H=Path(__file__).resolve().parents[1];P=json.loads((H/'protocol.json').read_text());is_wq=P['family']=='WQ_1D';KT=.00831446261815324*300
N=28 if is_wq else 25;T=500 if is_wq else 100;centers=np.r_[-3.02,-2.96,np.linspace(-2.85,2.85,24),2.96,3.02] if is_wq else np.linspace(-np.pi,np.pi,26)[:-1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
    def clean(v):
        if isinstance(v,dict):return {k:clean(w) for k,w in v.items()}
        if isinstance(v,(list,tuple,np.ndarray)):return [clean(w) for w in v]
        if isinstance(v,np.generic):return clean(v.item())
        if isinstance(v,float) and not np.isfinite(v):return None
        return v
    p.write_text(json.dumps(clean(x),indent=2)+'\n')
for n,h in json.loads((H/'INPUTS_SHA256.json').read_text()).items():assert sha(H/n)==h
roots=np.full((3,T,N),np.nan);applied=roots.copy();modes={};checks=[]
for r in range(3):
    for w in range(N):
        p=H/'raw'/f'rep{r+1:02d}'/f'w{w+1:02d}' if is_wq else H/'raw/mbar_eta05'/f'rep{r+1:02d}'/f'w{w+1:02d}'
        meta=json.loads((p/('RESULT.json' if is_wq else 'result.json')).read_text());assert meta['status']=='COMPLETE_FIXED_BUDGET' and len(meta['history'])==T
        f=np.load(p/('TRAJECTORY.npz' if is_wq else 'trajectory.npz'))['frames']
        delta=f[1:,0]-f[:-1,-1];delta=delta if is_wq else np.arctan2(np.sin(delta),np.cos(delta));assert np.max(abs(delta))<(1e-12 if is_wq else 1e-5)
        for n,h in enumerate(meta['history']):
            assert not h['update']['newton_K_update'];mode=h['update']['mode'];modes[mode]=modes.get(mode,0)+1
            applied[r,n,w]=float(np.asarray(h['k_used']).ravel()[0])
            if h['root'] is not None:roots[r,n,w]=float(np.asarray(h['root']).ravel()[0])
        checks.append(dict(rep=r+1,window=w+1,source_sha256=sha(p/('TRAJECTORY.npz' if is_wq else 'trajectory.npz'))))
# Use the predefined reconstruction grids.
x=np.linspace(-3.02,3.02,1001) if is_wq else np.linspace(-np.pi,np.pi,1001)[:-1]
fes=np.full((3,T,len(x)),np.nan)
for r in range(3):
    for n in range(T):
        k=roots[r,n]
        if not np.isfinite(k).all():continue
        if is_wq:
            cs=CubicSpline(centers,k,bc_type='natural');a=cs.antiderivative();fes[r,n]=a(x)-a(centers[0])
        else:
            cs=CubicSpline(np.r_[centers,np.pi],np.r_[k,k[0]],bc_type='periodic');a=cs.antiderivative()
            fes[r,n]=(a(x)-a(-np.pi)-cs.integrate(-np.pi,np.pi)*(x+np.pi)/(2*np.pi))/KT
np.savez_compressed(H/'data/RECONSTRUCTION.npz',grid=x,centers=centers,roots=roots,applied=applied,fes_kbt=fes,time_ps=np.arange(1,T+1)*2)
dump(H/'reports/RECONSTRUCTION_FROZEN.json',dict(reference_used=False,sha256=sha(H/'data/RECONSTRUCTION.npz')))
ref=np.load(H/'reference/reference.npz');assert np.allclose(x,ref['grid'])
rf=ref['reference_kbt'];rmse=np.std(fes-rf,axis=-1);pooled=np.sqrt(np.mean(rmse**2,axis=0))
np.savez_compressed(H/'data/ANALYSIS.npz',rmse_kbt=rmse,pooled_rmse_kbt=pooled,reference_kbt=rf,old_rmse_kbt=ref['old_rmse_kbt'])
dump(H/'reports/RESULTS.json',dict(status='COMPLETE_FIXED_BUDGET',family=P['family'],eta=.5,ps_per_window=P['ps_per_window'],total_md_ns=P['total_production_ns'],endpoint_rmse_kbt=rmse[:,-1],pooled_endpoint=pooled[-1],missing_prefixes=np.sum(~np.isfinite(rmse),axis=1),update_modes=modes,uncertainty_analysis='Pending separate block-resampling analysis; no convergence or coverage claim'))
dump(H/'reports/AUDIT.json',dict(status='PASS',checks=checks,physical_Newton_updates=0))
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
t=np.arange(1,T+1)*2;fig,axs=plt.subplots(1,2,figsize=(11,4))
for r in range(3):
    axs[0].plot(t,rmse[r],label=f'Repetition {r+1}');y=fes[r,-1];axs[1].plot(x,y-np.mean(y-rf),label=f'Repetition {r+1}')
axs[1].plot(x,rf,'k--',label='Reference');axs[0].set(xlabel='MD per window / ps',ylabel='RMSE / kBT');axs[1].set(xlabel='x' if is_wq else 'phi / rad',ylabel='F / kBT')
for ax in axs:ax.legend();ax.grid(alpha=.15)
fig.suptitle(P['family']+' | MBAR-guided from first segment, eta=0.5');fig.tight_layout()
for ext in ['png','pdf','svg']:fig.savefig(H/'figures'/('FES_RMSE.'+ext),dpi=180)
plt.close(fig)
print((H/'reports/RESULTS.json').read_text(),flush=True)
