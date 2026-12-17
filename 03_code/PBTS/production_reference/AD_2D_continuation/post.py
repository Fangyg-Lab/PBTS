from pathlib import Path
import os,sys,json
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
D=Path(__file__).resolve().parent;S=D.parent/'AD_2D';sys.path.insert(0,str(S/'scripts'))
import runner as R
import importlib.util
spec=importlib.util.spec_from_file_location('original_post',S/'scripts/post.py');oldpost=importlib.util.module_from_spec(spec);spec.loader.exec_module(oldpost)
R.verify();(D/'data').mkdir(exist_ok=True);(D/'figures').mkdir(exist_ok=True)
sources=json.loads((D/'SOURCES.json').read_text());roots=np.full((3,250,20,20,2),np.nan);audit=[];incomplete=[]
for a in sources:
    p=Path(a['directory']);r,w=a['rep'],a['window']
    try:
        m=json.loads((p/'RESULT.json').read_text());assert m['status']=='COMPLETE_FIXED_BUDGET' and m['ps_per_window']==500
        hashes=json.loads((p/'SHA256.json').read_text())
        for name in ['RESULT.json','TRAJECTORY.npz']:assert R.sha(p/name)==hashes[name],(p,name)
        z=np.load(p/'TRAJECTORY.npz');frames=z['frames'];assert frames.shape==(250,21,6) and np.isfinite(frames).all()
        assert np.max(abs(R.wrap(frames[1:,0]-frames[:-1,-1])))<1e-5
        i,j=divmod(w,20);roots[r-1,:,i,j]=z['roots'];audit.append(dict(a,valid_endpoint=bool(np.isfinite(z['roots'][-1]).all()),trajectory_sha256=hashes['TRAJECTORY.npz']))
    except Exception as e:incomplete.append(dict(a,error=str(e)))
R.dump(D/'AUDIT.json',dict(complete_verified=len(audit),incomplete=incomplete,rows=audit))
if incomplete:
    R.dump(D/'RESULTS.json',dict(status='INCOMPLETE_PRODUCTION_OR_AUDIT_FAILURE',complete_verified=len(audit),missing=len(incomplete)))
    raise RuntimeError(f'{len(incomplete)} windows incomplete or failed audit; see AUDIT.json')
axis=-np.pi+(np.arange(200)+.5)*2*np.pi/200;valid=np.isfinite(roots).all(axis=(2,3,4));fes=np.full((3,250,200,200),np.nan)
for r in range(3):
    for t in np.flatnonzero(valid[r]):fes[r,t]=oldpost.reconstruct(roots[r,t],axis)
np.savez_compressed(D/'data/RECONSTRUCTION.npz',axis=axis,roots=roots,fes=fes,valid=valid,ps_per_window=np.arange(1,251)*2)
R.dump(D/'RECONSTRUCTION_FROZEN.json',dict(reference_used=False,sha256=R.sha(D/'data/RECONSTRUCTION.npz')))
ref=np.load(S/'reference/reference.npz');assert np.allclose(axis,ref['phi']) and np.allclose(axis,ref['psi'])
reference=ref['opes_consensus'];reference-=reference.min();mask=reference<60
rmse=np.std((fes-reference).reshape(3,250,-1),axis=-1)/R.KT;low=np.std((fes-reference)[:,:,mask],axis=-1)/R.KT
np.savez_compressed(D/'data/ANALYSIS.npz',axis=axis,fes_kbt=fes/R.KT,reference_kbt=reference/R.KT,roots=roots,rmse_kbt=rmse,region_rmse_kbt=low,total_md_ns=np.arange(1,251)*.8)
result=dict(status='COMPLETE_FIXED_BUDGET',windows=400,replicates=3,ps_per_window=500,valid_endpoint=valid[:,-1],endpoint_valid_roots=np.isfinite(roots[:,-1]).all(axis=-1).sum(axis=(1,2)),endpoint_rmse_kbt=rmse[:,-1],region_endpoint_rmse_kbt=low[:,-1],convergence_assessed=False,missing_roots_not_filled=True)
R.dump(D/'RESULTS.json',result)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(3,3,figsize=(12,11));deg=axis*180/np.pi
for r in range(3):
    for j,title in enumerate(['OPES reference','PBTS','Difference']):
        ax=axs[r,j];ax.set(title=f'Rep {r+1}: {title}',xlabel='phi / degree',ylabel='psi / degree')
        if j and not valid[r,-1]:ax.text(.5,.5,'Incomplete valid-root coverage\nFES not reconstructed',ha='center',va='center',transform=ax.transAxes);continue
        y=reference/R.KT if j==0 else (fes[r,-1]-np.mean(fes[r,-1]-reference))/R.KT
        if j==2:y-=reference/R.KT
        im=ax.pcolormesh(deg,deg,y.T,shading='auto',cmap='coolwarm' if j==2 else 'YlGnBu_r',vmin=-2 if j==2 else 0,vmax=2 if j==2 else 30);fig.colorbar(im,ax=ax,label='kBT')
fig.tight_layout()
for ext in ['png','pdf','svg']:fig.savefig(D/'figures'/('FES_2D.'+ext),dpi=180)
plt.close(fig);fig,ax=plt.subplots(figsize=(7,4))
for r in range(3):ax.plot(np.arange(1,251)*.8,rmse[r],label=f'Rep {r+1}')
ax.set(xlabel='Total MD per replicate / ns',ylabel='Full-grid RMSE / kBT');ax.legend();ax.grid(alpha=.2);fig.tight_layout()
for ext in ['png','pdf','svg']:fig.savefig(D/'figures'/('RMSE_time.'+ext),dpi=180)
print(json.dumps(R.clean(result)),flush=True)
