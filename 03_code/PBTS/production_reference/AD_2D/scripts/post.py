from pathlib import Path
import os,json,hashlib
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
H=Path(__file__).resolve().parents[1];P=json.loads((H/'protocol.json').read_text());KT=.00831446261815324*300
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False))
def reconstruct(k,axis):
    if P['system']=='WQ':
        o=np.load(H/'inputs/OPERATORS.npz');f=(o['T2']@k.ravel()).reshape(20,20);return o['J2']@f@o['J2'].T
    n=20;m=np.fft.fftfreq(n,1/n);a,b=np.meshgrid(m,m,indexing='ij');den=a*a+b*b
    kp=np.fft.fft2(k[:,:,0]);ks=np.fft.fft2(k[:,:,1]);f=np.zeros((n,n),complex);valid=(den>0)&(a!=-10)&(b!=-10)
    f[valid]=-1j*(a*kp+b*ks)[valid]/den[valid];e=np.exp(1j*np.outer(axis+np.pi,m));return (e@f@e.T/(n*n)).real
def main():
    for n,h in json.loads((H/'INPUTS_SHA256.json').read_text()).items():assert sha(H/n)==h,n
    roots=[];verified=0;rows=[]
    for rep in [1,2,3]:
        rr=[]
        for idx in range(400):
            d=H/'raw'/f'rep{rep:02d}'/f'window{idx:03d}';m=json.loads((d/'RESULT.json').read_text());assert m['status']=='COMPLETE_FIXED_BUDGET' and m['ps_per_window']==500
            for n,h in json.loads((d/'SHA256.json').read_text()).items():assert sha(d/n)==h;verified+=1
            z=np.load(d/'TRAJECTORY.npz');assert z['frames'].shape[:2]==(250,21);rr.append(z['roots']);rows.append(m)
        roots.append(np.array(rr).transpose(1,0,2).reshape(250,20,20,2))
    roots=np.array(roots);rechecks=[]
    # Retry missing endpoint roots from the saved samples.
    from refit import refit
    for rep in range(3):
        for idx in range(400):
            i,j=divmod(idx,20)
            if np.isfinite(roots[rep,-1,i,j]).all():continue
            d=H/'raw'/f'rep{rep+1:02d}'/f'window{idx:03d}';z=np.load(d/'TRAJECTORY.npz')
            qs=[f[4:,:2]-z['center'] for f in z['frames']] if P['system']=='WQ' else [f[4:,2:4] for f in z['frames']]
            beta=1 if P['system']=='WQ' else 1/KT;limit=1000 if P['system']=='WQ' else 300
            root,info=refit(z['k_used'],qs,beta,z['k_used'][-1],limit)
            rechecks.append(dict(rep=rep+1,window=idx,root=None if root is None else root.tolist(),diagnostics=info))
            if root is not None:roots[rep,-1,i,j]=root
    dump(H/'ENDPOINT_NUMERICAL_RECHECKS.json',{'reference_used':False,'raw_files_unchanged':True,'same_estimating_equations':True,'rechecks':rechecks})
    axis=np.linspace(-3,3,201) if P['system']=='WQ' else -np.pi+(np.arange(200)+.5)*2*np.pi/200
    valid=np.isfinite(roots).all(axis=(2,3,4));f=np.full((3,250,len(axis),len(axis)),np.nan)
    for rep in range(3):
        for j in np.flatnonzero(valid[rep]):f[rep,j]=reconstruct(roots[rep,j],axis)
    np.savez_compressed(H/'RECONSTRUCTION.npz',axis=axis,roots=roots,fes=f,valid=valid,ps_per_window=np.arange(1,251)*2)
    dump(H/'RECONSTRUCTION_FROZEN.json',{'reference_used':False,'sha256':sha(H/'RECONSTRUCTION.npz'),'valid_endpoint':valid[:,-1].tolist(),'endpoint_rechecks':len(rechecks),'files_verified':verified})
    if P['system']=='WQ':
        x,y=np.meshgrid(axis,axis,indexing='ij');ref=1.34549*x**4+1.90211*x**3*y+3.92705*x*x*y*y-6.44246*x*x-1.90211*x*y**3+5.58721*x*y+1.33481*x+1.34549*y**4-5.55754*y*y+.904586*y+19;ref-=ref.min();scale=1;mask=ref<10;desc='reference <10 kBT'
    else:
        a=np.load(H/'reference/reference.npz');assert np.allclose(axis,a['phi']) and np.allclose(axis,a['psi']);ref=a['opes_consensus'];ref=ref-ref.min();scale=KT;mask=ref<60;desc='reference <60 kJ/mol'
    err=np.std((f-ref).reshape(3,250,-1),axis=-1)/scale;low=np.std((f-ref)[:,:,mask],axis=-1)/scale
    np.savez_compressed(H/'ANALYSIS.npz',axis=axis,fes_kbt=f/scale,reference_kbt=ref/scale,roots=roots,rmse_kbt=err,region_rmse_kbt=low,mask=mask,total_md_ns=np.arange(1,251)*.8)
    result={'status':'COMPLETE_FIXED_BUDGET','convergence_assessed':False,'total_md_ns':600,'ps_per_window':500,'windows':400,'replicates':3,'valid_endpoint':valid[:,-1].tolist(),'endpoint_rmse_kbt':[float(x) if np.isfinite(x) else None for x in err[:,-1]],'region':desc,'region_endpoint_rmse_kbt':[float(x) if np.isfinite(x) else None for x in low[:,-1]],'missing_prefixes_per_rep':(~valid).sum(axis=1).tolist(),'files_verified':verified};dump(H/'RESULTS.json',result)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,3,figsize=(13,12));vmax=30 if P['system']=='WQ' else 30
    for r in range(3):
        aligned=f[r,-1]/scale;aligned=aligned-np.nanmean(aligned-ref/scale)
        for col,z,label in [(0,ref/scale,'Reference'),(1,aligned,'PBTS'),(2,aligned-ref/scale,'Difference')]:
            ax=axs[r,col];p=ax.pcolormesh(axis,axis,z.T,shading='auto',cmap='coolwarm' if col==2 else 'viridis',**({'vmin':-2,'vmax':2} if col==2 else {'vmin':0,'vmax':vmax}));fig.colorbar(p,ax=ax,label='kBT');ax.set_title(f'Replicate {r+1}: {label}');ax.set_xlabel('x' if P['system']=='WQ' else 'phi (rad)');ax.set_ylabel('y' if P['system']=='WQ' else 'psi (rad)')
    fig.suptitle(P['system']+' 2D: 20x20 windows, 500 ps/window');fig.tight_layout();fig.savefig(H/'fes_2d.png',dpi=160);fig.savefig(H/'fes_2d.pdf');plt.close(fig)
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
