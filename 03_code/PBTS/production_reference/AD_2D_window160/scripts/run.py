from pathlib import Path
import os,sys,json,time,socket,traceback,subprocess
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import least_squares
H=Path(__file__).resolve().parents[1]
BASE=Path(os.environ.get("PBTS_AD_2D", H.parent / "AD_2D"))
sys.path.insert(0,str(BASE/'scripts'))
import runner as R
from mbar_qr import solve
OLD=BASE/'raw/rep02/window160';OUT=H/'raw/rep02/window160'

def fit_and_update(ks,qs,k):
    q=np.concatenate(qs);h=np.where(q>=0,1.,-1.)
    states,counts=np.unique(ks,axis=0,return_counts=True)
    mbar_solution=solve(-states@q.T/R.KT,counts*17);den=mbar_solution['den']
    if not np.all((q<0).any(0)&(q>=0).any(0)):
        nk,response=R.update(q,k,None,{'reason':'one_sided'})
        return None,{'reason':'one_sided'},nk,response
    def logfun(k,jac=False):
        z=q@k/R.KT-den;val=[];rows=[]
        for a in range(2):
            mask=q[:,a]>=0;lp=logsumexp(z[mask]);ln=logsumexp(z[~mask]);val.append(lp-ln)
            rows.append((np.exp(z[mask]-lp)@q[mask]-np.exp(z[~mask]-ln)@q[~mask])/R.KT)
        return np.array(rows) if jac else np.array(val)
    fit=least_squares(logfun,np.clip(k,-299.99,299.99),jac=lambda v:logfun(v,True),bounds=(-300,300),max_nfev=300,ftol=1e-11,xtol=1e-11,gtol=1e-11)
    w=np.exp(q@fit.x/R.KT-den-logsumexp(q@fit.x/R.KT-den));m=w@h
    J=((h*w[:,None]).T@q-np.outer(m,w@q))/R.KT;sv=np.linalg.svd(J,compute_uv=False)
    valid=max(abs(m))<1e-7 and sv[-1]>1e-10 and max(abs(fit.x))<299.99
    root=fit.x if valid else None
    diag=dict(root_residual=max(abs(m)),mbar_residual=mbar_solution['residual'],ess=1/(w@w),svmin=sv[-1],cond_J=sv[0]/max(sv[-1],1e-30),candidate=fit.x,
              quadrant_counts=[int(np.sum((h[:,0]==a)&(h[:,1]==b))) for a,b in [(-1,-1),(-1,1),(1,-1),(1,1)]])
    if root is not None:nk,response=R.update(q,k,root,diag)
    else:
        lo=np.maximum(k-24.,-290.);hi=np.minimum(k+24.,290.)
        local=least_squares(logfun,np.clip(k,lo+1e-9,hi-1e-9),jac=lambda v:logfun(v,True),bounds=(lo,hi),max_nfev=100,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        nk=k+.5*(local.x-k)
        assert np.max(abs(nk-k))<=12+1e-8 and np.max(abs(nk))<=290+1e-8
        response=dict(mode='bounded_MBAR_recovery',eta=.5,physical_step_limit=12.,local_log_residual=max(abs(logfun(local.x))),newton_K_update=False)
    return root,diag,nk,response

def checkpoint(m,frames,ks,roots,c):
    R.dump(OUT/'RESULT.json',m)
    p=OUT/'TRAJECTORY.tmp.npz';np.savez_compressed(p,frames=np.array(frames),k_used=np.array(ks),roots=np.array(roots),center=c,frame_ps=np.arange(21)*.1)
    p.replace(OUT/'TRAJECTORY.npz')

def run():
    R.verify();OUT.mkdir(parents=True,exist_ok=False)
    c=np.array([R.C[8],R.C[0]]);base=202610141+160*1009
    source=BASE/'initial/w160.gro'
    frames=[];ks=[];roots=[];qs=[];k=np.zeros(2)
    m=dict(system='AD',rep=2,window=160,center=c,seed=base,status='RUNNING',host=socket.gethostname(),job_id=os.getenv('JOB_ID'),history=[],target_ps=500,segment_ps=2,eta=.5,reference_accessed=False,initial_K=k,initial_source=str(source),initial_sha256=R.sha(source),controller='Bounded cumulative-MBAR updates from a fresh initial state for 500 ps',original_run_preserved=True,selection='Same predefined seed as the previous restart')
    start=time.monotonic()
    try:
        for j in range(250):
            f,q,source=R.md_ala(OUT/f'round{j+1:03d}',source,c,k,base+1000003*j,j>0)
            if frames:assert np.max(abs(R.wrap(f[0]-frames[-1][-1])))<1e-5
            frames.append(f);qs.append(q);ks.append(k.copy());root,diag,nk,response=fit_and_update(ks,qs,k)
            roots.append(np.full(2,np.nan) if root is None else root)
            m['history'].append(dict(round=j+1,k_used=k,root=root,fit=diag,next_k=nk,response=response));k=nk
            m.update(ps_per_window=2*(j+1),final_root=root)
            checkpoint(m,frames,ks,roots,c)
            if (j+1)%25==0:print(json.dumps(R.clean(dict(round=j+1,valid=root is not None,root=root))),flush=True)
        m.update(status='COMPLETE_FIXED_BUDGET',elapsed_seconds=time.monotonic()-start,valid_final_root=bool(np.isfinite(roots[-1]).all()),total_window_md_ns=.5)
        checkpoint(m,frames,ks,roots,c)
        R.dump(OUT/'SHA256.json',{n:R.sha(OUT/n) for n in ['RESULT.json','TRAJECTORY.npz']})
        print('COMPLETE',m['valid_final_root'],flush=True)
    except Exception:
        m.update(status='FAILED',error=traceback.format_exc());R.dump(OUT/'RESULT.json',m);raise
if __name__=='__main__':run()
