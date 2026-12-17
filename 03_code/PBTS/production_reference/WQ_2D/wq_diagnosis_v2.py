from pathlib import Path
import os,sys,json,time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import least_squares
H=Path(__file__).resolve().parents[1];D=Path(__file__).resolve().parent;S=H/'WQ_2D_source'
sys.path.insert(0,str(S/'scripts'))
import runner as R
from global_mbar import solve
from controller import next_k
CAP=12/R.KT
rows=json.loads((H/'followup_20261004/reports/WQ_2D_WINDOW_AUDIT.json').read_text())
pilot=json.loads((H/'followup_20261004/reports/LOGMASS_PILOT.json').read_text())
targets=[(a['rep'],a['window']) for a in pilot]

def potential(q):
    x,y=np.asarray(q).T
    return 1.34549*x**4+1.90211*x**3*y+3.92705*x*x*y*y-6.44246*x*x-1.90211*x*y**3+5.58721*x*y+1.33481*x+1.34549*y**4-5.55754*y*y+.904586*y+19

def log_equations(q,den):
    sides=q>=0
    def calc(k,jac=False):
        z=q@k-den;value=[];matrix=[]
        for a in range(2):
            mask=sides[:,a];lp=logsumexp(z[mask]);ln=logsumexp(z[~mask])
            value.append(lp-ln)
            matrix.append(np.exp(z[mask]-lp)@q[mask]-np.exp(z[~mask]-ln)@q[~mask])
        return np.array(matrix) if jac else np.array(value)
    return calc

def root(q,den,k):
    fun=log_equations(q,den)
    fit=least_squares(fun,np.clip(k,-999.98,999.98),jac=lambda k:fun(k,True),bounds=(-1000,1000),xtol=1e-11,ftol=1e-11,gtol=1e-11,max_nfev=150)
    z=q@fit.x-den;wt=np.exp(z-logsumexp(z));sgn=np.where(q>=0,1.,-1.);m=wt@sgn
    J=(sgn*wt[:,None]).T@q-np.outer(m,wt@q);sv=np.linalg.svd(J,compute_uv=False)
    ok=np.max(abs(m))<1e-7 and sv[-1]>1e-10 and np.max(abs(fit.x))<999.99
    return fit.x if ok else None,dict(root_residual=np.max(abs(m)),ess=1/(wt@wt),svmin=sv[-1],cond_J=sv[0]/max(sv[-1],1e-30),candidate=fit.x),fun

def equilibrium(c,n=160):
    # Validate the roots by deterministic integration after sampling.
    axis=(np.arange(n)+.5)*1.2/n-.6
    x,y=np.meshgrid(axis,axis,indexing='ij');q=np.column_stack([x.ravel(),y.ravel()])
    den=potential(q+c)+2000*np.maximum(abs(q)-.155,0).__pow__(2).sum(axis=1)
    fun=log_equations(q,den)
    fit=least_squares(fun,np.zeros(2),jac=lambda k:fun(k,True),xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=200)
    return fit.x,float(np.max(abs(fun(fit.x))))

def diagnose():
    output=[];stuck=0;stuck_bad=0;single_recent_bad=0;valid_bad=0
    for row in rows:
        r,w=row['rep'],row['window'];p=S/'raw'/f'rep{r:02d}'/f'window{w:03d}'
        z=np.load(p/'TRAJECTORY.npz');q=(z['frames'][:,4:,:2]-z['center']).reshape(-1,2);ks=z['k_used'];meta=json.loads((p/'RESULT.json').read_text())
        suffix=1
        while suffix<len(ks) and np.array_equal(ks[-suffix-1],ks[-1]):suffix+=1
        bad=not row['valid_endpoint'];recent=q[-170:];onesided=~((recent<0).any(axis=0)&(recent>=0).any(axis=0))
        if suffix>=50:stuck+=1;stuck_bad+=int(bad)
        if onesided.any():single_recent_bad+=int(bad)
        a=dict(rep=r,window=w,valid=not bad,center=z['center'],K=ks[-1],constant_K_suffix_ps=suffix*2,recent20ps_one_sided=onesided,cumulative_positive_fraction=(q>=0).mean(axis=0),recent_positive_fraction=(recent>=0).mean(axis=0))
        if (r,w) in targets:
            eq,res=equilibrium(z['center']);eq2,res2=equilibrium(z['center'],240)
            a.update(equilibrium_root=eq2,quadrature_root_difference=np.max(abs(eq-eq2)),quadrature_residual=res2,applied_K_error=ks[-1]-eq2)
        output.append(a)
    R.dump(D/'STATIC_DIAGNOSIS.json',dict(rows=output,summary=dict(windows=len(rows),invalid=347,constant_K_at_least100ps=stuck,invalid_constant_K_at_least100ps=stuck_bad,invalid_recent20ps_one_sided=single_recent_bad),targets=targets))
    print(json.dumps(dict(stuck=stuck,stuck_bad=stuck_bad,single_recent_bad=single_recent_bad)),flush=True)

def run(task):
    method=['logroot_only','bounded_mbar'][task//len(targets)];r,w=targets[task%len(targets)]
    out=D/'pilot_v2'/method/f'rep{r:02d}_w{w:03d}';out.mkdir(parents=True,exist_ok=False)
    old=json.loads((S/'raw'/f'rep{r:02d}'/f'window{w:03d}'/'RESULT.json').read_text())
    source=np.array(old['initial']);c=np.array(old['center']);base=old['seed'];k=np.zeros(2)
    ks=[];qs=[];frames=[];hist=[];fprev={};start=time.monotonic()
    for j in range(250):
        frame,q,source=R.md_wq(source,c,k,base+1000003*j);frames.append(frame);qs.append(q);ks.append(k.copy());allq=np.concatenate(qs)
        mbar_solution=None;rt=None;fun=None;diag={}
        sides=((allq<0).any(axis=0)&(allq>=0).any(axis=0))
        if not sides.all():
            diag={'reason':'one_sided'};nk,mode=next_k(k,None,diag,allq,CAP,999)
        else:
            try:
                states,counts=np.unique(ks,axis=0,return_counts=True);counts=counts*17
                # A new state must be initialized in the SAME free-energy gauge.
                # Zero can be hundreds of units from the neighboring old state.
                if fprev:
                    prevstates=np.array(list(fprev));prevf=np.array(list(fprev.values()))
                    ini=np.array([fprev.get(tuple(v),prevf[np.argmin(np.sum((prevstates-v)**2,axis=1))]) for v in states])
                else:ini=None
                norm_fallback=False
                try:mbar_solution=solve(-states@allq.T,counts,initial=ini)
                except (RuntimeError,ValueError,np.linalg.LinAlgError):
                    mbar_solution=solve(-states@allq.T,counts,initial=None);norm_fallback=True
                fprev={tuple(v):float(f) for v,f in zip(states,mbar_solution['f'])}
                rt,diag,fun=root(allq,mbar_solution['den'],k)
                diag['mbar_residual']=mbar_solution['residual']
                diag['normalization_initialization_retry']=norm_fallback
                if method=='logroot_only':nk,mode=next_k(k,rt,diag,allq,CAP,999)
                else:
                    # MBAR-guided local minimization, not a requirement for a global valid root.
                    # eta remains 0.5; the same original physical K step cap applies.
                    lo=np.maximum(k-2*CAP,-999);hi=np.minimum(k+2*CAP,999)
                    fit=least_squares(fun,np.clip(k,lo+1e-9,hi-1e-9),jac=lambda v:fun(v,True),bounds=(lo,hi),max_nfev=100,ftol=1e-10,xtol=1e-10,gtol=1e-10)
                    nk=k+.5*(fit.x-k);mode={'mode':'bounded_mbar_logbalance','newton_K_update':False}
                    diag['local_log_residual']=np.max(abs(fun(fit.x)))
            except Exception as e:
                diag={'reason':str(e)};nk=k.copy();mode={'mode':'hold_solver_failure','newton_K_update':False}
        hist.append(dict(round=j+1,k_used=k,root=rt,fit=diag,next_k=nk,response=mode));k=nk
        if (j+1)%25==0:print(method,r,w,j+1,flush=True)
    R.dump(out/'RESULT.json',dict(method=method,rep=r,window=w,center=c,seed=base,history=hist,reference_used=False,status='COMPLETE_FIXED_BUDGET',ps_per_window=500,seconds=time.monotonic()-start))
    np.savez_compressed(out/'TRAJECTORY.npz',frames=frames,k_used=ks,center=c)
    print('DONE',method,r,w,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='diagnose':diagnose()
    else:run(int(sys.argv[1])-1)
