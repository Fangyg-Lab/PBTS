from pathlib import Path
import json,hashlib,os,sys,time,traceback,resource
import numpy as np
import engine as e
import estimator as s
H=Path(__file__).resolve().parents[1];P=json.loads((H/'protocol.json').read_text());C=np.linspace(-np.pi,np.pi,26)[:-1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):
    def clean(x):
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [clean(v) for v in x]
        if isinstance(x,np.ndarray):return clean(x.tolist())
        if isinstance(x,np.generic):return clean(x.item())
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(clean(v),indent=2,allow_nan=False)+'\n');tmp.replace(p)
def verify():
    for k,v in json.loads((H/'FROZEN.json').read_text()).items():
        if not k.startswith('baseline/'):assert sha(H/k)==v,k
def choose(method,q,k,root,fit,n):
    from controller import next_k
    if root is not None and fit.get('residual',float('inf'))>1e-7:root=None
    nk,detail=next_k(k,root,fit,np.asarray(q)[:,None],12.,290.)
    return float(nk[0]),detail

def completed(p):
    try:
        a=e.read_colvar(p/'COLVAR');return len(a['time'])==21 and abs(a['time'][-1]-a['time'][0]-2)<1e-7 and (p/'md.cpt').exists() and (p/'md.gro').exists() and 'Finished mdrun' in (p/'md.log').read_text()
    except Exception:return False
def run(task,limit=100):
    verify();i=task-1;method='mbar_eta05';assert 0<=i<125;r=i//25+1;w=i%25+1
    d=H/'raw'/method/f'rep{r:02d}'/f'w{w:02d}';d.mkdir(parents=True,exist_ok=True);mp=d/'result.json';seed=P['seeds'][r-1]+w*1009
    source=H/'initial'/f'w{w:02d}.gro';paired=json.loads((H.parent/'PAIRING.json').read_text());assert paired['seeds'][r-1]+w*1009==seed and paired['initial_sha256'][f'w{w:02d}.gro']==sha(source)
    m=json.loads(mp.read_text()) if mp.exists() else dict(method=method,rep=r,window=w,seed=seed,initial_sha256=sha(source),history=[],stages=[],reference_accessed=False)
    if len(m['history'])>=limit:print('ALREADY_DONE',task,flush=True);return
    m.update(status='RUNNING',job=os.getenv('JOB_ID'),host=os.getenv('HOSTNAME'),eta=.5);dump(mp,m)
    stages=[];frames=[];k=0.;oldn=len(m['history']);maxerr=m.get('max_continuity_error_rad',0.);start=time.monotonic()
    try:
        for n in range(1,limit+1):
            p=d/f'round{n:03d}';effseed=seed+1000003*(n-1)
            if n<=oldn:
                assert completed(p);a=e.read_colvar(p/'COLVAR');stage=m['stages'][n-1];assert abs(stage['k']-k)<1e-9
            else:
                if p.exists():
                    if completed(p):
                        a=e.read_colvar(p/'COLVAR');assert np.max(abs(a['pot.bias']+k*a['q']))<1e-6;stage=dict(ps=2,steps=1000,seed=effseed,continuation=n>1,source=str(source),recovered_complete_orphan=True)
                    else:
                        renamed=d/f'interrupted_round{n:03d}_{int(time.time())}';assert H in p.resolve().parents;p.rename(renamed);m.setdefault('interrupted',[]).append(str(renamed.relative_to(H)));stage,a,_=e.simulate(p,source,C[w-1],'pbts',k,effseed,2,n>1)
                else:stage,a,_=e.simulate(p,source,C[w-1],'pbts',k,effseed,2,n>1)
                stage.update(k=k,round=n,burn_ps=.4);m['stages'].append(stage)
            frame=np.column_stack([a[x] for x in ['phi','psi','q','omega1','omega2']]);assert frame.shape==(21,5)
            if frames:
                err=float(np.max(abs(e.wrap(frame[0]-frames[-1][-1]))));assert err<1e-5;maxerr=max(maxerr,err)
            frames.append(frame);local=a['time']-a['time'][0];q=a['q'][local>=.4-1e-7];assert len(q)==17;stages.append((k,q))
            if n>oldn:
                t=time.monotonic();root,fit=s.estimate(stages);nk,update=choose(method,q,k,root,fit,n);m['history'].append(dict(round=n,k_used=k,root=root,next_k=nk,fit=fit,update=update,estimation_seconds=time.monotonic()-t))
            k=m['history'][n-1]['next_k'];source=p/'md.gro';m.update(ps_per_window=n*2,max_continuity_error_rad=maxerr);dump(mp,m)
        np.savez_compressed(d/'trajectory.npz',frames=np.array(frames))
        m.update(status='COMPLETE_FIXED_BUDGET' if limit==100 else 'PILOT_PREFIX_COMPLETE',total_md_ns=limit*.002,invocation_seconds=time.monotonic()-start);dump(mp,m)
        print(json.dumps({'task':task,'method':method,'rep':r,'window':w,'ps':limit*2,'status':m['status']}),flush=True)
    except Exception:
        m.update(status='FAILED',error=traceback.format_exc());dump(mp,m);raise
if __name__=='__main__':
    if sys.argv[1]=='smoke':
        # Smoke has a separate output root; the same frozen code and inputs are used.
        for t in [1,7,22,25]:run(t,10)
        dump(H/'SELFTEST.json',{'status':'PASS','smoke_new_md_ns':.08,'note':'These four production prefixes are continued, not discarded.'})
    else:
        assert json.loads((H/'SELFTEST.json').read_text())['status']=='PASS'
        run(int(sys.argv[1]),100)
