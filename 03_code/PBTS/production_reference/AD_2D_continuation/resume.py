from pathlib import Path
import os,sys,json,time,subprocess,traceback,socket
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
D=Path(__file__).resolve().parent;S=D.parent/'AD_2D'
sys.path.insert(0,str(S/'scripts'))
import runner as R

def read_frames(p,c,k,seed):
    cols=(p/'COLVAR').read_text().splitlines()[0].replace('#! FIELDS','').split()
    a=dict(zip(cols,np.loadtxt(p/'COLVAR',comments='#!').T))
    assert len(a['time'])==21 and abs(a['time'][-1]-a['time'][0]-2)<1e-6
    q=np.column_stack([a['qp'],a['qs']]);assert np.max(abs(q-R.wrap(np.column_stack([a['phi'],a['psi']])-c)))<1e-8
    assert np.max(abs(a['pot.bias']+q@k))<1e-6
    return np.column_stack([a[n] for n in ['phi','psi','qp','qs','omega1','omega2']])

def load_prefix(p,c,base):
    try:m=json.loads((p/'RESULT.json').read_text())
    except Exception:m={}
    try:
        z=np.load(p/'TRAJECTORY.npz');frames=list(z['frames']);ks=list(z['k_used']);roots=list(z['roots'])
        assert len(frames)==len(ks)==len(roots) and len(frames)<=250
        assert np.isfinite(frames).all() and np.isfinite(ks).all()
        assert np.max(abs(z['center']-c))<1e-9
        if len(frames)>1:assert np.max(abs(R.wrap(np.array(frames)[1:,0]-np.array(frames)[:-1,-1])))<1e-5
    except Exception:frames=[];ks=[];roots=[]
    hist=m.get('history',[])
    # Recover valid rounds newer than the last compact checkpoint from full COLVAR files.
    for j in range(len(frames),min(len(hist),250)):
        try:
            k=np.array(hist[j]['k_used']);f=read_frames(p/f'round{j+1:03d}',c,k,base+1000003*j)
            if frames:assert np.max(abs(R.wrap(f[0]-frames[-1][-1])))<1e-5
            frames.append(f);ks.append(k);roots.append(np.full(2,np.nan) if hist[j]['root'] is None else np.array(hist[j]['root']))
        except Exception:break
    n=len(frames)
    if n<250:
        while n>0:
            q=p/f'round{n:03d}'
            if all((q/name).is_file() and (q/name).stat().st_size>0 for name in ['md.gro','md.cpt']):break
            n-=1
    frames=frames[:n];ks=ks[:n];roots=roots[:n]
    history=[];qs=[]
    for j in range(n):
        qs.append(frames[j][4:,2:4]);root=roots[j] if np.isfinite(roots[j]).all() else None
        if j<len(hist) and np.max(abs(np.array(hist[j]['k_used'])-ks[j]))<1e-8:
            old=hist[j];assert np.allclose(np.full(2,np.nan) if old['root'] is None else old['root'],roots[j],equal_nan=True)
            history.append(old)
        else:
            aq=np.concatenate(qs);reason='one_sided' if not np.all((aq<0).any(axis=0)&(aq>=0).any(axis=0)) else 'recovered_invalid_root'
            nk,response=R.update(aq,np.array(ks[j]),root,{'reason':reason})
            if j+1<n:assert np.max(abs(nk-ks[j+1]))<1e-7
            history.append(dict(round=j+1,seed=int((base+1000003*j)%2000000000),k_used=ks[j],root=root,next_k=nk,fit={'recovered_from_saved_trajectory':True,'original_fit_diagnostics_unavailable':True},response=response))
    return m,frames,ks,roots,history

def save_npz(d,frames,ks,roots,c):
    tmp=d/'TRAJECTORY.tmp.npz'
    np.savez_compressed(tmp,frames=np.array(frames),k_used=np.array(ks),roots=np.array(roots),center=c,frame_ps=np.arange(21)*.1)
    tmp.replace(d/'TRAJECTORY.npz')

def prepare():
    R.verify();(D/'logs').mkdir(exist_ok=True);(D/'raw').mkdir(exist_ok=True)
    tasks=[];sources=[]
    for rep in range(1,4):
        for idx in range(400):
            p=S/'raw'/f'rep{rep:02d}'/f'window{idx:03d}';c=np.array([R.C[idx//20],R.C[idx%20]]);base=R.P['seeds'][rep-1]+idx*1009
            try:
                m=json.loads((p/'RESULT.json').read_text())
                if m['status']=='COMPLETE_FIXED_BUDGET' and m['ps_per_window']==500:
                    z=np.load(p/'TRAJECTORY.npz');assert z['frames'].shape==(250,21,6) and np.isfinite(z['frames']).all()
                    sources.append(dict(rep=rep,window=idx,directory=str(p),mode='reuse_complete'));continue
            except Exception:pass
            m,f,k,rt,h=load_prefix(p,c,base);n=len(f);d=D/'raw'/f'rep{rep:02d}'/f'window{idx:03d}';d.mkdir(parents=True,exist_ok=False)
            init=S/'initial'/f'w{idx:03d}.gro';source=p/f'round{n:03d}'/'md.gro' if 0<n<250 else init
            mode='metadata_recovered_no_MD' if n==250 else ('resume' if n else 'start_original_initial')
            provenance={str(p/x):R.sha(p/x) for x in ['RESULT.json','TRAJECTORY.npz'] if (p/x).exists()}
            meta=dict(system='AD',rep=rep,window=idx,center=c,seed=base,status='COMPLETE_FIXED_BUDGET' if n==250 else 'PREPARED',reference_accessed=False,history=h,ps_per_window=2*n,final_root=h[-1]['root'] if h else None,initial={'path':str(init),'sha256':R.sha(init)},recovery=dict(mode=mode,original_directory=str(p),preserved_prefix_rounds=n,source=str(source),source_sha256=R.sha(source) if n<250 else None,checkpoint_sha256=R.sha(source.with_suffix('.cpt')) if 0<n<250 else None,provenance=provenance,original_files_unchanged=True))
            if n:save_npz(d,f,k,rt,c)
            if n==250:
                meta.update(total_md_ns=.5,valid_final_root=bool(np.isfinite(rt[-1]).all()),new_md_ns=0)
            R.dump(d/'RESULT.json',meta)
            if n==250:R.dump(d/'SHA256.json',{x:R.sha(d/x) for x in ['RESULT.json','TRAJECTORY.npz']})
            else:tasks.append(dict(task=len(tasks)+1,rep=rep,window=idx,start_round=n,new_ps=(250-n)*2,mode=mode))
            sources.append(dict(rep=rep,window=idx,directory=str(d),mode=mode))
    summary=dict(reused_complete=sum(x['mode']=='reuse_complete' for x in sources),recovered_complete=sum(x['mode']=='metadata_recovered_no_MD' for x in sources),resume_tasks=sum(x['mode']=='resume' for x in tasks),fresh_tasks=sum(x['mode']=='start_original_initial' for x in tasks),tasks=len(tasks),new_md_ns=sum(x['new_ps'] for x in tasks)/1000)
    R.dump(D/'TASKS.json',tasks);R.dump(D/'SOURCES.json',sources);R.dump(D/'PREPARE.json',summary)
    R.dump(D/'INPUTS_SHA256.json',{str(p):R.sha(p) for p in [Path(__file__),S/'protocol.json',S/'scripts/runner.py',S/'scripts/controller.py',S/'scripts/global_mbar.py']})
    print(json.dumps(summary),flush=True)

def timed_command(cmd,d,log):
    with (d/log).open('w') as f:
        subprocess.run(['bash','-c',R.ENV+' && '+cmd],cwd=d,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300)

def run(task,max_rounds=250):
    R.verify()
    for p,digest in json.loads((D/'INPUTS_SHA256.json').read_text()).items():assert R.sha(Path(p))==digest,p
    t=json.loads((D/'TASKS.json').read_text())[task-1];rep,idx=t['rep'],t['window'];d=D/'raw'/f'rep{rep:02d}'/f'window{idx:03d}'
    m=json.loads((d/'RESULT.json').read_text())
    if m['status']=='COMPLETE_FIXED_BUDGET':print('ALREADY_COMPLETE',rep,idx);return
    assert m['status']=='PREPARED','Interrupted recovery must be audited before another submission'
    n=t['start_round'];c=np.array(m['center']);base=m['seed'];source=Path(m['recovery']['source'])
    assert R.sha(source)==m['recovery']['source_sha256']
    if n:assert R.sha(source.with_suffix('.cpt'))==m['recovery']['checkpoint_sha256']
    if n:
        z=np.load(d/'TRAJECTORY.npz');frames=list(z['frames']);ks=list(z['k_used']);roots=list(z['roots']);qs=[f[4:,2:4] for f in frames]
        k=np.array(m['history'][-1]['next_k']);_,_,ini=R.estimate(ks,qs,np.array(ks[-1]))
    else:frames=[];ks=[];roots=[];qs=[];k=np.zeros(2);ini=None
    assert len(frames)==n;R.command=timed_command
    m.update(status='RUNNING',job_id=os.getenv('JOB_ID'),host=socket.gethostname());R.dump(d/'RESULT.json',m);start=time.monotonic()
    try:
        for j in range(n,max_rounds):
            frame,q,source=R.md_ala(d/f'round{j+1:03d}',source,c,k,base+1000003*j,j>0)
            if frames:assert np.max(abs(R.wrap(frame[0]-frames[-1][-1])))<1e-5
            frames.append(frame);qs.append(q);ks.append(k.copy());root,fit,ini=R.estimate(ks,qs,k,ini);nk,response=R.update(np.concatenate(qs),k,root,fit)
            roots.append(np.full(2,np.nan) if root is None else root)
            m['history'].append(dict(round=j+1,seed=int((base+1000003*j)%2000000000),k_used=k,root=root,next_k=nk,fit=fit,response=response))
            k=nk;m.update(ps_per_window=2*(j+1),final_root=root);R.dump(d/'RESULT.json',m)
            if (j+1)%5==0 or j+1==max_rounds:save_npz(d,frames,ks,roots,c)
        m.update(status='COMPLETE_FIXED_BUDGET',total_md_ns=.5,new_md_ns=(250-n)*.002,elapsed_seconds=time.monotonic()-start,valid_final_root=bool(np.isfinite(roots[-1]).all()));R.dump(d/'RESULT.json',m)
        R.dump(d/'SHA256.json',{p.relative_to(d).as_posix():R.sha(p) for p in d.rglob('*') if p.is_file() and not p.name.endswith('.tmp')})
        print(json.dumps(dict(rep=rep,window=idx,status=m['status'],reused_ps=n*2,new_ps=(250-n)*2,valid_root=m['valid_final_root'])),flush=True)
    except Exception:
        m.update(status='FAILED',error=traceback.format_exc());R.dump(d/'RESULT.json',m);raise

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:run(int(sys.argv[1]))
