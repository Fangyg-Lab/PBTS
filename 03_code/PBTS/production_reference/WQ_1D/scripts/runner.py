from pathlib import Path
import sys,os,json,time,traceback
import numpy as np
from model import md,C1,SEEDS,E0,sha
from estimators import estimate
from controller import next_k
H=Path(__file__).resolve().parents[1]
def dump(p,v):
    from model import clean
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(clean(v),indent=2));tmp.replace(p)
def run(task,rounds=500,smoke=False):
    for n,h in json.loads((H/'INPUTS_SHA256.json').read_text()).items():assert sha(H/n)==h
    i=task-1;r=i//28+1;w=i%28;c=C1[w]
    d=H/('smoke' if smoke else 'raw')/f'rep{r:02d}'/f'w{w+1:02d}'
    if (d/'RESULT.json').exists() and json.loads((d/'RESULT.json').read_text())['status']=='COMPLETE_FIXED_BUDGET':return
    d.mkdir(parents=True,exist_ok=False)
    state=np.load(H/'inputs/INITIALS.npz')['states'][r-1,w].copy();initialstate=state.copy();k=np.zeros(1);ini=None;ks=[];qs=[];roots=[];frames=[];base=SEEDS[r-1]+100000+w*1009
    m=dict(rep=r,window=w+1,initial=initialstate,seed=base,status='RUNNING',history=[],reference_accessed=False,job=os.getenv('JOB_ID'),host=os.uname().nodename)
    start=time.monotonic()
    try:
        for j in range(rounds):
            raw,_,_=md(state[:2],state[2:],[c,0],k,1,base+1000003*j)
            assert np.array_equal(raw[0],state);frames.append(raw);state=raw[-1].copy();qs.append(raw[4:20,:1]-c);ks.append(k.copy())
            root,fit,ini=estimate(np.array(ks),qs,k,ini)
            nk,update=next_k(k,root,fit,np.concatenate(qs),12/E0,999)
            roots.append(np.full(1,np.nan) if root is None else root)
            m['history'].append(dict(round=j+1,k_used=k,root=root,next_k=nk,fit=fit,update=update));k=nk
            m['ps_per_window']=2*(j+1)
            if (j+1)%10==0 or j+1==rounds:
                dump(d/'RESULT.json',m);np.savez_compressed(d/'TRAJECTORY.npz',frames=frames,k_used=np.array(ks)[:,0],roots=np.array(roots)[:,0],center=c)
        m.update(status='COMPLETE_FIXED_BUDGET',seconds=time.monotonic()-start);dump(d/'RESULT.json',m)
    except Exception:m.update(status='FAILED',error=traceback.format_exc());dump(d/'RESULT.json',m);raise
if __name__=='__main__':
    if sys.argv[1]=='smoke':
        for t in [1,14,28,70]:run(t,10,True)
        dump(H/'SELFTEST.json',{'status':'PASS','smoke_new_md_ns':.08})
    else:
        assert json.loads((H/'SELFTEST.json').read_text())['status']=='PASS'
        run(int(sys.argv[1]))
