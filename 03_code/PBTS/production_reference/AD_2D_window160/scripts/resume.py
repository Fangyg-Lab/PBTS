import run as M
from pathlib import Path
import os,json,time,numpy as np,traceback
R=M.R;OUT=M.OUT
m=json.loads((OUT/'RESULT.json').read_text());z=np.load(OUT/'TRAJECTORY.npz')
assert m['status']=='FAILED' and m['ps_per_window']==428
(OUT/'RESULT_before_QR_resume.json').write_text(json.dumps(m,indent=2))
frames=list(z['frames']);ks=list(z['k_used']);roots=list(z['roots']);qs=[f[4:,2:4] for f in frames];c=z['center'];k=np.array(m['history'][-1]['next_k']);base=m['seed']
assert len(frames)==214
source=OUT/f'round{len(frames):03d}/md.gro'
m.pop('error',None);m.update(status='RUNNING',resume_job=os.getenv('JOB_ID'),linear_solver='Column-pivoted QR (gelsy) after SVD failure')
try:
    for j in range(len(frames),250):
        d=OUT/f'round{j+1:03d}'
        if d.exists():
            assert j==214 and (d/'md.gro').exists() and (d/'md.cpt').exists()
            fields=(d/'COLVAR').read_text().splitlines()[0].replace('#! FIELDS','').split();a=dict(zip(fields,np.loadtxt(d/'COLVAR',comments='#!').T))
            assert len(a['time'])==21 and abs(a['time'][-1]-a['time'][0]-2)<1e-6
            f=np.column_stack([a[n] for n in ['phi','psi','qp','qs','omega1','omega2']]);q=f[4:,2:4];source=d/'md.gro'
            assert np.max(abs(a['pot.bias']+f[:,2:4]@k))<1e-6
        else:f,q,source=R.md_ala(d,source,c,k,base+1000003*j,True)
        assert np.max(abs(R.wrap(f[0]-frames[-1][-1])))<1e-5
        frames.append(f);qs.append(q);ks.append(k.copy());root,diag,nk,response=M.fit_and_update(ks,qs,k)
        roots.append(np.full(2,np.nan) if root is None else root)
        m['history'].append(dict(round=j+1,k_used=k,root=root,fit=diag,next_k=nk,response=response));k=nk
        m.update(ps_per_window=2*(j+1),final_root=root)
        M.checkpoint(m,frames,ks,roots,c)
        if (j+1)%10==0:print(j+1,root,flush=True)
    m.update(status='COMPLETE_FIXED_BUDGET',valid_final_root=bool(np.isfinite(roots[-1]).all()),total_window_md_ns=.5)
    M.checkpoint(m,frames,ks,roots,c)
    R.dump(OUT/'SHA256.json',{n:R.sha(OUT/n) for n in ['RESULT.json','TRAJECTORY.npz']})
    print('COMPLETE',m['valid_final_root'],flush=True)
except Exception:
    m.update(status='FAILED',error=traceback.format_exc());R.dump(OUT/'RESULT.json',m);raise
