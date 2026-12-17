from pathlib import Path
import json,hashlib,shutil
import numpy as np
D=Path(__file__).resolve().parent;H=D.parent;S=H/'WQ_2D_source';OLD=H/'diagnosis_20261005'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
assert not (D/'PREPARED.json').exists(), 'Already prepared; do not repeat'
for f,h in json.loads((S/'INPUTS_SHA256.json').read_text()).items():assert sha(S/f)==h,f
runtime=D/'frozen_runtime';runtime.mkdir(exist_ok=False)
for name in ['scripts','inputs']:
    shutil.copytree(S/name,runtime/name,ignore=shutil.ignore_patterns('__pycache__'))
for name in ['engine.so','engine.cpp','protocol.json','INPUTS_SHA256.json']:shutil.copy2(S/name,runtime/name)
shutil.copy2(OLD/'wq_diagnosis_v2.py',D/'wq_diagnosis_v2.py')
runtimehash={str(p.relative_to(D)):sha(p) for p in runtime.rglob('*') if p.is_file()}
runtimehash['wq_diagnosis_v2.py']=sha(D/'wq_diagnosis_v2.py')
dump(D/'RUNTIME_SHA256.json',runtimehash)
for folder in ['inputs','raw','reports','data','figures','logs','initial_records']:(D/folder).mkdir(exist_ok=True)
shutil.copy2(S/'inputs/OPERATORS.npz',D/'inputs/OPERATORS.npz')
sources=[];todo=[]
for rep in range(1,4):
    for w in range(400):
        original=S/'raw'/f'rep{rep:02d}'/f'window{w:03d}'/'RESULT.json';m=json.loads(original.read_text())
        dump(D/'initial_records'/f'rep{rep:02d}_w{w:03d}.json',dict(initial=m['initial'],seed=m['seed'],center=m['center']))
        prior=OLD/'pilot_v2/bounded_mbar'/f'rep{rep:02d}_w{w:03d}'
        row=dict(rep=rep,window=w,original=str(original),seed=m['seed'])
        if (prior/'RESULT.json').exists():
            a=json.loads((prior/'RESULT.json').read_text());z=np.load(prior/'TRAJECTORY.npz');f=z['frames']
            assert a['method']=='bounded_mbar' and a['status']=='COMPLETE_FIXED_BUDGET' and a['ps_per_window']==500 and len(a['history'])==250
            assert a['seed']==m['seed'] and np.array_equal(f[0,0],m['initial'])
            assert f.shape==(250,21,4) and np.isfinite(f).all() and np.max(abs(f[1:,0]-f[:-1,-1]))<1e-12
            assert np.array_equal(z['k_used'][0],np.zeros(2)) and np.array_equal(z['center'],m['center'])
            row.update(reused=True,directory=str(prior),sha256={n:sha(prior/n) for n in ['RESULT.json','TRAJECTORY.npz']})
        else:
            row.update(reused=False,directory=str(D/'pilot_v2/bounded_mbar'/f'rep{rep:02d}_w{w:03d}'));todo.append(row)
        sources.append(row)
assert len(sources)==1200 and len(todo)==850,(len(sources),len(todo))
dump(D/'SOURCES.json',sources);dump(D/'TASKS.json',todo)
p=json.loads((S/'protocol.json').read_text());p.update(controller='Bounded cumulative-MBAR log-population-balance update with eta=0.5. Explore the unsampled side for one-sided samples.',new_production_ns=len(todo)*.5,reused_trajectories=350,uniform_controller=True)
dump(D/'protocol.json',p)
dump(D/'PREPARED.json',dict(total=1200,reused=350,new=850,new_md_ns=425,total_md_ns=600,algorithm_sha256=sha(D/'wq_diagnosis_v2.py'),original_unchanged=True))
print((D/'PREPARED.json').read_text(),flush=True)
