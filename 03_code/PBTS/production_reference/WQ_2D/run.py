from pathlib import Path
import sys,json,hashlib,os,traceback
D=Path(__file__).resolve().parent
for n,h in json.loads((D/'RUNTIME_SHA256.json').read_text()).items():assert hashlib.sha256((D/n).read_bytes()).hexdigest()==h,n
# Load the numerical routines used by the diagnostic.
sys.path.insert(0,str(D/'frozen_runtime/scripts'))
import runner,global_mbar,controller
import wq_diagnosis_v2 as M
assert runner.H==D/'frozen_runtime'
task=json.loads((D/'TASKS.json').read_text())[int(sys.argv[1])-1]
M.targets=[(task['rep'],task['window'])]
out=Path(task['directory']);state=D/'logs'/f'task{int(sys.argv[1]):04d}.json'
assert not out.exists(),'Existing trajectory directory; do not overwrite or duplicate'
runner.dump(state,dict(status='RUNNING',job=os.getenv('JOB_ID'),task=task))
try:
    M.run(1)
    runner.dump(state,dict(status='COMPLETE',job=os.getenv('JOB_ID'),task=task))
except Exception:
    runner.dump(state,dict(status='FAILED',job=os.getenv('JOB_ID'),task=task,error=traceback.format_exc()));raise
