from pathlib import Path
import ctypes,json,hashlib,os
import numpy as np
H=Path(__file__).resolve().parents[1]
E0=.00831446261815324*300
C1=np.r_[-3.02,-2.96,np.linspace(-2.85,2.85,24),2.96,3.02]
C2=np.linspace(-3,3,20)
SEEDS=[150914101,150914203,150914307]
def potential(x,y):
    return 1.34549*x**4+1.90211*x**3*y+3.92705*x*x*y*y-6.44246*x*x-1.90211*x*y**3+5.58721*x*y+1.33481*x+1.34549*y**4-5.55754*y*y+.904586*y+19
def gradient(x,y):
    return np.array([4*1.34549*x**3+3*1.90211*x*x*y+2*3.92705*x*y*y-2*6.44246*x-1.90211*y**3+5.58721*y+1.33481,
                     1.90211*x**3+2*3.92705*x*x*y-3*1.90211*x*y*y+5.58721*x+4*1.34549*y**3-2*5.55754*y+.904586])
def clean(v):
    if isinstance(v,dict):return {str(k):clean(a) for k,a in v.items()}
    if isinstance(v,(tuple,list,np.ndarray)):return [clean(a) for a in v]
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v
def dump(p,v):p.write_text(json.dumps(clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
LIB=None
if os.name!='nt':
    LIB=ctypes.CDLL(str(H/'engine.so'))
    DP=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    LIB.simulate.argtypes=[DP,DP,DP,DP,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_uint64,DP]
    LIB.simulate.restype=ctypes.c_int
    LIB.evaluate_force.argtypes=[DP,DP,DP,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_int,DP]

def md(r,v,c,k,dim,seed,steps=1000,dt=.002,stride=50,model=0):
    r=np.array(r,dtype=float);v=np.array(v,dtype=float);c=np.array(c,dtype=float);k=np.array(k,dtype=float)
    h=.125 if dim==1 else .155;wall=200 if dim==1 else 2000
    out=np.empty((steps//stride+1,4))
    n=LIB.simulate(r,v,c,k,dim,h,wall,model,steps,dt,10.,stride,int(seed),out)
    if n!=len(out):raise RuntimeError('Incomplete or unstable integration')
    return out,r,v
