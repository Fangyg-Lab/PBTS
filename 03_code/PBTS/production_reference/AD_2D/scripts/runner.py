from pathlib import Path
import os,sys,json,time,hashlib,subprocess,re,ctypes,traceback,socket
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import least_squares
from global_mbar import solve
H=Path(__file__).resolve().parents[1]
P=json.loads((H/'protocol.json').read_text());SYSTEM=P['system'];KT=.00831446261815324*300
BETA=1 if SYSTEM=='WQ' else 1/KT
C=np.linspace(-3,3,20) if SYSTEM=='WQ' else -np.pi+np.arange(20)*2*np.pi/20
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list,np.ndarray)):return [clean(x) for x in v]
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v
def dump(p,v):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(clean(v),indent=2,allow_nan=False));tmp.replace(p)
def wrap(q):return np.arctan2(np.sin(q),np.cos(q))
def estimate(ks,qs,start,initial=None):
    q=np.concatenate(qs);h=np.where(q>=0,1.,-1.);limit=1000 if SYSTEM=='WQ' else 300
    if not np.all((q<0).any(axis=0)&(q>=0).any(axis=0)):return None,{'reason':'one_sided'},None
    try:
        ini=np.r_[initial,initial[-1]] if initial is not None and len(initial)+1==len(ks) else None
        mbar_solution=solve(-BETA*np.array(ks)@q.T,[len(a) for a in qs],initial=ini);den=mbar_solution['den']
        def fun(k):
            z=BETA*q@k-den;w=np.exp(z-logsumexp(z));m=w@h
            j=BETA*((h*w[:,None]).T@q-np.outer(m,w@q));return m,j,w
        fit=least_squares(lambda k:fun(k)[0],np.clip(start,-limit+.01,limit-.01),jac=lambda k:fun(k)[1],bounds=(-limit,limit),xtol=1e-11,ftol=1e-11,gtol=1e-11,max_nfev=150)
        m,j,w=fun(fit.x);sv=np.linalg.svd(j,compute_uv=False)
        valid=np.max(abs(m))<1e-7 and sv[-1]>1e-10 and np.max(abs(fit.x))<limit-.01
        return fit.x if valid else None,{'root_residual':float(np.max(abs(m))),'mbar_residual':mbar_solution['residual'],'mbar_iterations':mbar_solution['iterations'],'cond_J':float(sv[0]/max(sv[-1],1e-30)),'ess':float(1/(w@w))},mbar_solution['f']
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as ex:return None,{'reason':str(ex)},None
def update(q,k,root,fit):
    from controller import next_k
    cap=12/KT if SYSTEM=='WQ' else 12.
    limit=999 if SYSTEM=='WQ' else 290.
    return next_k(k,root,fit,q,cap,limit)

ENV='source "${GMX_ENV:?Set GMX_ENV to the GROMACS environment script}" && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMPI_MCA_btl=self,vader UCX_TLS=sm && unset OMP_PROC_BIND OMP_PLACES && ulimit -c 0'
def command(cmd,d,log):
    with (d/log).open('w') as f:r=subprocess.run(['bash','-c',ENV+' && '+cmd],cwd=d,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError(str(d/log))
def plumed(c,k):
    return f'''MOLINFO STRUCTURE={H}/inputs/input.AD.pdb
phi: TORSION ATOMS=@phi-2
psi: TORSION ATOMS=@psi-2
omega1: TORSION ATOMS=2,5,7,9
omega2: TORSION ATOMS=9,15,17,19
qp: CUSTOM ARG=phi FUNC=atan2(sin(x-({c[0]:.14f})),cos(x-({c[0]:.14f}))) PERIODIC=NO
qs: CUSTOM ARG=psi FUNC=atan2(sin(x-({c[1]:.14f})),cos(x-({c[1]:.14f}))) PERIODIC=NO
tilt: COMBINE ARG=qp,qs COEFFICIENTS={-k[0]:.14f},{-k[1]:.14f} PERIODIC=NO
pot: BIASVALUE ARG=tilt
lw: LOWER_WALLS ARG=qp,qs AT=-0.13,-0.13 KAPPA=1200,1200 EXP=2,2
uw: UPPER_WALLS ARG=qp,qs AT=0.13,0.13 KAPPA=1200,1200 EXP=2,2
PRINT ARG=phi,psi,qp,qs,pot.bias,lw.bias,uw.bias,omega1,omega2 STRIDE=50 FMT=%.12g FILE=COLVAR
'''
def md_ala(d,source,c,k,seed,continuation):
    d.mkdir(parents=True,exist_ok=False);s=(seed%2000000000);mdp=(H/'inputs/template.mdp').read_text()
    for key,value in [('nsteps',1000),('gen_vel','no' if continuation else 'yes'),('continuation','yes' if continuation else 'no'),('gen_seed',s),('ld_seed',s+12345),('tinit',0),('init_step',0),('nstlist',10)]:
        mdp,n=re.subn(r'(?im)^\s*'+key.replace('_','[_-]')+r'\s*=.*$',f'{key} = {value}',mdp);assert n==1,(key,n)
    (d/'md.mdp').write_text(mdp);(d/'plumed.dat').write_text(plumed(c,k))
    restart=f' -t {source.with_suffix(".cpt")}' if continuation else ''
    command(f'gmx_mpi grompp -f md.mdp -c {source}{restart} -p {H}/inputs/topol.top -o md.tpr -pp processed.top -maxwarn 5',d,'grompp.log')
    command('gmx_mpi mdrun -deffnm md -plumed plumed.dat -ntomp 1 -pin off',d,'engine.log')
    fields=(d/'COLVAR').read_text().splitlines()[0].replace('#! FIELDS','').split();a=dict(zip(fields,np.loadtxt(d/'COLVAR',comments='#!').T))
    assert len(a['time'])==21 and abs(a['time'][-1]-a['time'][0]-2)<1e-6
    q=np.column_stack([a['qp'],a['qs']]);assert np.max(abs(q-wrap(np.column_stack([a['phi'],a['psi']])-c)))<1e-8
    assert np.max(abs(a['pot.bias']+q@k))<1e-6
    assert np.max(abs(a['lw.bias']-1200*np.minimum(q+.13,0).__pow__(2).sum(axis=1)))<1e-6
    assert np.max(abs(a['uw.bias']-1200*np.maximum(q-.13,0).__pow__(2).sum(axis=1)))<1e-6
    assert int(re.search(r'(?m)^\s*ld-seed\s*=\s*(\d+)',(d/'md.log').read_text()).group(1))==s+12345
    raw=np.column_stack([a[n] for n in ['phi','psi','qp','qs','omega1','omega2']])
    return raw,q[4:],d/'md.gro'
LIB=None
def md_wq(state,c,k,seed):
    global LIB
    if LIB is None:
        LIB=ctypes.CDLL(str(H/'engine.so'));D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');LIB.simulate.argtypes=[D,D,D,D,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_uint64,D]
    r=state[:2].copy();v=state[2:].copy();out=np.empty((21,4))
    n=LIB.simulate(r,v,c,k,2,.155,2000.,0,1000,.002,10.,50,int(seed),out)
    assert n==21 and np.isfinite(out).all() and np.array_equal(out[0],state)
    return out,out[4:,:2]-c,out[-1].copy()
def verify():
    for n,h in json.loads((H/'INPUTS_SHA256.json').read_text()).items():assert sha(H/n)==h,n
def window(rep,idx,rounds=250,smoke=False):
    verify();d=H/('smoke' if smoke else 'raw')/f'rep{rep:02d}'/f'window{idx:03d}';d.mkdir(parents=True,exist_ok=False)
    c=np.array([C[idx//20],C[idx%20]]);base=P['seeds'][rep-1]+(200000 if SYSTEM=='WQ' else 0)+idx*1009
    if SYSTEM=='WQ':source=np.r_[c,np.random.default_rng(base).normal(size=2)]
    else:source=H/'initial'/f'w{idx:03d}.gro'
    m=dict(system=SYSTEM,rep=rep,window=idx,center=c,seed=base,status='RUNNING',reference_accessed=False,history=[],job_id=os.getenv('JOB_ID'),host=socket.gethostname())
    m['initial']=source.copy() if SYSTEM=='WQ' else {'path':str(source.relative_to(H)),'sha256':sha(source)}
    raw=[];qs=[];ks=[];roots=[];k=np.zeros(2);ini=None;start=time.monotonic()
    try:
        for j in range(rounds):
            seed=base+1000003*j
            if SYSTEM=='WQ':frame,q,source=md_wq(source,c,k,seed)
            else:frame,q,source=md_ala(d/f'round{j+1:03d}',source,c,k,seed,j>0)
            if raw:
                err=np.max(abs(frame[0]-raw[-1][-1])) if SYSTEM=='WQ' else np.max(abs(wrap(frame[0]-raw[-1][-1])))
                assert err<(1e-12 if SYSTEM=='WQ' else 1e-5),err
            raw.append(frame);qs.append(q);ks.append(k.copy());root,fit,ini=estimate(ks,qs,k,ini);nk,response=update(np.concatenate(qs),k,root,fit)
            roots.append(np.full(2,np.nan) if root is None else root)
            m['history'].append(dict(round=j+1,seed=int(seed if SYSTEM=='WQ' else seed%2000000000),k_used=k,root=root,next_k=nk,fit=fit,response=response))
            k=nk;m.update(ps_per_window=2*(j+1),final_root=root);dump(d/'RESULT.json',m)
            if (j+1)%10==0 or j+1==rounds:np.savez_compressed(d/'TRAJECTORY.npz',frames=np.array(raw),k_used=np.array(ks),roots=np.array(roots),center=c,frame_ps=np.arange(21)*.1)
        m.update(status='COMPLETE_FIXED_BUDGET',total_md_ns=rounds*.002,elapsed_seconds=time.monotonic()-start,valid_final_root=bool(np.isfinite(roots[-1]).all()));dump(d/'RESULT.json',m)
        files=[p for p in d.rglob('*') if p.is_file() and not p.name.endswith('.tmp')]
        dump(d/'SHA256.json',{p.relative_to(d).as_posix():sha(p) for p in files})
        print(json.dumps({'rep':rep,'window':idx,'status':m['status'],'ps':m['ps_per_window'],'seconds':m['elapsed_seconds'],'valid_final_root':m['valid_final_root']}),flush=True)
    except Exception:m.update(status='FAILED',error=traceback.format_exc());dump(d/'RESULT.json',m);raise
def smoke():
    x=np.linspace(-.1,.1,20);a,b=np.meshgrid(x,x);q=np.column_stack([a.ravel(),b.ravel()]);q[:,1]+=.1*q[:,0]
    root,fit,_=estimate([np.zeros(2)],[q],np.ones(2));assert root is not None and np.max(abs(root))<1e-6
    for idx in [0,105,262,399]:window(1,idx,10,True)
    dump(H/'SELFTEST.json',dict(status='PASS',smoke_new_md_ns=.08))
if __name__=='__main__':
    if sys.argv[1]=='smoke':smoke()
    else:
        assert json.loads((H/'SELFTEST.json').read_text())['status']=='PASS'
        t=int(sys.argv[1])-1
        window(t//400+1,t%400)
