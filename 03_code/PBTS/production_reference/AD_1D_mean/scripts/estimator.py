import numpy as np
from scipy.special import logsumexp
from scipy.optimize import brentq
BETA=1/(.00831446261815324*300)
R={"minimum_blocks_per_calibration_stage":1}
def prepare(stages,blockps=None):
    ks=np.array([round(k,8) for k,q in stages]);states=np.unique(ks)
    pieces=[];slices=[];counts=np.zeros(len(states));off=0
    for k,q in stages:
        state=int(np.flatnonzero(states==round(k,8))[0])
        if blockps is not None:
            size=round(blockps*10);nb=len(q)//size
            assert nb>=R['minimum_blocks_per_calibration_stage']
            q=q[:nb*size]
        pieces.append(q);slices.append((off,off+len(q)));off+=len(q)
        counts[state]+=len(q)
    assert counts.max()<=4000,'original per-state thinning requires a dedicated implementation'
    q=np.concatenate(pieces)
    a=np.log(counts)[:,None]+BETA*states[:,None]*q[None,:]
    return {'q':q,'states':states,'counts':counts,'a':a,'slices':slices}

def weighted_mbar(design,weight,initial=None):
    a=design['a'];counts=design['counts'];S=len(counts)
    f=np.zeros(S) if initial is None else initial.copy()-initial[0]
    def calc(f):
        v=a+f[:,None];den=logsumexp(v,axis=0);p=np.exp(v-den)
        mass=p@weight;g=mass-counts
        return float(weight@den-counts@f),g,p,den,mass
    if S==1:
        return f,a[0],0.,1
    for it in range(80):
        obj,g,p,den,mass=calc(f)
        res=float(np.max(abs(g)/counts))
        if res<2e-10:return f,den,res,it+1
        h=np.diag(mass)-(p*weight)@p.T
        scale=np.sqrt(counts[1:]);hs=h[1:,1:]/scale[:,None]/scale[None,:]
        step=np.linalg.lstsq(hs,g[1:]/scale,rcond=1e-13)[0]/scale
        damping=min(1.,20/max(float(np.max(abs(step))),1e-10))
        for _ in range(40):
            trial=f.copy();trial[1:]-=damping*step
            no,ng,_,_,_=calc(trial)
            if no<=obj-1e-4*damping*float(g[1:]@step)+1e-8:
                f=trial;break
            damping*=.5
        else:raise RuntimeError('weighted MBAR line search failure')
    obj,g,p,den,_=calc(f);res=float(np.max(abs(g)/counts))
    if res>1e-7:raise RuntimeError(f'weighted MBAR residual {res}')
    return f,den,res,80

def balanced_root(design,den,weight):
    use=(weight>0)&(design['q']!=0);q=design['q'][use]
    side=q>=0
    if side.all() or not side.any():raise ValueError('single-sided support')
    base=np.log(weight[use])-den[use]+np.log(np.maximum(abs(q),np.finfo(float).tiny))  # mean balance: distance-weighted sides
    def fun(k):
        v=BETA*k*q+base
        return logsumexp(v[side])-logsumexp(v[~side])
    return float(brentq(fun,-300,300,xtol=1e-10))
def response(q,k):
    h=np.where(q>=0,1.,-1.);m=float(h.mean());der=float(BETA*(np.mean(h*q)-m*q.mean()))
    valid=np.any(q>=0) and np.any(q<0) and der>1e-10
    raw=float(k-m/der) if valid else None
    step=float(np.clip(-m/der,-12,12)) if valid else -12*(float(np.sign(m)) or 1.)
    return float(np.clip(k+step,-290,290)),{'M':m,'derivative':der,'raw_prediction':raw,'fallback':not bool(valid)}

def estimate(stages):
    try:
        d=prepare(stages);weights=np.ones(len(d['q']));_,den,res,it=weighted_mbar(d,weights)
        root=balanced_root(d,den,weights)
        return root,{'residual':res,'iterations':it}
    except (ValueError,RuntimeError,FloatingPointError) as e:return None,{'error':str(e)}
