import scipy.linalg
import numpy as np
BETA=1/(.00831446261815324*300)
def lse(a,axis=0):
    m=a.max(axis=axis,keepdims=True);return np.squeeze(m+np.log(np.exp(a-m).sum(axis=axis,keepdims=True)),axis=axis)
def solve(u,counts,initial=None,tol=2e-10,maxiter=150):
    counts=np.asarray(counts,float);lc=np.log(counts);K=len(counts)
    f=np.zeros(K) if initial is None else np.array(initial,float)-initial[0]
    def calc(f,hessian=False):
        a=lc[:,None]+f[:,None]-u;den=lse(a);p=np.exp(a-den)
        g=p.sum(axis=1)-counts;obj=float(den.sum()-counts@f)
        return obj,g,p,den
    trace=[]
    for it in range(maxiter):
        obj,g,p,den=calc(f);res=float(np.max(abs(g)/counts));trace.append(res)
        if res<tol:break
        h=np.diag(p.sum(axis=1))-p@p.T
        hfree=h[1:,1:];scale=np.sqrt(counts[1:]);hs=hfree/scale[:,None]/scale[None,:]
        step=scipy.linalg.lstsq(hs,g[1:]/scale,cond=1e-13,lapack_driver='gelsy')[0]/scale
        # Bound extreme first Newton steps when the initial graph is weakly connected.
        damping=min(1.,20/max(float(np.max(abs(step))),1e-10))
        for _ in range(45):
            trial=f.copy();trial[1:]-=damping*step;no,ng,_,_=calc(trial)
            if no<=obj-1e-4*damping*float(g[1:]@step)+1e-8:
                f=trial;break
            damping*=.5
        else:raise RuntimeError('MBAR line search failure')
    obj,g,p,den=calc(f);res=float(np.max(abs(g)/counts))
    if res>1e-7:raise RuntimeError(f'MBAR did not converge: {res}')
    return dict(f=f,den=den,posterior=p,residual=res,iterations=it+1,trace=trace)
def build(data,offsets,ks,windows,part='full'):
    grouped={}
    for i,(k,w) in enumerate(zip(ks,windows)):
        a=data[offsets[i]:offsets[i+1]]
        if part=='early':a=np.array_split(a,2)[0]
        elif part=='late':a=np.array_split(a,2)[1]
        grouped.setdefault((int(w),round(float(k),8)),[]).append(a)
    states=sorted(grouped);arrays=[np.concatenate(grouped[s]) for s in states];counts=np.array([len(a) for a in arrays]);a=np.concatenate(arrays)
    state_win=np.array([s[0] for s in states]);state_k=np.array([s[1] for s in states]);centers=-np.pi+(state_win-1)*2*np.pi/25
    q=np.arctan2(np.sin(a[:,0][None,:]-centers[:,None]),np.cos(a[:,0][None,:]-centers[:,None]))
    u=BETA*(1200*(np.minimum(q+.13,0)**2+np.maximum(q-.13,0)**2)-state_k[:,None]*q)
    return u,counts,a,state_win,state_k
def histogram(phi,den,bins):
    edges=np.linspace(-np.pi,np.pi,bins+1);index=np.clip(np.floor(((phi+np.pi)%(2*np.pi))/(2*np.pi)*bins).astype(int),0,bins-1)
    v=-den;v-=v.max();weight=np.exp(v);weight/=weight.sum()
    mass=np.bincount(index,weights=weight,minlength=bins);sq=np.bincount(index,weights=weight**2,minlength=bins);raw=np.bincount(index,minlength=bins)
    fes=np.full(bins,np.nan);nonzero=mass>0;fes[nonzero]=-np.log(mass[nonzero]/np.diff(edges)[nonzero])/BETA;fes-=np.nanmin(fes)
    ess=np.divide(mass**2,sq,out=np.zeros_like(mass),where=sq>0)
    return dict(fes=fes,edges=edges,raw=raw,ess=ess,mass=mass)
def overlap(p,counts,windows):
    n=np.sqrt(counts);C=(p@p.T)/n[:,None]/n[None,:];eig=np.linalg.eigvalsh(C)[::-1]
    winp=np.array([p[windows==w].sum(axis=0) for w in range(1,26)]);wn=np.array([counts[windows==w].sum() for w in range(1,26)])
    wc=(winp@winp.T)/np.sqrt(wn[:,None]*wn[None,:]);we=np.linalg.eigvalsh(wc)[::-1]
    O=(winp@winp.T)/wn[:,None]
    neighbor=[float(min(O[i,(i+1)%25],O[(i+1)%25,i])) for i in range(25)]
    return dict(state_eigenvalues=eig,window_eigenvalues=we,window_transition=O,neighbor_min_direction=neighbor,
                state_gap=float(1-eig[1]),window_gap=float(1-we[1]))
