import os,sys,time,json,traceback
from multiprocessing import Pool
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import least_squares,brentq
from model import H,E0,C1,C2,SEEDS,md,dump,sha
from global_mbar import solve

def estimate(ks,qs,start,initial=None):
    states=np.asarray(ks);q=np.concatenate(qs);h=np.where(q>=0,1.,-1.)
    if not np.all((q<0).any(axis=0)&(q>=0).any(axis=0)):
        return None,{'reason':'one_sided'},None
    try:
        counts=[len(a) for a in qs]
        init=np.r_[initial,initial[-1]] if initial is not None and len(initial)+1==len(states) else None
        mbar_solution=solve(-states@q.T,counts,initial=init);den=mbar_solution['den']
        def fun(k):
            z=q@np.atleast_1d(k)-den;w=np.exp(z-logsumexp(z));m=w@h
            j=(h*w[:,None]).T@q-np.outer(m,w@q)
            return m,j,w
        if q.shape[1]==1:
            root=np.array([brentq(lambda k:fun(k)[0][0],-1000,1000,xtol=1e-10)])
        else:
            fit=least_squares(lambda k:fun(k)[0],np.clip(start,-999,999),jac=lambda k:fun(k)[1],bounds=(-1000,1000),
                              xtol=1e-11,ftol=1e-11,gtol=1e-11,max_nfev=150)
            root=fit.x
        m,j,w=fun(root);sv=np.linalg.svd(j,compute_uv=False)
        valid=np.max(abs(m))<1e-7 and sv[-1]>1e-10 and np.max(abs(root))<999.99
        diag={'root_residual':float(np.max(abs(m))),'mbar_residual':mbar_solution['residual'],'mbar_iterations':mbar_solution['iterations'],
              'cond_J':float(sv[0]/max(sv[-1],1e-30)),'weight_ess':float(1/(w@w)),
              'counts_negative':(q<0).sum(axis=0),'counts_positive':(q>=0).sum(axis=0)}
        return root if valid else None,diag,mbar_solution['f']
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        return None,{'reason':str(exc)},None

