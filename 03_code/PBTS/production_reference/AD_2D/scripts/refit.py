"""Retry the MBAR equations with an alternative numerical solver."""
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import least_squares
def refit(ks,qs,beta,start,limit):
    q=np.concatenate(qs);counts=np.array([len(a) for a in qs]);u=-beta*np.array(ks)@q.T;f=np.zeros(len(ks));h=np.where(q>=0,1.,-1.)
    if not np.all((q<0).any(axis=0)&(q>=0).any(axis=0)):return None,{'reason':'one_sided'}
    for j in range(10000):
        a=np.log(counts)[:,None]+f[:,None]-u;den=logsumexp(a,axis=0);prob=np.exp(a-den);res=float(np.max(abs(prob.sum(axis=1)-counts)/counts))
        if res<2e-10:break
        new=-logsumexp(-u-den,axis=1);new-=new[0];f=.5*f+.5*new
    else:return None,{'reason':'self_consistent_MBAR_limit','residual':res}
    def fun(k):
        z=beta*q@k-den;w=np.exp(z-logsumexp(z));m=w@h;jac=beta*((h*w[:,None]).T@q-np.outer(m,w@q));return m,jac
    fit=least_squares(lambda k:fun(k)[0],np.clip(start,-limit+.01,limit-.01),jac=lambda k:fun(k)[1],bounds=(-limit,limit),xtol=1e-11,ftol=1e-11,gtol=1e-11,max_nfev=150)
    m,jac=fun(fit.x);sv=np.linalg.svd(jac,compute_uv=False);ok=np.max(abs(m))<1e-7 and sv[-1]>1e-10 and np.max(abs(fit.x))<limit-.01
    return fit.x if ok else None,{'mbar_residual':res,'iterations':j+1,'root_residual':float(np.max(abs(m))),'minimum_response_singular_value':float(sv[-1]),'reference_used':False}
