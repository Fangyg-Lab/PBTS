import numpy as np

def next_k(k,root,fit,q,cap,limit,eta=.5):
    """Update the applied tilt from the cumulative MBAR root."""
    k=np.atleast_1d(np.asarray(k,float));q=np.asarray(q,float).reshape(-1,len(k))
    if root is not None and np.isfinite(root).all():
        desired=eta*(np.atleast_1d(root)-k);step=np.clip(desired,-cap,cap)
        return np.clip(k+step,-limit,limit),dict(mode='mbar_guided',eta=eta,newton_K_update=False,cap_active=bool(np.any(abs(desired)>cap)))
    reason=fit.get('error',fit.get('reason',''))
    if reason in ['single-sided support','one_sided']:
        missing=~((q<0).any(axis=0)&(q>=0).any(axis=0))
        step=np.where(missing,-cap*np.sign(np.mean(np.where(q>=0,1.,-1.),axis=0)),0.)
        return np.clip(k+step,-limit,limit),dict(mode='single_side_exploration',eta=eta,newton_K_update=False,missing_components=missing.tolist())
    return k.copy(),dict(mode='hold_and_warn',eta=eta,newton_K_update=False,warning='No numerically valid cumulative root; keep current bias',fit=fit)
