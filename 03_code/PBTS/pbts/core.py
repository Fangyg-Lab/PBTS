"""Cumulative single-window MBAR estimation and damped tilt updates.

Only tilt-dependent reduced energies enter MBAR: u_kn = -beta*K_k dot q_n.
The physical potential and the unchanged symmetric wall cancel within a window.
They do NOT cancel between windows with different centers or walls.

All q arrays have shape (observations, dimensions). K is in energy/CV units;
beta must be the reciprocal of that energy unit. For reduced WQ data beta=1.
For AD K in kJ mol^-1 rad^-1 at 300 K, beta=1/(0.00831446261815324*300).
"""
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import logsumexp
from ._mbar import solve


def estimate_root(tilts, segments, start=None, *, beta=1.0,
                  observable='population', root_bound=1000.0):
    """Estimate the balance root from one window's labelled MD segments.

    Parameters
    ----------
    tilts : array, (segments, dimensions)
        Actual tilt applied in each segment, not its estimated balance root.
    segments : list of arrays, each (retained observations, dimensions)
        Local displacements after the chosen segment relaxation/discard rule.
        Periodic CVs must already have been wrapped relative to the window center.
    start : array, (dimensions,), optional
        Initial point for the multidimensional numerical root solver.
    beta : float
        Inverse thermal energy in units consistent with tilts.
    observable : {'population', 'mean'}
        Balance H(q)=+1 for q>=0, -1 for q<0, or balance the mean displacement.
    root_bound : float
        Bound on the reduced tilt beta*K (production WQ value: 1000).

    Returns
    -------
    root, diagnostics
        Root in the same units as tilts; None if support or numerical checks fail.
        Diagnostics include residual, Jacobian condition number and weight ESS.
        Weight ESS does not correct for temporal correlation.
    """
    if beta <= 0:raise ValueError('beta must be positive')
    blocks=[np.asarray(q,dtype=float) for q in segments]
    if not blocks or any(q.ndim!=2 or len(q)==0 for q in blocks):
        raise ValueError('segments must be nonempty 2D displacement arrays')
    q=np.concatenate(blocks)
    states=np.asarray(tilts,dtype=float).reshape(len(blocks),q.shape[1])*beta
    if not np.isfinite(q).all() or not np.isfinite(states).all():
        raise ValueError('input observations and applied tilts must be finite')
    if not np.all((q<0).any(axis=0)&(q>=0).any(axis=0)):
        return None,{'reason':'one_sided'}
    if observable=='population':a=np.where(q>=0,1.0,-1.0)
    elif observable=='mean':a=q
    else:raise ValueError("observable must be 'population' or 'mean'")
    try:
        # Each state contributes its actual retained count to the MBAR denominator.
        mbar_solution=solve(-states@q.T,[len(block) for block in blocks])
        den=mbar_solution['den']
        def moments(reduced_k):
            log_weight=q@np.atleast_1d(reduced_k)-den
            weight=np.exp(log_weight-logsumexp(log_weight))
            imbalance=weight@a
            # d<A>/d(beta*K) = Cov(A,q); no finite-difference derivative needed.
            jacobian=(a*weight[:,None]).T@q-np.outer(imbalance,weight@q)
            return imbalance,jacobian,weight
        if q.shape[1]==1:
            root=np.array([brentq(lambda k:moments(k)[0][0],
                                 -root_bound,root_bound,xtol=1e-10)])
        else:
            initial=states[-1] if start is None else np.asarray(start)*beta
            fit=least_squares(lambda k:moments(k)[0],
                              np.clip(initial,-.999*root_bound,.999*root_bound),
                              jac=lambda k:moments(k)[1],bounds=(-root_bound,root_bound),
                              xtol=1e-11,ftol=1e-11,gtol=1e-11,max_nfev=150)
            root=fit.x
        imbalance,jacobian,weight=moments(root)
        singular=np.linalg.svd(jacobian,compute_uv=False)
        valid=(np.max(abs(imbalance))<1e-7 and singular[-1]>1e-10
               and np.max(abs(root))<root_bound-.01)
        diag={'valid':bool(valid),'root_residual':float(np.max(abs(imbalance))),
              'mbar_residual':mbar_solution['residual'],'mbar_iterations':mbar_solution['iterations'],
              'cond_J':float(singular[0]/max(singular[-1],1e-30)),
              'weight_ess':float(1/(weight@weight)),
              'counts_negative':(q<0).sum(axis=0).tolist(),
              'counts_positive':(q>=0).sum(axis=0).tolist()}
        return root/beta if valid else None,diag
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        return None,{'reason':str(exc)}


def update_tilt(current, root, q, *, eta=.5, max_step, max_tilt):
    """Damp and clip a valid root update; explore if support is entirely one-sided.

    current, root, max_step and max_tilt must use the SAME energy/CV units.
    A failed root with two-sided support holds the current tilt. No MD is run.
    """
    k=np.atleast_1d(current).astype(float)
    q=np.asarray(q).reshape(-1,len(k))
    if not 0<eta<=1 or max_step<=0 or max_tilt<=0:
        raise ValueError('invalid damping or clipping limits')
    if root is not None and np.isfinite(root).all():
        step=np.clip(eta*(np.asarray(root)-k),-max_step,max_step)
        mode='mbar_guided'
    else:
        missing=~((q<0).any(axis=0)&(q>=0).any(axis=0))
        step=np.where(missing,-max_step*np.sign(np.mean(np.where(q>=0,1.,-1.),axis=0)),0.)
        mode='single_side_exploration' if missing.any() else 'hold_and_warn'
    return np.clip(k+step,-max_tilt,max_tilt),{'mode':mode}
