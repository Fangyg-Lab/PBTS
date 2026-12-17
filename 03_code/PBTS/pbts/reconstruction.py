"""One-dimensional reconstruction used in the paper: integrate a cubic spline."""
import numpy as np
from scipy.interpolate import CubicSpline


def reconstruct_1d(centers, roots, grid, *, period=None, beta=1.0):
    """Return a mean-centered FES in kBT and the gradient closure correction.

    Nonperiodic WQ uses natural spline boundary conditions. Periodic AD appends
    the first root at center[0]+period and removes the mean circulation before
    integration. Roots must be finite at ALL centers; missing windows are not filled.
    beta converts the root energy unit to kBT; coordinates retain their input unit.
    """
    centers=np.asarray(centers,float);roots=np.asarray(roots,float);grid=np.asarray(grid,float)
    if centers.ndim!=1 or roots.shape!=centers.shape or len(centers)<2:
        raise ValueError('centers and roots must be matching 1D arrays')
    if not np.all(np.diff(centers)>0):raise ValueError('centers must increase strictly')
    if not np.isfinite(roots).all():return np.full(grid.shape,np.nan),np.nan
    if period is None:
        spline=CubicSpline(centers,roots,bc_type='natural');correction=0.
    else:
        if period<=centers[-1]-centers[0]:raise ValueError('period must exceed the center span')
        spline=CubicSpline(np.r_[centers,centers[0]+period],np.r_[roots,roots[0]],bc_type='periodic')
        correction=-float(spline.integrate(centers[0],centers[0]+period)/period)
    anti=spline.antiderivative()
    fes=(anti(grid)-anti(centers[0])+correction*(grid-centers[0]))*beta
    return fes-fes.mean(),correction


def aligned_rmse(estimate,reference):
    """Remove one additive offset, then score the COMPLETE supplied grid.

    A missing value yields NaN; this routine does not silently shrink the domain.
    """
    error=np.asarray(estimate)-np.asarray(reference)
    return np.sqrt(np.mean((error-error.mean(axis=-1,keepdims=True))**2,axis=-1))
