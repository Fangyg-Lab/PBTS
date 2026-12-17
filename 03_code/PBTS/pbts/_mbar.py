"""Production MBAR solver, documented and reformatted for this release."""
import numpy as np

def lse(a, axis=0):
    """Stable log-sum-exp used in the original production solver."""
    m = a.max(axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True)), axis=axis)

def solve(u, counts, initial=None, tol=2e-10, maxiter=150):
    """Solve the MBAR normalization equations with state 0 as the gauge.

u has shape (number of states, number of observations). counts gives the
number of retained observations generated in each state. This is the
production algorithm, reformatted without changing its arithmetic.

The Hessian acts on the free states (1:); the diagonal count scaling improves
conditioning. An Armijo backtracking line search controls large Newton steps.
These Newton steps solve the statistical MBAR equations, not the MD tilt
update. Returns free energies f, log denominator den, state posterior,
residual, iteration count and residual trace."""
    counts = np.asarray(counts, float)
    lc = np.log(counts)
    K = len(counts)
    f = np.zeros(K) if initial is None else np.array(initial, float) - initial[0]

    def calc(f, hessian=False):
        a = lc[:, None] + f[:, None] - u
        den = lse(a)
        p = np.exp(a - den)
        g = p.sum(axis=1) - counts
        obj = float(den.sum() - counts @ f)
        return (obj, g, p, den)
    trace = []
    for it in range(maxiter):
        obj, g, p, den = calc(f)
        res = float(np.max(abs(g) / counts))
        trace.append(res)
        if res < tol:
            break
        h = np.diag(p.sum(axis=1)) - p @ p.T
        hfree = h[1:, 1:]
        scale = np.sqrt(counts[1:])
        hs = hfree / scale[:, None] / scale[None, :]
        step = np.linalg.lstsq(hs, g[1:] / scale, rcond=1e-13)[0] / scale
        damping = min(1.0, 20 / max(float(np.max(abs(step))), 1e-10))
        for _ in range(45):
            trial = f.copy()
            trial[1:] -= damping * step
            no, ng, _, _ = calc(trial)
            if no <= obj - 0.0001 * damping * float(g[1:] @ step) + 1e-08:
                f = trial
                break
            damping *= 0.5
        else:
            raise RuntimeError('MBAR line search failure')
    obj, g, p, den = calc(f)
    res = float(np.max(abs(g) / counts))
    if res > 1e-07:
        raise RuntimeError(f'MBAR did not converge: {res}')
    return dict(f=f, den=den, posterior=p, residual=res, iterations=it + 1, trace=trace)
