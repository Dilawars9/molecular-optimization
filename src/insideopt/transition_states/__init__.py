"""Notebook implementations. Regenerate with tools/sync_library.py."""

import numpy as np
from insideopt.engines import electronic
from insideopt.derivatives import derivatives
from insideopt.hessians import modes, spectrum

# Chapter 16

def rational(d,f,up):
    if np.linalg.norm(f) < 1e-12:
        return np.zeros_like(f)
    A = np.diag(np.r_[d,0.])
    A[:-1,-1] = A[-1,:-1] = f
    values,U = np.linalg.eigh(A)
    v = U[:,-1 if up else 0]
    if abs(v[-1]) < 1e-9:
        raise ArithmeticError("Near-infinite rational step. Choose another starting point.")
    return v[:-1]/v[-1]

def prfo(x,symbols="HCN",charge=0,basis="6-31g(d)",cap=.28,tol=2e-6):
    x = x.copy()
    path,previous = [],None
    for iteration in range(25):
        mf = electronic(x,symbols,charge,basis)
        g,H = derivatives(mf)
        d,U = modes(x,H,np.ones(len(x)))
        j = 0 if previous is None else np.argmax(abs(U.T@previous))
        overlap = 1. if previous is None else abs(U[:,j]@previous)
        previous = U[:,j]
        path.append((x.copy(),mf.e_tot,g,H,d,j,overlap))
        if np.max(abs(g)) < tol:
            if (d < -1e-6).sum()!=1 or d[j] >= -1e-6:
                raise RuntimeError("Stationary point has the wrong index or mode")
            return path
        f = U.T@g
        up = np.arange(len(d))==j
        step = np.empty_like(f)
        step[up] = rational(d[up],f[up],True)
        step[~up] = rational(d[~up],f[~up],False)
        dx = U@step
        x += (dx/max(1.,np.linalg.norm(dx)/cap)).reshape(x.shape)
    raise RuntimeError("Saddle search did not converge")

def slope(x,v,i,j):
    r = x[i]-x[j]
    return r@(v[i]-v[j])/np.linalg.norm(r)

def unstable(x,H,m,pairs):
    d,V = modes(x,H,np.array(m))
    assert d[0] < 0 < d[1]
    v = V[:,0].reshape(x.shape)/np.sqrt(m)[:,None]
    if slope(x,v,*pairs[0])<0:
        v *= -1
    slopes = np.array([slope(x,v,i,j) for i,j in pairs])
    print("Signed cm^-1",spectrum(d).round(1))
    print("Distance slopes in inverse √u",slopes)
    assert slopes[0]>0>slopes[1]
    return v
