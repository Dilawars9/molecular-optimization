"""Notebook implementations. Regenerate with tools/sync_library.py."""

import numpy as np

# Chapter 18

def spacing(X):
    return np.linalg.norm(np.diff(X,axis=0),axis=1)

def tangent(X,e,i):
    f,b = X[i+1]-X[i],X[i]-X[i-1]
    dm,dp = e[i-1]-e[i],e[i+1]-e[i]
    if dp>0>dm:
        v = f
    elif dp<0<dm:
        v = b
    else:
        lo,hi = sorted([abs(dp),abs(dm)])
        if hi == 0:
            v = f+b
        else:
            v = hi*f+lo*b if dp>dm else lo*f+hi*b
    return v/np.linalg.norm(v)

def forces(X,e,g,climb=None,k=.16):
    L = spacing(X)
    F = np.zeros_like(X)
    for i in range(1,len(X)-1):
        t = tangent(X,e,i)
        parallel = g[i]@t
        F[i] = -g[i]+(parallel+k*(L[i]-L[i-1]))*t
        if i == climb:
            F[i] = -g[i]+2*parallel*t
    return F

# Chapter 19

def redistribute(X):
    arcs = np.r_[0.,np.cumsum(spacing(X))]
    assert np.all(np.diff(arcs)>1e-10)
    t = np.linspace(0,arcs[-1],len(X))
    return np.column_stack([np.interp(t,arcs,x) for x in X.T])

def normal_error(X,g):
    tau = X[2:]-X[:-2]
    tau /= np.linalg.norm(tau,axis=1)[:,None]
    gp = g[1:-1] - np.sum(g[1:-1]*tau,axis=1)[:,None]*tau
    return np.max(np.linalg.norm(gp,axis=1))
