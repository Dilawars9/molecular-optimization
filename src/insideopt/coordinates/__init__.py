"""Notebook implementations. Regenerate with tools/sync_library.py."""

import numpy as np
from pyscf.data.nist import BOHR

# Chapter 14

def peroxide(phi=110., lengths=(.97,1.46,.97), bends=(100.,100.)):
    r,d,s = np.array(lengths)/BOHR
    a,b,t = np.deg2rad([*bends,phi])
    return np.array([[r*np.cos(a),r*np.sin(a),0.],
                     [0.,0.,0.],[d,0.,0.],
                     [d-s*np.cos(b),s*np.sin(b)*np.cos(t),s*np.sin(b)*np.sin(t)]])

chain = [(0,1),(1,2),(2,3),(0,1,2),(1,2,3),(0,1,2,3)]

def unit(v):
    r = np.linalg.norm(v)
    if r < 1e-10:
        raise ValueError("Zero length or undefined coordinate")
    return v/r,r

def primitive(x,ids):
    row = np.zeros_like(x,dtype=float)
    i,j = ids[:2]
    a = x[i]-x[j]
    u,r = unit(a)
    if len(ids)==2:
        val = r
        row[i],row[j] = u,-u
    elif len(ids)==3:
        k = ids[2]
        v,s = unit(x[k]-x[j])
        c,sine = u@v,np.linalg.norm(np.cross(u,v))
        if sine < 1e-8:
            raise ValueError("Linear bend requires a different chart")
        val = np.arctan2(sine,c)
        row[i] = (c*u-v)/(r*sine)
        row[k] = (c*v-u)/(s*sine)
        row[j] = -row[i]-row[k]
    else:
        k,l = ids[2:]
        e,d = unit(x[k]-x[j])
        b = x[l]-x[k]
        U,R = unit(a-e*(e@a))
        V,S = unit(b-e*(e@b))
        val = np.arctan2(e@np.cross(U,V),U@V)
        row[i] = -np.cross(e,U)/R
        row[l] =  np.cross(e,V)/S
        axis = -((e@a)*row[i]+(e@b)*row[l])/d
        row[j] = -row[i]-axis
        row[k] = -row[l]+axis
    return val,row.ravel()

def internal(x,defs=chain):
    values,rows = zip(*(primitive(x,ids) for ids in defs))
    return np.array(values),np.array(rows)

def difference(a,b,defs=chain):
    dq = a-b
    for j,ids in enumerate(defs):
        if len(ids)==4:
            dq[j] = np.arctan2(np.sin(dq[j]),np.cos(dq[j]))
    return dq

def inverse(B,rtol=1e-10):
    U,s,Vt = np.linalg.svd(B,full_matrices=False)
    keep = s > s[0]*rtol
    return (Vt[keep].T/s[keep])@U[:,keep].T

def backtransform(x,target,defs=chain,tol=1e-10,maxiter=30):
    x = x.copy()
    history = []
    for iteration in range(maxiter+1):
        q,B = internal(x,defs)
        residual = difference(target,q,defs)
        error = np.linalg.norm(residual)
        history.append((x.copy(),error))
        if error < tol:
            return x,history,True
        if iteration == maxiter:
            break
        dx = (inverse(B)@residual).reshape(x.shape)
        for j in range(15):
            trial = x+dx*2.**(-j)
            try:
                candidate = internal(trial,defs)[0]
            except ValueError:
                continue
            if np.linalg.norm(difference(target,candidate,defs)) < error:
                x = trial
                break
        else:
            break
    return x,history,False
