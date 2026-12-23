"""Notebook implementations. Regenerate with tools/sync_library.py."""

import numpy as np
from scipy import constants as const
from insideopt.coordinates import chain

# Chapter 14

def springs(x,defs=chain,symbols="HOOH"):
    period = {"H":0,"C":1,"N":1,"O":1,"F":1}
    ref = np.array([[1.35,2.10],[2.10,2.87]])
    alpha = np.array([[1.,.3949],[.3949,.28]])
    def rho(i,j):
        a,b = period[symbols[i]],period[symbols[j]]
        r2 = (x[i]-x[j])@(x[i]-x[j])
        return np.exp(alpha[a,b]*(ref[a,b]**2-r2))
    base = {2:.45,3:.15,4:.005}
    return np.array([base[len(ids)]*np.prod([rho(i,j) for i,j in zip(ids,ids[1:])])
                     for ids in defs])

# Chapter 20

def complement(x,mass):
    z = x-np.average(x,axis=0,weights=mass)
    root = np.sqrt(mass)[:,None]
    columns = [(root*e).ravel() for e in np.eye(3)]
    columns += [(root*np.cross(e,z)).ravel() for e in np.eye(3)]
    U,s,_ = np.linalg.svd(np.column_stack(columns),full_matrices=True)
    return U[:,np.count_nonzero(s>s[0]*1e-9):]

def modes(x,H,mass):
    Q = complement(x,mass)
    inv = 1/np.sqrt(np.repeat(mass,3))
    K = inv[:,None]*H*inv[None,:]
    d,V = np.linalg.eigh(Q.T@K@Q)
    return d,Q@V

def spectrum(d):
    Eh = const.physical_constants["Hartree energy"][0]
    a0 = const.physical_constants["Bohr radius"][0]
    return np.sign(d)*np.sqrt(abs(d)*Eh/(a0*a0*const.u))/(2*np.pi*const.c*100)

def ritz(action,start,steps):
    # Store both columns for the explicit residual check.
    w = np.asarray(start,dtype=float).copy()
    if np.linalg.norm(w)==0:
        raise ValueError("A nonzero Krylov seed is required")
    vectors,products,history = [],[],[]
    for k in range(min(steps,len(w))):
        v = w/np.linalg.norm(w)
        w = action(v)
        vectors.append(v)
        products.append(w)
        V,AV = np.column_stack(vectors),np.column_stack(products)
        T = V.T@AV
        lam,Y = np.linalg.eigh((T+T.T)/2)
        y = Y[:,0]
        residual = AV@y-lam[0]*(V@y)
        history.append((lam[0],np.linalg.norm(residual),V@y))
        w = w-V@(V.T@w)
        w -= V@(V.T@w)
        if np.linalg.norm(w)<1e-11:
            break
    return history
