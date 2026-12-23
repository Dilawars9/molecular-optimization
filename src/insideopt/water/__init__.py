"""Notebook implementations. Regenerate with tools/sync_library.py."""

import numpy as np
from pyscf import gto, scf
from pyscf.data.nist import BOHR
from insideopt.surrogates import gp_search
from insideopt.optimizers import bfgs

# Chapter 23

P = np.array([[0,0,0,1,0,0,-1,0,0],
              [0,0,0,0,0,1, 0,0,1]],dtype=float).T/np.sqrt(2)

def geometry(r_ang,angle_deg):
    t = np.deg2rad(angle_deg)/2
    return np.sqrt(2)*r_ang/BOHR*np.array([np.sin(t),np.cos(t)])

def physical(q):
    return np.linalg.norm(q)*BOHR/np.sqrt(2), 2*np.rad2deg(np.arctan2(*q))

def solve(symbols,xyz):
    mol = gto.M(atom=list(zip(symbols,xyz)),basis="6-31g",unit="Bohr",verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-9
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF failed. Inspect the trial geometry.")
    return mf

def water(q):
    if np.min(q) <= 0:
        raise ValueError("Outside the chosen water coordinate chart")
    return solve("OHH",(P@q).reshape(3,3))

def fg(q):
    mf = water(q)
    return mf.e_tot, P.T@mf.nuc_grad_method().kernel().ravel()

def training_set(n=24):
    rng = np.random.default_rng(73)
    rows = []
    for r,s,angle in rng.uniform([.83,.83,89.],[1.13,1.13,128.],(n,3)):
        a = np.deg2rad(angle/2)
        x = np.array([[0.,0,0],[r*np.sin(a),0,r*np.cos(a)],
                      [-s*np.sin(a),0,s*np.cos(a)]])/BOHR
        mf = solve("OHH",x)
        rows.append((x,mf.e_tot,mf.nuc_grad_method().kernel().ravel()))
    return rows

def learned_metric(potential,q,h=1e-4):
    def grad(z):
        return P.T@potential((P@z).reshape(3,3))[1]
    H = np.column_stack([(grad(q+h*v)-grad(q-h*v))/(2*h) for v in np.eye(len(q))])
    d,U = np.linalg.eigh((H+H.T)/2)
    return (U/np.clip(d,.06,2.))@U.T,d

starts = [(1.12,92.),(.84,102.),(.92,126.),(1.02,113.),(1.15,128.),(.82,84.)]

methods = ["BFGS","Learned","GP"]

def benchmark(potential,budget=24):
    rows = []
    for case,start in enumerate(starts):
        for method in methods:
            calls = []
            def counted(q):
                e,g = fg(q)
                calls.append((q.copy(),e,np.linalg.norm(g)))
                return e,g
            q = geometry(*start)
            if method=="GP":
                result,data,steps = gp_search(counted,q,budget)
                keep = [True]+[step[3]>.1 for step in steps]
            else:
                metric = np.eye(2) if method=="BFGS" else learned_metric(potential,q)[0]
                result,log = bfgs(counted,q,metric,budget)
                keep = [row[-1] for row in log]
            assert len(calls)==len(keep)<=budget
            q,e,g = result
            r,a = physical(q)
            rows.append(dict(case=case,method=method,calls=len(calls),rejected=keep.count(False),
                             gradient=np.linalg.norm(g),energy=e,r=r,angle=a,
                             history=calls,accepted=keep))
    return rows

def costs(rows,budget,threshold=1e-5):
    C = np.full((len(starts),len(methods)),np.inf)
    for rec in rows:
        key = rec["case"],methods.index(rec["method"])
        for i,((q,e,norm),ok) in enumerate(zip(rec["history"][:budget],rec["accepted"])):
            r,a = physical(q)
            if ok and norm<threshold and abs(r-.94963)<.0005 and abs(a-111.545)<.05:
                C[key] = i+1
                break
    return C

def profile(C,tau):
    best = np.min(C,axis=1)
    ratios = np.full_like(C,np.inf,dtype=float)
    good = np.isfinite(best)
    ratios[good] = C[good]/best[good,None]
    return np.array([(ratios<=t).mean(axis=0) for t in tau])
