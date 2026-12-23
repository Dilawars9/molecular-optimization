"""Notebook implementations. Regenerate with tools/sync_library.py."""

import numpy as np
from pyscf import gto, tdscf
from pyscf.data.nist import BOHR
from insideopt.engines import electronic

# Chapter 24

def formal(r=1.22,height=.18):
    return np.array([[0.,0.,0.],[0.,0.,r],[.94,height,-.57],[-.94,height,-.57]])/BOHR

def excited(x,n=4):
    mf = electronic(x,"COHH")
    td = tdscf.TDA(mf)
    A,_ = td.get_ab()
    no,nv = A.shape[:2]
    w,Z = np.linalg.eigh(A.reshape(no*nv,no*nv))
    if w[0]<=0 or n>len(w):
        raise RuntimeError("Check reference stability and root count")
    td.nstates,td.e = n,w[:n]
    td.xy = [(z.reshape(no,nv)/np.sqrt(2),0) for z in Z.T[:n]]
    return td

def transition(td):
    mf = td._scf
    O,V = mf.mo_coeff[:,mf.mo_occ>0],mf.mo_coeff[:,mf.mo_occ==0]
    return np.array([np.sqrt(2)*O@X@V.T for X,Y in td.xy])

def overlaps(left,right):
    S = gto.intor_cross("int1e_ovlp",left.mol,right.mol)
    return np.einsum("iab,ac,bd,jcd->ij",transition(left),S,S,transition(right),optimize=True)

def total_gradient(td,index=0):
    engine = td.nuc_grad_method()
    engine.cphf_conv_tol = 1e-8
    return engine.kernel(state=index+1).ravel()

# Chapter 25

def surface(v):
    td = excited(v.reshape(4,3),2)
    if td.e[1]-td.e[0]<.03:
        raise RuntimeError("Check state identity before continuing")
    return td._scf.e_tot+td.e[0],total_gradient(td)

def pyramid(x):
    c,o,h,k = x
    axis = (o-c)/np.linalg.norm(o-c)
    mid = (h+k)/2-c
    return np.linalg.norm(mid-axis*(mid@axis))*BOHR
