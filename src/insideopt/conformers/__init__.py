"""Notebook implementations. Regenerate with tools/sync_library.py."""

import numpy as np
from scipy import constants as const
from pyscf import ao2mo
from pyscf.data.nist import BOHR
from insideopt.engines import electronic

# Chapter 31

def dfe(angle):
    # F C C F H H H H
    points = []
    for side,phi in [(-1,0.),(1,np.deg2rad(angle))]:
        c = np.array([side*.765,0.,0.])
        points.append(c)
        for k,r in enumerate([1.38,1.09,1.09]):
            t = phi+k*2*np.pi/3
            v = np.array([side,np.sqrt(8)*np.cos(t),np.sqrt(8)*np.sin(t)])/3
            points.append(c+r*v)
    return np.array(points)[[1,0,4,5,2,3,6,7]]/BOHR

def torsion(x):
    f,c,d,h = x[:4]
    e = (d-c)/np.linalg.norm(d-c)
    u = f-c-e*(e@(f-c))
    v = h-d-e*(e@(h-d))
    return np.rad2deg(np.arctan2(e@np.cross(u,v),u@v))

def field_dfe(x):
    mf = electronic(x,"FCCFHHHH",basis="sto-3g")
    return mf.e_tot,mf.nuc_grad_method().kernel().ravel()

def wrap(a):
    return (a+180)%360-180

def circular_minima(E):
    return np.flatnonzero((E<np.roll(E,1))&(E<np.roll(E,-1)))

# Chapter 32

R = const.R/4184  # kcal per mole per kelvin

def moments(x,m):
    z = x-np.average(x,axis=0,weights=m)
    A = (z.T*m)@z
    return np.linalg.eigvalsh(np.trace(A)*np.eye(3)-A)*const.u*const.physical_constants["Bohr radius"][0]**2

def thermal(freq,I,T,sym=2,cut=0.):
    if min(freq)<=0 or T<=0 or min(I)<=0:
        raise ValueError("Need a nonlinear minimum and positive temperature")
    theta = const.h*const.c*100*freq/const.k
    zpe = .5*R*sum(theta)
    u = np.maximum(theta,const.h*const.c*100*cut/const.k)/T
    vib = R*T*np.log(-np.expm1(-u)).sum()
    logq = .5*np.log(np.pi)-np.log(sym)+.5*np.log(8*np.pi**2*const.k*T*I/const.h**2).sum()
    return np.array([zpe,vib,-R*T*logq])

# Chapter 33

def correlation(mf):
    mask = mf.mo_occ>0
    O,V = mf.mo_coeff[:,mask],mf.mo_coeff[:,~mask]
    eo,ev = mf.mo_energy[mask],mf.mo_energy[~mask]
    diff = eo[:,None]-ev
    denom = diff[:,:,None,None]+diff[None,None,:,:]
    G = ao2mo.general(mf.mol,(O,V,O,V),compact=False).reshape(denom.shape)
    assert denom.max()<0
    return np.sum(G*(2*G-G.transpose(0,3,2,1))/denom)

def populations(G,counts,T):
    G = np.asarray(G,dtype=float)
    counts = np.asarray(counts,dtype=float)
    if T<=0 or G.shape!=counts.shape or np.any(counts<=0):
        raise ValueError("Positive temperature and one positive multiplicity per energy")
    z = np.log(counts)-(G-G.min())/(R*T)
    weights = np.exp(z-z.max())
    return weights/weights.sum()

def fraction(gap,T,n=2):
    return populations([gap,0.],[n,1],T)[0]
