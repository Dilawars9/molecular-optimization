"""Notebook implementations. Regenerate with tools/sync_library.py."""

import numpy as np
from functools import lru_cache
from itertools import combinations
from pyscf import gto, ao2mo, fci, scf

# Chapter 26

def lowdin(mol):
    s,U = np.linalg.eigh(mol.intor_symmetric("int1e_ovlp"))
    if min(s)<1e-8:
        raise ValueError("Nearly dependent AO basis")
    C = (U/np.sqrt(s))@U.T
    h = C.T@scf.hf.get_hcore(mol)@C
    eri = ao2mo.kernel(mol,C)
    return C,h,eri

def triangle(q):
    a,b,c = q
    u = (a*a+b*b-c*c)/(2*a)
    if min(q)<=0 or b*b<=u*u:
        raise ValueError("Invalid triangle")
    return np.array([[0.,0.,0.],[a,0.,0.],[u,np.sqrt(b*b-u*u),0.]])

def h3(q):
    mol = gto.M(atom=list(zip("HHH",triangle(q))),unit="Bohr",
                basis="sto-3g",spin=1,verbose=0)
    C,h,eri = lowdin(mol)
    addr,H = fci.direct_spin1.pspace(h,eri,3,(2,1),np=9)
    order = np.argsort(addr)
    E,V = np.linalg.eigh(H[np.ix_(order,order)])
    return E+mol.energy_nuc(),V,mol,C

def link(left,right):
    _,V,a,C = left
    _,W,b,D = right
    S = C.T@gto.intor_cross("int1e_ovlp",a,b)@D
    pairs = list(combinations(range(3),2))
    alpha = np.array([[np.linalg.det(S[np.ix_(i,j)]) for j in pairs] for i in pairs])
    return V[:,:2].T@np.kron(alpha,S)@W[:,:2]

basis = np.array([[1,1,1],[2,-1,-1],[0,1,-1]],dtype=float)

def local(q,ref):
    here = h3(q)
    L,s,Rt = np.linalg.svd(link(ref,here))
    if min(s)<.8:
        raise ValueError("Reference subspace lost")
    O = L@Rt
    H = (O*here[0][:2])@O.T
    return np.array([np.trace(H)/2,(H[0,0]-H[1,1])/2,H[0,1]])

def jacobian(fun,q,h=2e-4):
    return np.column_stack([(fun(q+h*v)-fun(q-h*v))/(2*h) for v in np.eye(len(q))])

# Chapter 27

def seam_search(start,ref):
    q = start.copy()
    fun = lambda z: local(z,ref)
    log = []
    for k in range(14):
        e,a,b = fun(q)
        J = jacobian(fun,q)
        A = J[1:]
        _,s,V = np.linalg.svd(A)
        assert s[-1]>1e-4
        t = V[-1]
        normal = np.linalg.lstsq(A,-np.array([a,b]),rcond=None)[0]
        slope = J[0]@t
        h = .002
        curv = (fun(q+h*t)[0]+fun(q-h*t)[0]-2*e)/h**2
        log.append((q,e,2*np.hypot(a,b),abs(slope),curv))
        if log[-1][2]<1e-7 and abs(slope)<1e-6:
            return log
        step = normal-t*(slope/max(curv,.02))
        q = q+step/max(1.,np.linalg.norm(step)/.25)
    raise RuntimeError("Crossing did not converge")

# Chapter 28

def loop_sign(edges):
    return int(np.prod(np.sign(edges)))

def transported(edges):
    phases = np.r_[1.,np.cumprod(np.sign(edges[:-1]))]
    return phases*edges*np.roll(phases,-1)

# Chapter 29

def methylene(q):
    r,s,a = q
    u,v = np.sin(a/2),np.cos(a/2)
    return np.array([[0.,0.,0.],[r*u,0,r*v],[-s*u,0,s*v]])

@lru_cache(maxsize=1024)
def spin_energies(key):
    mol = gto.M(atom=list(zip("CHH",methylene(key))),basis="sto-3g",unit="Bohr",verbose=0)
    C,h,eri = lowdin(mol)
    n = mol.nao
    results = []
    for solver,ne,target in [(fci.direct_spin0,(4,4),0.),(fci.direct_spin1,(5,3),2.)]:
        size = [fci.cistring.num_strings(n,k) for k in ne]
        seed = np.random.default_rng(34).normal(size=size)
        if target==0:
            seed = seed+seed.T
        engine = solver.FCISolver()
        engine.conv_tol,engine.max_cycle,engine.max_space = 1e-12,160,42
        engine.pspace_size = 0
        e,ci = engine.kernel(h,eri,n,ne,ci0=seed/np.linalg.norm(seed),ecore=mol.energy_nuc())
        if not engine.converged:
            raise RuntimeError("FCI residual unconverged")
        s2 = fci.spin_op.spin_square0(ci,n,ne)[0]
        if abs(s2-target)>1e-6:
            raise RuntimeError(("Wrong spin",s2))
        results.append(e)
    return np.array(results)

def levels(q):
    return spin_energies(tuple(q))

def gap(q):
    return np.diff(levels(q))[0]

def crossing(r,tol=1e-7):
    def value(t):
        return gap([r,r,t])
    a,b = np.deg2rad([60.,106.])
    fa,fb = value(a),value(b)
    if fa*fb>=0:
        raise ValueError("Find a sign-changing bracket")
    log = []
    for it in range(50):
        c = (a+b)/2
        fc = value(c)
        log.append((a,b,c,fc))
        if abs(fc)<tol:
            return np.array([r,r,c]),log
        if fc*fa>0:
            a,fa = c,fc
        else:
            b,fb = c,fc
    raise RuntimeError("Gap tolerance not reached")

# Chapter 30

def fields(q):
    s,t = levels(q)
    return np.array([(s+t)/2,t-s])

def constrained(q0,h=.001):
    q = q0.copy()
    log = []
    for it in range(12):
        f,c = fields(q)
        g,n = jacobian(fields,q,h)
        Z = np.linalg.svd(n[None,:])[2][1:].T
        lam = -(g@n)/(n@n)
        def lag(z):
            return np.array([1.,lam])@fields(z)
        H = np.empty((3,3))
        for i,u in enumerate(h*np.eye(3)):
            for j,v in enumerate(h*np.eye(3)):
                if j<=i:
                    H[i,j] = H[j,i] = (lag(q+u+v)-lag(q+u-v)-lag(q-u+v)+lag(q-u-v))/(4*h*h)
        d = np.linalg.eigvalsh(Z.T@H@Z)
        log.append((q,f,c,np.linalg.norm(Z.T@g),lam,d))
        if abs(c)<2e-7 and log[-1][3]<2e-6:
            return log
        p = -n*c/(n@n)
        z = np.linalg.solve(Z.T@H@Z,-Z.T@(g+H@p))
        step = p+Z@z
        q = q+step/max(1.,np.linalg.norm(step)/.16)
    raise RuntimeError("Crossing search failed")
