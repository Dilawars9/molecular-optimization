"""Notebook implementations. Regenerate with tools/sync_library.py."""

import numpy as np
from insideopt.engines import electronic
from insideopt.coordinates import chain, internal, inverse, difference, backtransform
from insideopt.hessians import springs

# Chapter 14

def minimize_geometry(x,symbols="HOOH",defs=chain,fixed=(),tol=3e-6,limit=60):
    x = np.array(x,dtype=float,copy=True)
    fixed = tuple(fixed)
    if x.shape != (len(symbols),3) or any(i not in range(len(defs)) for i in fixed):
        raise ValueError("Check atom count and frozen indices")
    q,B = internal(x,defs)
    free = np.array([i for i in range(len(q)) if i not in fixed],dtype=int)
    if len(q)!=x.size-6 or np.linalg.matrix_rank(B,tol=1e-10*np.linalg.norm(B,2))!=len(q) or not free.size:
        raise ValueError("Choose independent coordinates for a nonlinear molecule")
    locked = q.copy()
    H = np.diag(1/springs(x,defs,symbols)[free])
    mf = electronic(x,symbols)
    gx = mf.nuc_grad_method().kernel().ravel()
    calls,skips,history = 1,0,[]
    for iteration in range(limit+1):
        gq = inverse(B).T@gx
        g = gq[free]
        history.append(dict(x=x.copy(),q=q.copy(),energy=mf.e_tot,gx=gx,
                            gq=gq,calls=calls,skips=skips))
        if np.max(abs(g)) < tol and (fixed or np.max(abs(gx)) < tol):
            return history
        if iteration==limit:
            break
        p = -H@g
        # A single scale factor preserves descent while respecting all caps.
        caps = np.array([.15 if len(ids)==2 else .25 for ids in defs])[free]
        p /= max(1.,np.max(abs(p)/caps))
        if g@p >= 0:
            raise ArithmeticError("No descent direction")
        for j in range(20):
            target = locked.copy()
            target[free] = q[free]+p*2.**(-j)
            trial,inner,ok = backtransform(x,target,defs)
            if not ok:
                continue
            qt,Bt = internal(trial,defs)
            if np.linalg.matrix_rank(Bt,tol=1e-10*np.linalg.norm(Bt,2))!=len(q):
                continue
            s = difference(qt,q,defs)[free]
            if g@s >= 0:
                continue
            mt = electronic(trial,symbols)
            calls += 1
            if mt.e_tot <= mf.e_tot+1e-4*(g@s):
                break
        else:
            raise RuntimeError("Line search exhausted")
        gt_cart = mt.nuc_grad_method().kernel().ravel()
        gt = (inverse(Bt).T@gt_cart)[free]
        y = gt-g
        if s@y > 1e-9*np.linalg.norm(s)*np.linalg.norm(y):
            rho = 1/(s@y)
            V = np.eye(len(g))-rho*np.outer(s,y)
            H = V@H@V.T+rho*np.outer(s,s)
            H = (H+H.T)/2
            np.linalg.cholesky(H)
        else:
            skips += 1
        history[-1].update(halvings=j,inner=len(inner)-1,step=s.copy())
        x,q,B,mf,gx = trial,qt,Bt,mt,gt_cart
    raise RuntimeError("Optimization failed to reach the gradient threshold")

# Chapter 20

def truncated_cg(action,g,radius,tol=1e-7):
    if radius<=0:
        raise ValueError("Positive radius required")
    x = np.zeros_like(g)
    r = g.copy()
    p = -r
    if np.linalg.norm(r)<=tol:
        return x,"stationary",0
    for k in range(len(g)):
        Ap = action(p)
        c = p@Ap
        if c<=0 or np.linalg.norm(x+(r@r/c)*p)>=radius:
            b = x@p
            tau = (-b+np.sqrt(b*b+(p@p)*(radius**2-x@x)))/(p@p)
            return x+tau*p,("curvature" if c<=0 else "boundary"),k+1
        alpha = (r@r)/c
        x += alpha*p
        new = r+alpha*Ap
        if np.linalg.norm(new)<tol:
            return x,"residual",k+1
        p = -new+(new@new)/(r@r)*p
        r = new
    return x,"dimension",len(g)

# Chapter 22

def bfgs(oracle,start,metric,budget=24,target=1e-5):
    q,D = start.copy(),metric.copy()
    e,g = oracle(q)
    log = [(q,e,g,True)]
    while len(log)<budget and np.linalg.norm(g)>target:
        p = -D@g
        p /= max(1.,np.linalg.norm(p)/.35)
        while len(log)<budget:
            z = q+p
            ez,gz = oracle(z)
            ok = ez<=e+1e-4*g@p
            log.append((z,ez,gz,ok))
            if ok:
                y = gz-g
                if y@p>1e-12:
                    L = np.eye(len(q))-np.outer(p,y)/(p@y)
                    D = L@D@L.T+np.outer(p,p)/(p@y)
                q,e,g = z,ez,gz
                break
            p *= .5
    return (q,e,g),log

# Chapter 31

def descend(start,oracle,tol=5e-6):
    x = start.copy()
    D = 2*np.eye(x.size)
    e,g = oracle(x)
    log = [(x,e,np.max(abs(g)))]
    for k in range(65):
        if max(abs(g))<tol:
            return log
        s = -D@g
        s /= max(1.,np.linalg.norm(s)/.24)
        for _ in range(16):
            z = x+s.reshape(x.shape)
            ez,gz = oracle(z)
            if ez<=e+1e-4*g@s:
                break
            s /= 2
        else:
            raise RuntimeError("Line search failed")
        y = gz-g
        if s@y>1e-12:
            V = np.eye(x.size)-np.outer(s,y)/(s@y)
            D = V@D@V.T+np.outer(s,s)/(s@y)
        x,e,g = z,ez,gz
        log.append((x,e,np.max(abs(g))))
    raise RuntimeError("Optimization budget exhausted")
