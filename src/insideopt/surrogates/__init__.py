"""Notebook implementations. Regenerate with tools/sync_library.py."""

import numpy as np
from itertools import product

# Chapter 21

def block(x,y,ell=.85,sigma=.18):
    a = (x-y)/ell**2
    k = sigma**2*np.exp(-.5*(x-y)@a)
    B = np.empty((len(x)+1,len(y)+1))
    B[0,0],B[0,1:],B[1:,0] = 1.,a,-a
    B[1:,1:] = np.eye(len(x))/ell**2-np.outer(a,a)
    return k*B

def posterior(data,ell=.85,noise=2e-6):
    X = [rec[0] for rec in data]
    center,e0,_ = data[0]
    def prior(q):
        d = q-center
        return np.r_[e0+.15*(d@d),.3*d]
    K = np.block([[block(x,y,ell) for y in X] for x in X])
    obs = np.concatenate([np.r_[e,g]-prior(q) for q,e,g in data])
    L = np.linalg.cholesky(K+noise**2*np.eye(len(K)))
    alpha = np.linalg.solve(L.T,np.linalg.solve(L,obs))
    def predict(q):
        B = np.hstack([block(q,x,ell) for x in X])
        mean = prior(q)+B@alpha
        z = np.linalg.solve(L,B[0])
        sd = np.sqrt(max(0.,block(q,q,ell)[0,0]-z@z))
        return mean[0],mean[1:],sd
    return predict

def gp_search(oracle,start,budget=24,ell=.85,target=1e-5):
    q = start.copy()
    e,g = oracle(q)
    data,trace = [(q,e,g)],[]
    radius = .28
    while len(data)<budget and np.linalg.norm(g)>target:
        model = posterior(data,ell)
        z = q.copy()
        for _ in range(35):
            m,d,_ = model(z)
            u = z-d
            u = q+(u-q)/max(1.,np.linalg.norm(u-q)/radius)
            if np.linalg.norm(u-z)<1e-8:
                break
            z = u
        pred = model(q)[0]-model(z)[0]
        if pred<1e-13:
            z = q-g*min(1.,radius/np.linalg.norm(g))
            pred = g@(q-z)
        ez,gz = oracle(z)
        data.append((z,ez,gz))
        ratio = (e-ez)/pred
        trace.append((q,z,radius,ratio,model(z)[2],np.linalg.norm(g)))
        if ratio<.25:
            radius *= .5
        elif ratio>.75:
            radius = min(.45,1.5*radius)
        if ratio>.1:
            q,e,g = z,ez,gz
    return (q,e,g),data,trace

# Chapter 22

def features(x,degree=4):
    pairs = [(0,1),(0,2),(1,2)]
    R = np.array([x[i]-x[j] for i,j in pairs])
    r = np.linalg.norm(R,axis=1)
    B = np.zeros((3,3,3))
    for k,(i,j) in enumerate(pairs):
        B[k,i],B[k,j] = R[k]/r[k],-R[k]/r[k]
    z = (r-np.array([1.8,1.8,3.]))/.6
    values,rows = [],[]
    for a,b,c in product(range(degree+1),repeat=3):
        if a>b or a+b+c>degree:
            continue
        value,row = 0.,np.zeros(3)
        for powers in [(a,b,c),(b,a,c)]:
            p = np.array(powers)
            value += .5*np.prod(z**p)
            for k in range(3):
                if p[k]:
                    lower = p.copy()
                    lower[k] -= 1
                    row[k] += .5*p[k]*np.prod(z**lower)
        values.append(value)
        rows.append(row)
    return np.array(values),np.array(rows)@B.reshape(3,9)/.6

def fit_pes(samples,weight=.25,ridge=1e-7):
    offset = samples[0][1]
    design,targets = [],[]
    for x,e,g in samples:
        phi,J = features(x)
        design.append(np.vstack([phi,weight*J.T]))
        targets.append(np.r_[e-offset,weight*g])
    A,y = np.vstack(design),np.concatenate(targets)
    n = A.shape[1]
    beta = np.linalg.lstsq(np.vstack([A,np.sqrt(ridge)*np.eye(n)]),
                           np.r_[y,np.zeros(n)],rcond=None)[0]
    def potential(x):
        phi,J = features(x)
        return offset+phi@beta,J.T@beta
    return potential
