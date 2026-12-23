"""Notebook implementations. Regenerate with tools/sync_library.py."""

import numpy as np

# Chapter 20

def derivatives(mf):
    g = mf.nuc_grad_method().kernel().ravel()
    T = mf.Hessian().kernel()
    H = T.transpose(0,2,1,3).reshape(g.size,g.size)
    assert np.max(abs(H-H.T)) < 1e-5
    return g,(H+H.T)/2

def difference_product(gradient,x,v,h):
    length = np.linalg.norm(v)
    if length==0:
        return np.zeros_like(v)
    dx = (h/length)*v.reshape(x.shape)
    return length*(gradient(x+dx)-gradient(x-dx))/(2*h)
