"""Notebook implementations. Regenerate with tools/sync_library.py."""

import numpy as np
from pyscf.data.nist import BOHR
from insideopt.intersections import triangle
ink, sea, rust = "#172f49", "#007f7b", "#c34431"

# Chapter 16

def draw(ax,x):
    # Put C at the origin and CN on the horizontal axis for display only.
    h,c,n = x*BOHR
    d = np.linalg.norm(n-c)
    t = (h-c)@(n-c)/d
    z = np.sqrt(max(0.,(h-c)@(h-c)-t*t))
    for a,b in [(0,d),(t,0),(t,d)]:
        if a==0 and b==d:
            ax.plot([0,d],[0,0],color=ink,lw=4)
        else:
            ax.plot([t,b],[z,0],color="#98aabe",ls="--",lw=1.5)
    for r,s,label,color in [(0,0,"C",ink),(d,0,"N",sea),(t,z,"H",rust)]:
        ax.scatter(r,s,s=540,color=color,zorder=4)
        ax.text(r,s,label,color="white",ha="center",va="center",zorder=5)
    ax.set(aspect="equal",xlim=(-1.46,2.6),ylim=(-.5,1.78))
    ax.axis("off")

# Chapter 26

def draw_triangle(ax,q):
    xy = triangle(q)[:,:2]*BOHR
    ax.plot(*xy[[0,1,2,0]].T,color=ink,lw=2)
    for k,r in enumerate(xy):
        ax.scatter(*r,s=440,color=[ink,sea,rust][k],zorder=3)
        ax.text(*r,f"H{k+1}",color="white",ha="center",va="center",zorder=4)
    ax.set(aspect="equal",xlim=(-.35,1.95),ylim=(-.35,1.72))
    ax.axis("off")
