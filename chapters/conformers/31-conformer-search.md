# 31 · Searching conformers of 1,2-difluoroethane

[← 30](../excited-states/30-minimum-energy-crossing.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 32](../conformers/32-thermochemistry.md)  |  Helpful first [07](../classical-optimization/07-quasi-newton.md) · [09](../molecular-optimization/09-molecular-coordinates.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/31-conformer-search.ipynb) · [Notebook](../../notebooks/31-conformer-search.ipynb)

**How many distinct conformers do we have after optimizing a set of guesses?** Generate a periodic FCCF scan of 1,2-difluoroethane, detect local wells on the circle and release every Cartesian coordinate in three separate minimizations. Test a deduplication rule that can silently lose a physical multiplicity.

## 1 · Choose a molecular representation

Label the atoms F, C, C, F, H, H, H, H. Keep atom indices fixed throughout each optimization. The final mirror comparison explicitly matches equivalent hydrogens. Put the CC bond along the first axis. Around each carbon arrange one F and two H substituents at azimuths $t,t+2\pi/3,t+4\pi/3$. A unit substituent vector pointing toward the left or right end is

```math
u_\pm(t)=\tfrac13(\pm1,\sqrt8\cos t,\sqrt8\sin t).
```

Its dot product with the inward CC direction is $-1/3$. Two substituent vectors on one end have dot product $(1+8\cos(2\pi/3))/9=-1/3$. The seed is therefore tetrahedral at each carbon. We use CC 1.53 Å, CF 1.38 Å and CH 1.09 Å, then allow every distance to relax.

## 2 · Measure the angle independently

Let $e$ point from the first carbon to the second. Project the two fluorine bond vectors onto the plane normal to $e$, giving $u$ and $v$. Then

```math
\phi=\mathrm{atan2}\left[e^T(u\times v),u^Tv\right].
```

The common factor $\lVert u\rVert\lVert v\rVert$ cancels. A signed angle distinguishes opposite twists. Compare differences modulo 360 degrees because the anti geometry can be printed at either boundary. The construction would become singular for a CF bond parallel to the CC axis.

```python
import os, sys, subprocess, io
os.environ["OMP_NUM_THREADS"] = "1"
if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "pyscf==2.15.0", "ipywidgets>=8"])

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display
import ipywidgets as widgets
import pyscf
from pyscf import gto, scf
from pyscf.data.nist import BOHR  # angstrom per bohr

ink, sea, rust, gold = "#172f49", "#007f7b", "#c34431", "#cc880e"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#aabac9", "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.labelcolor": ink,
                     "text.color": ink, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e7ecf0", "legend.frameon": False,
                     "lines.linewidth": 2, "font.size": 10})
np.set_printoptions(precision=7, suppress=True)
print("PySCF", pyscf.__version__, " |  NumPy", np.__version__)

def show(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=135, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    display(Image(data=buf.getvalue()))

def explore(draw, **controls):
    # Save a readable default frame even in viewers without a widget kernel.
    if os.environ.get("MO_BATCH") == "1" or "ipykernel" not in sys.modules:
        show(draw(**{k: c.value for k, c in controls.items()}))
        return
    out = widgets.Output()
    def update(change=None):
        with out:
            out.clear_output(wait=True)
            show(draw(**{k: c.value for k, c in controls.items()}))
    for control in controls.values():
        control.observe(update, names="value")
    display(widgets.VBox([*controls.values(), out]))
    update()

from functools import lru_cache
from scipy import constants as const
kcal = const.physical_constants["Hartree energy"][0]*const.N_A/4184
def electronic(x,symbols="HCN",charge=0,basis="6-31g(d)"):
    mol = gto.M(atom=list(zip(symbols,x)),unit="Bohr",basis=basis,
                charge=charge,spin=0,verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol,mf.conv_tol_grad,mf.max_cycle = 1e-11,1e-7,100
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF failed. Inspect the geometry and electronic state.")
    return mf

def derivatives(mf):
    g = mf.nuc_grad_method().kernel().ravel()
    T = mf.Hessian().kernel()
    H = T.transpose(0,2,1,3).reshape(g.size,g.size)
    assert np.max(abs(H-H.T)) < 1e-5
    return g,(H+H.T)/2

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

angles = np.arange(-180,180,15)
assert max(abs(wrap(torsion(dfe(a))-a)) for a in angles)<1e-8
print("Unwrapped difference",179-(-179),"short difference",wrap(179-(-179)))
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
Unwrapped difference 358 short difference -2
```

## 3 · Locate candidate wells on a periodic grid

A rigid scan answers how the electronic energy varies when all coordinates except the chosen torsion stay at their seed values. At each grid point calculate RHF/STO-3G with nuclear repulsion. A strict local minimum on a periodic array must be lower than its left and right neighbors modulo the number of samples. Include −180 degrees once. Duplicating its equivalent +180 endpoint would defeat a strict inequality at the boundary.

Local minima on the grid supply guesses. A narrow basin between samples can escape detection, and a rigid scan can give a different order from a relaxed one. The single central rotor makes this a controlled conformer-search example.

```python
def circular_minima(E):
    return np.flatnonzero((E<np.roll(E,1))&(E<np.roll(E,-1)))

energy = np.array([electronic(dfe(t),"FCCFHHHH",basis="sto-3g").e_tot for t in angles])
seeds = circular_minima(energy)
print("Candidate angles",angles[seeds])
print("Rigid excesses / kcal mol^-1",(energy[seeds]-energy.min())*kcal)
assert len(seeds)==3 and 0 in seeds
```

```text
Candidate angles [-180  -75   75]
Rigid excesses / kcal mol^-1 [0.2432491 0.        0.       ]
```

## 4 · View down the carbon bond

Look along the CC direction. The fluorines have the longest projected bonds. The offset at the center of the drawing distinguishes front and rear groups. Compare eclipsed, gauche and anti geometries. The curve connects discrete energy samples. Rotating this slider does not relax the molecule.

```python
def newman(ax,x):
    for center,group,col,offset in [(2,[3,6,7],rust,.26),(1,[0,4,5],ink,.03)]:
        for j in group:
            v = (x[j]-x[center])[1:]*BOHR
            unit = v/np.linalg.norm(v)
            ax.plot(*np.array([offset*unit,v]).T,color=col,lw=3)
            ax.text(*(v+.15*unit),"F" if j in (0,3) else "H",color=col,ha="center",va="center",weight="bold")
    ax.add_patch(plt.Circle((0,0),.26,fill=False,color=rust))
    ax.scatter(0,0,s=75,color=ink)
    ax.set(xlim=(-1.65,1.65),ylim=(-1.65,1.65),aspect="equal")
    ax.axis("off")

def panel(index):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    newman(ax,dfe(angles[index]))
    ax.set_title(f"FCCF {angles[index]}°  ·  rear group in red")
    y = (energy-min(energy))*kcal
    bx.plot(np.r_[angles,180],np.r_[y,y[0]],"o-",color=sea,ms=3)
    bx.scatter(angles[seeds],y[seeds],s=65,color=ink)
    bx.scatter(angles[index],y[index],color=rust,s=95,zorder=4)
    bx.set(title="Rigid rotation",xlabel="FCCF / degrees",ylabel="Excess / (kcal/mol)")
    return fig

explore(panel,index=widgets.IntSlider(min=0,max=len(angles)-1,value=int(seeds[-1]),description="Rotamer",continuous_update=False))
```

![Newman-style projection of the selected difluoroethane rotamer alongside its periodic rigid energy profile.](../../figures/31-conformer-search-1.png)

## 5 · Release all 24 Cartesian variables

Use the inverse BFGS update from Chapter 07 with a fresh model for each well. The initial inverse matrix is twice the identity. A maximum displacement of 0.24 bohr limits the norm of the entire Cartesian move. After solving for $p=-Dg$, backtrack until

```math
E(x+p)\le E(x)+10^{-4} g^T p.
```

For a gradient difference $y$ and positive $p^Ty$, define $V=I-py^T/(p^Ty)$ and update $D$ to $VDV^T+pp^T/(p^Ty)$. Every accepted move therefore contributes a secant observation. The stopping criterion uses the largest **Cartesian gradient component**. A small torsion change alone does not certify relaxed stretches.

This is the slowest step of this chapter. Every trial uses a new electronic gradient. The output contains accepted points, so its length alone cannot measure total cost.

```python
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

runs = [descend(dfe(angles[j]),field_dfe) for j in seeds]
ends = [run[-1] for run in runs]
for j,path in zip(seeds,runs):
    x,e,norm = path[-1]
    print(f"{angles[j]:4} → {torsion(x):9.4f}°  {len(path)-1:2} moves  E {e:.10f}  residual {norm:.2e}")
assert all(row[2]<5e-6 for row in ends)
assert abs(ends[1][1]-ends[2][1])<1e-8 and torsion(ends[1][0])*torsion(ends[2][0])<0
```

```text
-180 →  180.0000°  13 moves  E -273.1982530032  residual 8.64e-07
 -75 →  -70.7548°  28 moves  E -273.1987771688  residual 3.62e-07
  75 →   70.7548°  28 moves  E -273.1987771688  residual 1.56e-07
```

## 6 · Compare the trajectories

Plot signed changes relative to each initial torsion using the periodic difference. Monitor the energy release from each starting geometry. The two mirror-related runs can lie directly on top of one another in energy even when their signed angular changes differ.

```python
fig,(ax,bx) = plt.subplots(1,2,figsize=(10.3,3.7),layout="constrained")
for path,j,col in zip(runs,seeds,[ink,rust,sea]):
    ax.plot([wrap(torsion(x)-angles[j]) for x,e,n in path],color=col,label=f"{angles[j]}°")
    bx.plot([(e-path[0][1])*kcal for x,e,n in path],color=col)
ax.set(title="Structural relaxation",xlabel="Accepted update",ylabel="Change in FCCF / degrees")
ax.legend()
bx.set(title="Energy release",xlabel="Accepted update",ylabel="ΔE / (kcal/mol)")
show(fig)
```

![Torsion changes and electronic relaxation from three independently optimized difluoroethane guesses.](../../figures/31-conformer-search-2.png)

## 7 · Worked failure · deduplication can erase multiplicity

A pairwise distance matrix $D_{ij}=\lVert x_i-x_j\rVert$ is unchanged by any orthogonal transformation, including reflection. Reflection also exchanges the two equivalent H atoms on each carbon in our azimuth convention. Keep labels fixed within each trajectory and apply this known permutation only for the comparison. Equal distance matrices with matched labels cannot distinguish our two gauche orientations. The scalar triple product in the signed torsion changes sign under reflection. For a thermodynamic calculation in an achiral environment, keep both entries or group them with multiplicity two.

```python
def distances(x):
    return np.linalg.norm(x[:,None]-x[None,:],axis=2)*BOHR

a,b = ends[1][0],ends[2][0]
print("Before matching equivalent H atoms / Å",np.max(abs(distances(a)-distances(b))))
b = b[[0,1,2,3,5,4,7,6]]
print("After matching equivalent H atoms / Å",np.max(abs(distances(a)-distances(b))))
print("Separation in signed angle",abs(wrap(torsion(a)-torsion(b))))
print("Gauche minus anti / kcal mol^-1",(ends[1][1]-ends[0][1])*kcal)
assert np.max(abs(distances(a)-distances(b)))<1e-4
assert abs(wrap(torsion(a)-torsion(b)))>90
```

```text
Before matching equivalent H atoms / Å 0.7139389361555981
After matching equivalent H atoms / Å 6.373292502637184e-07
Separation in signed angle 141.50966796101977
Gauche minus anti / kcal mol^-1 -0.3289188745102937
```

The search has found three stationary candidates. Gradient tests cannot distinguish a minimum from a symmetry-trapped saddle. Chapter 32 computes all eighteen vibrational modes for each distinct family. Chapter 33 asks whether the electronic energy ranking survives a change of basis and correlation model.

## Reading and source map

- [Franco et al. (2008)](https://doi.org/10.1021/ct800014w) examine conformational energetics of fluorinated and chlorinated ethane with correlated calculations. A minimal-basis scan serves here as an optimization experiment.
- [Grimme et al. (2021)](https://doi.org/10.1021/acs.jpca.1c00971) address structure ensembles and free energies for flexible molecules. Compare their sampling strategy with our exhaustive one-rotor grid.
- Inspect [PySCF RHF gradients](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/grad/rhf.py) and compare Chapter 13's fixed-torsion optimization with the rigid seeds and free minimizations used here.

---

[Minimum-energy crossing points](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/30-minimum-energy-crossing.md) · [From molecular Hessians to free energies](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/conformers/32-thermochemistry.md)