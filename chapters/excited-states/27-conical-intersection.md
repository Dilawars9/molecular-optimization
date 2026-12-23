# 27 · Optimizing a conical intersection

[← 26](../excited-states/26-branching-plane.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 28](../excited-states/28-geometric-phase.md)  |  Helpful first [10](../molecular-optimization/10-wilson-matrix.md) · [26](../excited-states/26-branching-plane.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/27-conical-intersection.ipynb) · [Notebook](../../notebooks/27-conical-intersection.ipynb)

**A zero gap is easy to find in equilateral H₃. Which point has the lowest energy along that seam?** Start from a scalene triangle and solve for three independent side lengths. Restore degeneracy while reducing the mean energy. Use symmetry only after optimization for an independent check.

## 1 · Define the local constrained problem

Take neutral H₃ with spin projection one half in STO-3G. Three real orthogonal spatial orbitals yield nine determinants in the two-alpha, one-beta sector. We diagonalize their Hamiltonian at every geometry. The side-length chart $q=(r_{12},r_{13},r_{23})$ in bohr represents all three shape coordinates of a nonlinear triangle.

A two-state matrix has a trace component and two independent traceless components,

```math
H=m I+\begin{bmatrix}a&b\\ b&-a\end{bmatrix},\qquad
\min_q m(q)\quad\mathrm{subject\ to}\quad c(q)=(a,b)^T=0.
```

The energy gap is $2\lVert c\rVert$. Directly differentiating its norm at zero is undefined. Using both smooth entries retains the two independent gap-opening directions. This construction assumes real electronic functions and a well-isolated pair.

## 2 · Evaluate both constraints from actual wavefunctions

The repeated implementation makes the notebook standalone. Orthogonalize the atomic orbitals symmetrically, build the full determinant Hamiltonian and include nuclear repulsion. For two geometries form all occupied overlap minors. The two-state overlap between the reference and current FCI columns has singular value decomposition $L\Sigma R^T$. Rotate the current diagonal energies by $LR^T$ to obtain a matrix in a locally consistent frame. Small singular values warn that the two-state subspaces no longer agree. The reference geometry fixes the frame. The optimization determines the seam energy independently.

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

from pyscf import ao2mo,fci
from itertools import combinations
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
basis /= np.linalg.norm(basis,axis=1)[:,None]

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

ref = h3(np.full(3,2.45))
start = np.array([2.31,2.11,2.20])
fun = lambda q:local(q,ref)
print("Initial mean and two constraints",fun(start))
print("Initial derivatives\n",jacobian(fun,start))
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
Initial mean and two constraints [-1.4045036  0.0270755 -0.0083781]
Initial derivatives
 [[-0.0144675 -0.0384636 -0.0260798]
 [ 0.1474676 -0.1182212 -0.0577979]
 [ 0.0286758  0.1276035 -0.1490452]]
```

## 3 · Split the displacement

Let $A=\partial c/\partial q$, $g=\nabla m$. To first order feasibility requires $Ap=-c$. There are two rows and three unknowns. The shortest restoring move solves a second constrained problem. For Lagrangian $\frac12 p^Tp+\lambda^T(Ap+c)$, stationarity gives $p=-A^T\lambda$. Substituting determines

```math
p_N=-A^T(AA^T)^{-1}c .
```

Use least squares instead of an explicit inverse. The remaining variable lies in the kernel of $A$. Its unit vector $t$ is the last right singular vector in the full SVD. Any first-order feasible move has form $p_N+t z$. At stationarity $t^Tg=0$; the normal component can be balanced by the constraint reactions.

## 4 · Choose the seam step

For a local Hessian $B$, expanding the quadratic in $z$ gives

```math
z=-\frac{t^T(g+B p_N)}{t^TBt}.
```

Our small solver approximates $B$ by curvature along the tangent only. The mixed term then vanishes because $p_N$ is orthogonal to $t$. Estimate the scalar curvature with the three-point energy stencil on the mean. A floor of 0.02 hartree per squared bohr prevents extreme steps. Cap the combined length at 0.25 bohr. A capped step only partially repairs the gap.

For a general curved seam the exact second-order test uses the Hessian of the Lagrangian. Here the equilateral seam is a straight line in side coordinates. Along that line all constraint second derivatives in its tangent vanish. We will check this specific geometry rather than assume the simplification transfers to another molecule.

```python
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

run = seam_search(start,ref)
print("step     mean / Eh         gap / Eh    tangent slope     curvature")
for i,(q,e,gap,slope,curv) in enumerate(run):
    print(f"{i:3} {e:16.10f} {gap:13.4e} {slope:14.4e} {curv:12.7f}")
qstar,estar,_,_,_ = run[-1]
print("Final three sides / bohr",qstar)
assert np.ptp(qstar)<1e-5 and run[-1][-1]>0
```

```text
step     mean / Eh         gap / Eh    tangent slope     curvature
  0    -1.4045036435    5.6684e-02     4.4022e-02    0.0867096
  1    -1.4136749382    3.2861e-02     2.5314e-02    0.0626115
  2    -1.4184486748    1.5477e-02     1.2077e-02    0.0439478
  3    -1.4202977402    3.4759e-03     3.0257e-03    0.0294543
  4    -1.4204643986    2.2249e-04     2.5356e-04    0.0244749
  5    -1.4204657295    1.5619e-06     2.4080e-06    0.0240050
  6    -1.4204657296    1.0740e-10     2.2819e-10    0.0240004
Final three sides / bohr [2.6987223 2.6987223 2.6987223]
```

## 5 · Read the diagnostics independently

A small gap can occur early on a high part of the seam. A small tangent slope can occur while the two states remain far apart. Monitor both residuals and the two individual energies. The gap and the projected slope have different units and different stopping tolerances.

```python
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
for sign,col,name in [(-1,sea,"Lower"),(1,rust,"Upper")]:
    ax.plot([(e+sign*d/2-estar)*1000 for q,e,d,g,h in run],"o-",color=col,label=name)
ax.set(title="States meet at the optimized seam",xlabel="Update",ylabel="Energy relative to crossing / mEh")
ax.legend()
for j,tol,col,label in [(2,1e-7,sea,"Gap"),(3,1e-6,rust,"Seam slope")]:
    bx.semilogy([row[j]/tol for row in run],"o-",color=col,label=label)
bx.axhline(1,color=ink,ls="--")
bx.set(title="Two stopping conditions",xlabel="Update",ylabel="Residual / tolerance")
bx.legend()
show(fig)
```

![Separate electronic energies and normalized convergence criteria on the H3 crossing search.](../../figures/27-conical-intersection-1.png)

## 6 · Follow a step in both spaces

Select an iteration to see the actual triangle and the proposed correction in the branching plane. The normal step predicted from the linear model points toward simultaneous satisfaction of both constraints. The next observed pair need not be zero because of nonlinear terms and the displacement cap.

```python
def draw_triangle(ax,q):
    xy = triangle(q)[:,:2]*BOHR
    ax.plot(*xy[[0,1,2,0]].T,color=ink,lw=2)
    for k,r in enumerate(xy):
        ax.scatter(*r,s=440,color=[ink,sea,rust][k],zorder=3)
        ax.text(*r,f"H{k+1}",color="white",ha="center",va="center",zorder=4)
    ax.set(aspect="equal",xlim=(-.35,1.95),ylim=(-.35,1.72))
    ax.axis("off")

components = np.array([fun(row[0])[1:] for row in run])*1000
def panel(index):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    q,e,d,g,h = run[index]
    draw_triangle(ax,q)
    ax.set_title(f"Iteration {index}  ·  mean side {q.mean()*BOHR:.3f} Å")
    bx.plot(*components.T,"o-",color=sea)
    bx.axhline(0,lw=1,color=ink)
    bx.axvline(0,lw=1,color=ink)
    bx.scatter(*components[index],color=rust,s=90,zorder=5)
    bx.set(title=f"Gap {d*1000:.4f} mEh",xlabel="Half diagonal difference / mEh",ylabel="Off-diagonal element / mEh")
    return fig

explore(panel,index=widgets.IntSlider(min=0,max=len(run)-1,value=2,description="Step",continuous_update=False))
```

![Selectable H3 geometries paired with the trajectory of the two signed gap coordinates.](../../figures/27-conical-intersection-2.png)

## 7 · Worked verification · use the symmetry we withheld

Evaluate a symmetric dilation independently of the overlap construction. The two lowest roots should remain degenerate. Along the normalized seam vector $t=(1,1,1)/\sqrt3$, both signs must raise the mean to second order. Check the finite-difference curvature against the optimizer and demonstrate a pair of directions that immediately lift the crossing.

```python
symmetric = np.full(3,qstar.mean())
def average(z):
    E = h3(z)[0]
    assert abs(E[1]-E[0])<1e-8
    return E[:2].mean()
for h in [.04,.02,.01]:
    em,ep = [average(symmetric+sign*h*basis[0]) for sign in [-1,1]]
    d2 = (em+ep-2*average(symmetric))/h**2
    print("Step",h,"two-sided curvature",d2)
    assert min(em,ep)>estar
assert abs(d2-run[-1][-1])<1e-4
for direction in basis[1:]:
    E = h3(symmetric+.01*direction)[0]
    print("Transverse gap / Eh",E[1]-E[0])
    assert E[0]<estar<E[1]
```

```text
Step 0.04 two-sided curvature 0.024007566909178824
Step 0.02 two-sided curvature 0.024002212307694393
Step 0.01 two-sided curvature 0.024000873737328732
Transverse gap / Eh 0.002326401676816303
Transverse gap / Eh 0.0023312197450406913
```

## 8 · What the result establishes

The result is a local minimum on the intersection seam in a finite basis. Transverse motion can lower the lower state. Classifying this structure with an ordinary single-surface minimum test would confuse two different variational problems. The result does not establish a global seam minimum over other state pairs. Chapter 28 will test what happens to a wavefunction transported around this point.

## Reading and source map

- [Bearpark, Robb and Schlegel (1994)](https://doi.org/10.1016/0009-2614(94)00433-1) develop a direct crossing search. Compare their projection with our explicit two-coordinate restoration.
- [Maeda, Ohno and Morokuma (2010)](https://doi.org/10.1021/ct1000268) discuss updating the branching plane. Our implementation instead uses local FCI determinant overlaps.
- Inspect [PySCF's FCI matrix construction](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/fci/direct_spin1.py) and [AO integrals](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/gto/mole.py) for the electronic ingredients.

---

[Constructing the branching plane](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/26-branching-plane.md) · [Transporting a state around an intersection](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/28-geometric-phase.md)