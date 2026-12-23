# 30 · Minimum-energy crossing points

[← 29](../excited-states/29-spin-crossing.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 31](../conformers/31-conformer-search.md)  |  Helpful first [13](../molecular-optimization/13-constrained-scans.md) · [29](../excited-states/29-spin-crossing.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/30-minimum-energy-crossing.ipynb) · [Notebook](../../notebooks/30-minimum-energy-crossing.ipynb)

**Equality of two energies is one scalar equation. Which other conditions define a minimum-energy crossing point (MECP)?** Revisit singlet and triplet methylene with independent CH stretches and a bend. Build a constrained Newton solver, examine a step that becomes less feasible and check the two independent tangent curvatures.

## 1 · Choose variables, metric and spin sectors

Let $q=(r_1,r_2,\theta)$ contain CH lengths in bohr and the HCH angle in radians. We work in the Euclidean norm of these numerical coordinates. Scaling the angle would change the projection and intermediate search trajectory. A regular stationary solution of the constrained problem is independent of an invertible change of variables.

Use all eight electrons in seven STO-3G spatial orbitals. Symmetric orthogonalization transforms the same integrals for both FCI calculations. Solve the singlet in the zero-projection sector and the triplet with spin projection one. Require the correct squared spin for each. This calculation assumes vanishing spin–orbit coupling. The crossing energy is a property of this finite basis.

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

from functools import lru_cache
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

def jacobian(fun,q,h=2e-4):
    return np.column_stack([(fun(q+h*v)-fun(q-h*v))/(2*h) for v in np.eye(len(q))])

q0,history = crossing(1.10/BOHR)
print("Fixed-length starting crossing",q0,levels(q0))
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
```

```text
Fixed-length starting crossing [2.0786987 2.0786987 1.3845989] [-38.4146745 -38.4146746]
```

## 2 · Derive the first-order conditions

Minimize the mean $f=(E_S+E_T)/2$ at zero signed gap $c=E_T-E_S$. On the seam either state gives the same energy. The mean treats both states symmetrically. Use $g=\nabla f$, $n=\nabla c$ and

```math
\mathcal L=f+\lambda c,\qquad
c=0,\qquad g+\lambda n=0.
```

Multiplication by $n^T$ gives $\lambda=-n^Tg/(n^Tn)$. The residual is $Pg$ with $P=I-nn^T/(n^Tn)$. A seam minimum can have large individual state gradients. Only their components along the seam must vanish.

The singular value decomposition of a one-row matrix $n^T$ gives two orthonormal null columns $Z$. Then $P=ZZ^T$ and the reduced stationarity residual is $\lVert Z^Tg\rVert$. A vanishing gap gradient would invalidate the regularity assumption. This example checks the gap gradient numerically.

```python
def pair(z):
    s,t = levels(z)
    return np.array([.5*(s+t),t-s])
g,n = jacobian(pair,q0,.001)
assert np.linalg.norm(n)>1e-3
P = np.eye(3)-np.outer(n,n)/(n@n)
print("Initial gap",gap(q0),"projected gradient",P@g)
assert np.linalg.norm(P@g)>.01 and np.linalg.norm(P@n)<1e-10
```

```text
Initial gap -3.08809333660065e-08 projected gradient [-0.072468  -0.072468  -0.0597174]
```

## 3 · Differentiate the constraint twice

Let $q(t)$ be a feasible curve with $q'(0)=v$. Differentiating the constraint twice yields $n^Tq''=-v^T H_c v$. At stationarity $g=-\lambda n$. Consequently

```math
\frac{d^2 f}{dt^2}=v^T H_f v+g^Tq''
=v^T(H_f+\lambda H_c)v.
```

The correct reduced matrix is $Z^TBZ$ with $B=H_f+\lambda H_c$. Using the mean Hessian alone would ignore the curvature of the constraint surface. When differentiating the Lagrangian numerically, **freeze the current multiplier** for every displaced point in that stencil.

## 4 · Solve for the normal and tangent motions

The shortest step satisfying $n^Tp_N=-c$ is $p_N=-cn/(n^Tn)$. Write $p=p_N+Zz$ and minimize the constrained quadratic. Differentiation with respect to $z$ gives

```math
(Z^TBZ)z=-Z^T(g+Bp_N).
```

The mixed term accounts for the change in tangent gradient after restoring feasibility. A length cap of 0.16 limits extrapolation. The reduced matrix stays positive in this local example. For an indefinite or rank-deficient system one would need a more general constrained trust-region treatment.

Compute mixed entries using four energies at signed displacements along two axes. When the two indices coincide this reduces to a centered second derivative with spacing $2h$. Cache repeated electronic pairs at identical coordinate tuples. The code checks both the gap and the tangential derivative after every move.

```python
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

run = constrained(q0)
for k,(q,e,c,res,lam,d) in enumerate(run):
    print(f"{k}  mean {e:.9f}  gap {c:+.3e}  tangent {res:.2e}  multiplier {lam:.5f}",d)
qstar,estar,c,res,lam,d = run[-1]
print("CH / Å",qstar[:2]*BOHR,"HCH / degrees",np.rad2deg(qstar[2]))
print("Distinct electronic pairs",spin_energies.cache_info().misses)
assert abs(c)<2e-7 and res<2e-6 and min(d)>0 and abs(qstar[0]-qstar[1])<1e-5
```

```text
0  mean -38.414674556  gap -3.088e-08  tangent 1.19e-01  multiplier -1.06659 [0.4636135 0.5058992]
1  mean -38.428025441  gap -3.536e-04  tangent 4.63e-02  multiplier -1.08687 [0.3700072 0.3998974]
2  mean -38.430654064  gap -1.545e-04  tangent 4.00e-03  multiplier -1.06698 [0.3087227 0.3315473]
3  mean -38.430515460  gap -1.557e-06  tangent 4.14e-05  multiplier -1.06732 [0.3024463 0.3247602]
4  mean -38.430513801  gap -1.708e-10  tangent 4.68e-09  multiplier -1.06732 [0.3023809 0.3246888]
CH / Å [1.1954303 1.1954303] HCH / degrees 87.01574400069697
Distinct electronic pairs 144
```

## 5 · What does the first step sacrifice?

The starting geometry was constructed by bisection. It has an excellent gap but a substantial projected gradient. A move tangent to first order can leave the curved seam by a second-order amount. It is also possible to accept an increased mean energy while restoring feasibility. Inspect both plots before diagnosing divergence.

```python
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
for sign,name,col in [(-1,"Singlet",sea),(1,"Triplet",rust)]:
    ax.plot([(row[1]+sign*row[2]/2-estar)*1000 for row in run],"o-",color=col,label=name)
ax.set(title="Energy relative to MECP",xlabel="Step",ylabel="Relative energy / mEh")
ax.legend()
for j,tol,name,col in [(2,2e-7,"Gap",sea),(3,2e-6,"Projected gradient",rust)]:
    bx.semilogy([abs(row[j])/tol for row in run],"o-",color=col,label=name)
bx.axhline(1,color=ink,ls="--")
bx.set(title="Feasibility and stationarity",xlabel="Step",ylabel="Residual / tolerance")
bx.legend()
show(fig)
```

![Separate gap and stationarity residuals beside the two state energies along the constrained optimization.](../../figures/30-minimum-energy-crossing-1.png)

## 6 · Inspect both individual gradients

Recompute the local linear model along the normal at each iterate. Because $g_S=g-n/2$ and $g_T=g+n/2$, the two slopes differ by $\lVert n\rVert$ along a unit normal. The two tangent projections agree even before convergence. Select the final point and compare the slopes. Opposing slopes are not required by the constrained first-order conditions.

```python
derivs = [jacobian(fields,row[0],.001) for row in run]
def panel(index):
    q,e,c,res,lam,d = run[index]
    g,n = derivs[index]
    u = n/np.linalg.norm(n)
    t = np.linspace(-.012,.012,51)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    for sign,col,name in [(-1,sea,"Singlet"),(1,rust,"Triplet")]:
        grad = g+sign*n/2
        ax.plot(t,1000*(sign*c/2+t*(grad@u)),color=col,label=name)
        bx.bar(np.arange(2)+sign*.17,[grad@u,np.linalg.norm(grad-u*(grad@u))],.34,color=col)
    ax.set(title=f"Local linear model  ·  step {index}",xlabel="Normal displacement",ylabel="Energy from mean / mEh")
    ax.legend()
    bx.set_xticks([0,1],["Signed normal","Tangent norm"])
    bx.set(title="Individual gradients",ylabel="Chart units")
    return fig

explore(panel,index=widgets.IntSlider(min=0,max=len(run)-1,value=0,description="Step",continuous_update=False))
```

![Selectable linearized singlet and triplet cuts normal to the seam with parallel and tangent gradient components.](../../figures/30-minimum-energy-crossing-2.png)

## 7 · Worked audit · change the finite-difference scale

Repeat the constrained gradient and Hessian test from the candidate at half the step. Check the two curvatures and the norm of the reconstructed multiplier equation. The exchange-symmetric result emerges from two independent stretches. A forced equal-stretch scan could not have checked stability in the antisymmetric direction.

```python
audit = constrained(qstar,.0005)[-1]
g,n = jacobian(fields,qstar,.0005)
print("Halved-step eigenvalues",audit[-1],"stationarity error",np.linalg.norm(g+lam*n))
print("Energy recovered from initial crossing / mEh",1000*(run[0][1]-estar))
assert np.linalg.norm(g+lam*n)<1e-5 and np.allclose(d,audit[-1],atol=2e-4)
```

```text
Halved-step eigenvalues [0.3023805 0.3246879] stationarity error 1.3074099706622745e-07
Energy recovered from initial crossing / mEh 15.839245808884073
```

The positive tangent curvatures establish a local constrained minimum. Locating it does not predict the probability of changing spin. That question requires coupling and dynamics. The H₃ intersection in Chapter 27 has a one-dimensional seam because it requires a second independent degeneracy condition.

## Reading and source map

- [Harvey, Aschi, Schwarz and Koch (1998)](https://doi.org/10.1007/s002140050309) discuss MECP optimization. This notebook uses a direct reduced Newton step and explicit Lagrangian curvature.
- Compare the [singlet FCI solver](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/fci/direct_spin0.py) and the [general spin projection driver](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/fci/direct_spin1.py). See also the [ORCA MECP implementation notes](https://orca-manual.mpi-muelheim.mpg.de/contents/structurereactivity/mecp.html).

---

[Spin crossings in methylene](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/29-spin-crossing.md) · [Searching conformers of 1,2-difluoroethane](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/conformers/31-conformer-search.md)