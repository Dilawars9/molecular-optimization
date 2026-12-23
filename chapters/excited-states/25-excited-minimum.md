# 25 · Finding an excited-state minimum

[← 24](../excited-states/24-excited-gradients.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 26](../excited-states/26-branching-plane.md)  |  Helpful first [07](../classical-optimization/07-quasi-newton.md) · [24](../excited-states/24-excited-gradients.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/25-excited-minimum.ipynb) · [Notebook](../../notebooks/25-excited-minimum.ipynb)

**Is a relaxed excited formaldehyde molecule planar?** Start off the symmetry plane, optimize the lowest singlet CIS energy in all twelve Cartesian coordinates and test its six vibrational curvatures. Then reflect the geometry to expose a second, symmetry-related solution. Chapter 24 develops the electronic and overlap conventions.

## 1 · Choose an objective and a state policy

At each trial structure solve restricted Hartree–Fock with 6-31G(d). Diagonalize the singlet excitation block $A$ explicitly. The optimization objective is the lowest excited singlet within this approximation,

```math
\mathcal E(R)=E_{\rm RHF}(R)+\lambda_1[A(R)] .
```

At an isolated root its derivative includes orbital relaxation. The analytic gradient routine returns the derivative of the sum. Use PySCF's restricted normalization $X^TX=1/2$ when passing a dense eigenvector to the response solver. A negative excitation is a reason to inspect the reference.

Follow the lowest energy root and require a separation of at least 0.03 hartree from the second root at every trial. This is a diagnostic threshold for this example. Compare transition character afterward. Tracking the root most similar to the initial state at every cost can instead jump between distinct adiabatic branches.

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

from pyscf import tdscf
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
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
```

## 2 · Turn an electronic calculation into an optimization step

The inverse model $D$ turns a full electronic gradient into $p=-Dg$. Cap its length at 0.35 bohr before backtracking. For an accepted move $s$, the gradient difference $y$ contains information about both ground-state and excitation derivatives. The secant condition requires $D_+y=s$.

```math
L=I-\frac{s y^T}{s^Ty},\qquad
D_+=L D L^T+\frac{s s^T}{s^Ty}.
```

Because $L^Ty=0$, the first term contributes nothing to $D_+y$. For $s^Ty>0$ the two terms also preserve positive definiteness. Skip tiny or negative denominators. The Armijo test uses the total excited energy. A step can be energetically favorable even while the excitation energy increases.

Start with both hydrogens displaced along the second axis. At exactly planar geometry, reflection forces the first derivative of any smooth symmetric state energy along this coordinate to vanish.

```python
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

initial = formal(height=.22)
(result,log) = bfgs(surface,initial.ravel(),2*np.eye(12),budget=36,target=4e-6)
v,e,g = result
xf = v.reshape(4,3)

print("Electronic trials",len(log),"residual",np.linalg.norm(g))
print("Final geometry / Å\n",xf*BOHR)
print("CO / Å",BOHR*np.linalg.norm(xf[1]-xf[0]),"pyramidal displacement / Å",pyramid(xf))
assert np.linalg.norm(g)<4e-6 and pyramid(xf)>.05
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 1.178e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 1.800e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text
Electronic trials 14 residual 3.681083374846529e-07
Final geometry / Å
 [[ 0.        -0.022695  -0.0424843]
 [-0.         0.0122321  1.2149078]
 [ 0.9279689  0.2252315 -0.5462118]
 [-0.9279689  0.2252315 -0.5462118]]
CO / Å 1.2578771112330407 pyramidal displacement / Å 0.261817764435815
```

## 3 · Define an invariant measure of bending

Let $m=(R_{H_1}+R_{H_2})/2-R_C$ and let $u$ be the CO unit axis. For the mirror-related hydrogen positions in this run define $h=\lVert m-u(u^Tm)\rVert$. This removes the component parallel to CO and is insensitive to translation and overall rotation. It is unsigned. It would not by itself quantify arbitrary distortions in which the hydrogen pair loses symmetry.

Recompute the electronic roots at accepted geometries. Monitor the first-to-second separation together with the overlap of the initial and current transition tensors. A substantial overlap with a neighboring root would warrant a closer look even if a step passed its energy test.

```python
accepted = [(q.reshape(4,3),en,np.linalg.norm(gr)) for q,en,gr,ok in log if ok]
objects = [excited(x,2) for x,en,norm in accepted]
gaps = np.array([t.e[0] for t in objects])
base = np.array([t._scf.e_tot for t in objects])
similar = np.array([abs(overlaps(objects[0],t)[0]) for t in objects])
print("Minimum separation / eV",min(t.e[1]-t.e[0] for t in objects)*27.211386)
assert np.all(similar[:,0]>similar[:,1])
fig,(ax,bx) = plt.subplots(1,2,figsize=(10.5,3.6),layout="constrained")
for vals,col,name in [(base,ink,"Ground"),(gaps,gold,"Excitation"),(base+gaps,sea,"Total")]:
    ax.plot((vals-vals[0])*kcal,"o-",color=col,ms=4,label=name)
ax.set(title="Electronic energy balance",ylabel="Change / (kcal/mol)",xlabel="Accepted point")
ax.legend(loc="upper center",bbox_to_anchor=(.5,1.18),ncol=3,fontsize=8)
for j,col in enumerate([sea,rust]):
    bx.plot(similar[:,j],"o-",color=col,label=f"Root {j+1}")
bx.set(title="Similarity to initial excitation",xlabel="Accepted point",ylabel="Absolute overlap",ylim=(-.04,1.07))
bx.legend()
show(fig)
```

```text
Minimum separation / eV 4.327093598793278
```

![Formaldehyde relaxation decomposed into ground and gap contributions alongside excitation character.](../../figures/25-excited-minimum-1.png)

## 4 · Check a minimum without an excited-state Hessian implementation

Remove infinitesimal translations and rotations at the endpoint using the complement $Q$ of the rigid-motion columns. For each column $u_j$ evaluate two new relaxed gradients. Keep the basis fixed,

```math
K_{:,j}=Q^T\frac{g(R+h u_j)-g(R-h u_j)}{2h}.
```

This costs twelve gradients for six directions. Inspect the antisymmetric part before symmetrization. Large discrepancies can indicate a root change, an unconverged response or an inappropriate displacement. A positive spectrum of this **unweighted** matrix classifies a stationary point. Its eigenvalues are not vibrational frequencies.

Krylov response warnings, if present, concern the electronic linear system. In the saved run some reported linear residuals are around 2 × 10⁻⁸ against a 10⁻⁸ request. The energy differences below provide an independent check on the soft mode. Avoid interpreting last digits as converged beyond these checks.

```python
def complement(x,mass):
    z = x-np.average(x,axis=0,weights=mass)
    root = np.sqrt(mass)[:,None]
    columns = [(root*e).ravel() for e in np.eye(3)]
    columns += [(root*np.cross(e,z)).ravel() for e in np.eye(3)]
    U,s,_ = np.linalg.svd(np.column_stack(columns),full_matrices=True)
    return U[:,np.count_nonzero(s>s[0]*1e-9):]

def modes(x,H,mass):
    Q = complement(x,mass)
    inv = 1/np.sqrt(np.repeat(mass,3))
    K = inv[:,None]*H*inv[None,:]
    d,V = np.linalg.eigh(Q.T@K@Q)
    return d,Q@V

def spectrum(d):
    Eh = const.physical_constants["Hartree energy"][0]
    a0 = const.physical_constants["Bohr radius"][0]
    return np.sign(d)*np.sqrt(abs(d)*Eh/(a0*a0*const.u))/(2*np.pi*const.c*100)

Q = complement(xf,np.ones(4))
h = .001
K = Q.T@np.column_stack([(surface(v+h*u)[1]-surface(v-h*u)[1])/(2*h) for u in Q.T])
d,U = np.linalg.eigh((K+K.T)/2)
print("Hessian asymmetry",np.max(abs(K-K.T)),"eigenvalues",d)
assert len(d)==6 and min(d)>0 and np.max(abs(K-K.T))<1e-4
u = Q@U[:,0]
energies = [excited((v+t*u).reshape(4,3),2) for t in [-.01,.01]]
curvature = sum(t._scf.e_tot+t.e[0]-e for t in energies)/.01**2
print("Soft curvature from energies",curvature)
assert abs(curvature-d[0])<5e-4
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 2.328e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 2.334e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 1.231e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 1.248e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 2.337e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 2.343e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 2.327e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 2.335e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 2.253e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 2.244e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 2.253e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 2.251e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text
Hessian asymmetry 7.004686088940559e-07 eigenvalues [0.0447987 0.1043455 0.1226557 0.4793298 0.9121432 1.4989432]
```

```text
Soft curvature from energies 0.0448099243044453
```

## 5 · Inspect a molecular iteration

The side view projects along the hydrogen separation axis. The two equivalent H positions coincide in projection. The energy panel shows the full accepted trajectory. Compare the initial rapid relaxation with the slower tail in the gradient.

```python
def panel(index):
    x,en,norm = accepted[index]
    yz = (x-x[0])[:,[2,1]]*BOHR
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    for k,label,col in [(1,"O",rust),(2,"2H",sea),(0,"C",ink)]:
        ax.plot(*np.array([yz[0],yz[k]]).T,color="#9eb4bf",lw=4)
        ax.scatter(*yz[k],color=col,s=600,zorder=4)
        ax.text(*yz[k],label,color="white",ha="center",va="center",zorder=5)
    ax.set(xlim=(-1,1.65),ylim=(-.65,.8),aspect="equal",title=f"Side view  ·  h = {pyramid(x):.3f} Å")
    ax.axis("off")
    bx.semilogy([a[2] for a in accepted],"o-",color=sea)
    bx.scatter(index,norm,s=85,color=rust,zorder=5)
    bx.set(title=f"Accepted geometry {index}",xlabel="Iteration",ylabel="Gradient norm / (Eh per bohr)")
    return fig

explore(panel,index=widgets.IntSlider(min=0,max=len(accepted)-1,value=len(accepted)-1,description="Point",continuous_update=False))
```

![Side view of pyramidal formaldehyde paired with a selectable point on the excited-state convergence curve.](../../figures/25-excited-minimum-2.png)

## 6 · Worked check · mirror symmetry and a misleading barrier

Reflect all second coordinates. The energy should agree and the gradient should reflect with the atoms. Evaluate the midpoint too. This midpoint lies in the plane but holds other Cartesian components fixed. Its energy is a rigid interpolation result. Obtaining an inversion barrier would require a stationary-point calculation and an index test.

```python
mirror = xf*[1,-1,1]
em,gm = surface(mirror.ravel())
plane = excited((xf+mirror)/2,2)
print("Reflection energy error",em-e)
print("Frozen planar excess / kcal mol^-1",(plane._scf.e_tot+plane.e[0]-e)*kcal)
assert abs(em-e)<1e-8 and np.linalg.norm(gm)<1e-5
```

```text
Reflection energy error 0.0
Frozen planar excess / kcal mol^-1 0.9479225741200362
```

## 7 · Scope and sources

This establishes a local minimum of a singlet CIS model within one basis. The excitation spectrum, barrier and degree of pyramidalization are model dependent. A higher-level calculation would need to check correlation, diffuse functions and the role of other states.

- [PySCF TDA solver](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/tdscf/rhf.py) and [relaxed derivatives](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/grad/tdrhf.py) expose the two electronic operations.
- [Dreuw and Head-Gordon (2005)](https://doi.org/10.1021/cr0505627) discuss applicability of excited-state electronic methods. Revisit the inverse update derivation in Chapter 07 before replacing the analytic gradient by numerical differences.

---

[Excited-state gradients and state tracking](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/24-excited-gradients.md) · [Constructing the branching plane](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/26-branching-plane.md)