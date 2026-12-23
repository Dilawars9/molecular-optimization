# 24 · Excited-state gradients and state tracking

[← 23](../modern-methods/23-optimizer-benchmarks.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 25](../excited-states/25-excited-minimum.md)  |  Helpful first [01](../foundations/01-energy-landscapes.md) · [03](../foundations/03-derivatives.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/24-excited-gradients.ipynb) · [Notebook](../../notebooks/24-excited-gradients.ipynb)

**What should an excited-state optimizer differentiate?** Use dense diagonalization of PySCF’s excitation block for reproducible roots in this small basis. Calculate four singlet roots of formaldehyde, reconstruct the Tamm–Dancoff (TDA) eigenproblem, track character with cross-geometry overlaps and check a relaxed gradient by finite differences. We use a restricted Hartree–Fock reference, so singlet TDA here is configuration interaction singles (CIS). No density functional is implicit.

## 1 · Separate the vertical gap from the potential

For nuclei $R$ let the restricted determinant have energy $E_0(R)$. At the same geometry solve for a vertical excitation $\omega_I(R)$. The potential relevant to nuclear optimization is

```math
E_I=E_0+\omega_I,\qquad g_I=g_0+\nabla_R\omega_I.
```

The nuclear repulsion contributes once. A positive excitation energy says nothing about the sign of its derivative. We use C, O, H, H with the CO axis along the third coordinate. Vary the CO length while holding both hydrogens fixed. A common out-of-plane displacement breaks planarity. Geometry inputs below are in Å, Cartesian derivatives in hartree per bohr.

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

x = formal()
td = excited(x)
mf = td._scf
print("Ground energy",mf.e_tot)
print("Vertical roots / eV",td.e*27.211386)
print("Total energies / hartree",mf.e_tot+td.e)
print("Oscillator strengths",td.oscillator_strength())
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
Ground energy -113.85735352649499
Vertical roots / eV [ 4.4075951  9.4436712 10.0090656 11.2767838]
Total energies / hartree [-113.6953774 -113.510305  -113.4895271 -113.4429394]
Oscillator strengths [0.0007064 0.0314651 0.1963978 0.0332633]
```

## 2 · Build the excitation matrix from MO integrals

For occupied indices $i,j$ and virtual indices $a,b$, restricted singlet CIS with canonical orbitals gives the real symmetric matrix in chemists' integral notation

```math
A_{ia,jb}=(\epsilon_a-\epsilon_i)\delta_{ij}\delta_{ab}
+2(ia|jb)-(ij|ab),\qquad A X_I=\omega_I X_I .
```

The closed-shell singlet adds the direct contributions from the two spin channels. Exchange contributes for equal spins. TDA retains the excitation block of the response problem. It omits coupling to de-excitations. The $ia$ row is flattened with $a$ varying fastest.

Transform only the required integral blocks. The exchange tensor comes out in $ijab$ order. Interleave the virtual and occupied axes before flattening. Compare eigenvalues and absolute overlaps because a real eigenvector is defined only up to sign. The PySCF restricted amplitude has squared norm one half, whereas the dense solver returns unit columns.

```python
from pyscf import ao2mo
occ = mf.mo_occ>0
O,V = mf.mo_coeff[:,occ],mf.mo_coeff[:,~occ]
no,nv = O.shape[1],V.shape[1]
delta = mf.mo_energy[~occ][None,:]-mf.mo_energy[occ][:,None]
direct = ao2mo.general(mf.mol,(O,V,O,V),compact=False).reshape(no,nv,no,nv)
exchange = ao2mo.general(mf.mol,(O,O,V,V),compact=False).reshape(no,no,nv,nv)
A = np.diag(delta.ravel())+(2*direct-exchange.transpose(0,2,1,3)).reshape(no*nv,-1)
w,Z = np.linalg.eigh(A)
assert np.max(abs(A-A.T))<1e-9
X = np.column_stack([np.sqrt(2)*u.ravel() for u,v in td.xy])
print("Problem size",A.shape,"absolute overlaps\n",abs(Z[:,:4].T@X).round(5))
assert np.max(abs(w[:4]-td.e))<1e-6 and min(abs(np.diag(Z[:,:4].T@X)))>.999
```

```text
Problem size (192, 192) absolute overlaps
 [[1. 0. 0. 0.]
 [0. 1. 0. 0.]
 [0. 0. 1. 0.]
 [0. 0. 0. 1.]]
```

## 3 · Differentiate the eigenproblem

Differentiate $AX=\omega X$, multiply on the left by $X^T$ and use $X^TA=\omega X^T$. For a nondegenerate normalized eigenvector the terms involving $X'$ cancel,

```math
\omega'=X^TA'X .
```

This cancellation concerns the response of the eigenvector itself. $A'$ still contains orbital energy derivatives, transformed integral derivatives and orbital relaxation in a moving AO basis. A Lagrangian makes that response affordable. If $u$ contains reference orbital variables and $f(u,R)=0$ are their equations, differentiating gives $f_u u'=-f_R$. Solve $f_u^T z=E_u^T$ once and substitute

```math
\frac{d E}{dR}=E_R+E_u u'=E_R-z^T f_R.
```

This is the adjoint idea behind a Z-vector gradient. We use PySCF for this response and verify the result independently. Its gradient entry point is **one-based** for excited states. Array indices in our code are zero-based. A Krylov residual warning from the electronic response warrants a numerical check, especially when differences between candidate steps are small.

## 4 · Decide what a state label means

Two AO bases at different geometries have cross overlap

```math
S^{AB}_{\mu\nu}=\langle\chi_\mu^A|\chi_\nu^B\rangle.
```

Build the transition tensor $T=\sqrt{2}C_o X C_v^T$ with the restricted PySCF convention. The normalized similarity used here is

```math
M_{IJ}=\sum_{\mu\nu\lambda\eta}
T^A_{I,\mu\nu}S^{AB}_{\mu\lambda}S^{AB}_{\nu\eta}
T^B_{J,\lambda\eta}.
```

This compares one-electron transition character. It is an approximate label across geometries. Chapter 28 uses overlaps of entire many-electron states. A greedy match for each row can assign multiple roots to the same column. Maximize the sum of absolute overlaps under a one-to-one assignment. Four states require only 24 permutations. A wider energy window may be needed if the relevant excitation leaves our four-root list.

```python
from itertools import permutations
def match(M):
    n = len(M)
    return np.array(max(permutations(range(n)),key=lambda p:sum(abs(M[i,j]) for i,j in enumerate(p))))

assert np.allclose(overlaps(td,td),np.eye(4),atol=1e-6)
order = [2,0,3,1]
scrambled = overlaps(td,td)[:,order]*[1,-1,1,-1]
assert np.array_equal(np.array(order)[match(scrambled)],np.arange(4))
grid = np.linspace(1.10,1.46,13)
roots = [excited(formal(r)) for r in grid]
scores = [abs(overlaps(td,other)) for other in roots]
assignments = np.array([match(M) for M in scores])
print("Matched indices relative to 1.22 Å\n",assignments)
```

```text
Matched indices relative to 1.22 Å
 [[0 2 3 1]
 [0 1 3 2]
 [0 1 2 3]
 [0 1 2 3]
 [0 1 2 3]
 [0 1 2 3]
 [0 1 2 3]
 [0 1 2 3]
 [0 1 2 3]
 [0 1 2 3]
 [0 1 2 3]
 [0 1 2 3]
 [0 1 2 3]]
```

## 5 · Inspect root identity

Select a geometry. The heat map compares all reference roots with all candidates. Read the marked energy together with the overlap. A smooth sequence of sorted energies can hide a change of character, especially among higher roots. The fixed reference used here is useful for this short scan. For long trajectories compare both neighboring and reference states.

```python
def panel(index):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for j,c in enumerate([ink,sea,gold,rust]):
        energy = [obj.e[labels[j]]*27.211386 for labels,obj in zip(assignments,roots)]
        ax.plot(grid,energy,"o-",ms=3,color=c,label=f"Ref {j+1}")
        ax.scatter(grid[index],energy[index],color=c,s=65)
    ax.set(title="Matched vertical excitations",xlabel="CO / Å",ylabel="Excitation / eV")
    ax.legend(ncol=2,fontsize=8)
    im = bx.imshow(scores[index],vmin=0,vmax=1,cmap="Blues")
    bx.grid(False)
    bx.set(title=f"Overlap at {grid[index]:.2f} Å",xlabel="Candidate index",ylabel="Reference index")
    fig.colorbar(im,ax=bx,shrink=.8)
    return fig

explore(panel,index=widgets.IntSlider(min=0,max=len(grid)-1,value=8,description="Frame",continuous_update=False))
```

![Singlet excitation scan with a selectable transition-overlap matrix at each CO length.](../../figures/24-excited-gradients-1.png)

## 6 · Worked check · differentiate the same state on both sides

Move only the oxygen along CO. For each perturbation match the excitation, then difference the ground energy, vertical excitation and their sum separately. The first two slopes must add to the third. The analytic result must agree with the third. This check would detect accidentally using only the gradient of the energy gap.

```python
g = total_gradient(td)
gref = mf.nuc_grad_method().kernel().ravel()
def pieces(delta):
    trial = x.copy()
    trial[1,2] += delta
    obj = excited(trial)
    M = overlaps(td,obj)
    j = match(M)[0]
    assert abs(M[0,j])>.98
    return np.array([obj._scf.e_tot,obj.e[j],obj._scf.e_tot+obj.e[j]])
hs = np.array([.02,.01,.005,.002,.001])
slopes = np.array([(pieces(h)-pieces(-h))/(2*h) for h in hs])
print("Ground, gap, total slopes",slopes[-1],"analytic total",g[5])
assert abs(slopes[-1,2]-g[5])<2e-5 and abs(slopes[-1,0]-gref[5])<1e-5
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
ax.bar(["Ground","Gap","Total"],slopes[-1],color=[ink,sea,rust])
ax.set(title="Contributions to the CO slope",ylabel="Eh per bohr")
bx.loglog(hs,abs(slopes[:,2]-g[5]),"o-",color=sea)
bx.set(title="Relaxed gradient audit",xlabel="Displacement / bohr",ylabel="Absolute error / (Eh per bohr)")
show(fig)
```

```text

WARN: Krylov solver reached subspace convergence but true residual |aop(x)+x-b| = 1.084e-08 exceeds requested tolerance 1.0e-08. The solution may be inaccurate.
```

```text
Ground, gap, total slopes [ 0.0649951 -0.1167914 -0.0517963] analytic total -0.05179585115434193
```

![Independent CO derivatives of ground energy, excitation and total energy with finite difference errors.](../../figures/24-excited-gradients-2.png)

## 7 · Where this approach breaks

For a degenerate block any orthogonal rotation gives valid eigenvectors. Individual overlaps then depend on basis choice. Inspect singular values of the overlap block and treat the states as a subspace. The scalar eigenvalue derivative above requires isolation. Chapter 26 will instead construct a two-state matrix and differentiate its smooth components.

## Reading and source map

- [PySCF restricted TDA](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/tdscf/rhf.py) implements the matrix action. Compare `get_ab` with the two integral transforms above.
- [Excited-state gradients](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/grad/tdrhf.py) contain the orbital-response solve and state indexing. [PySCF response theory guide](https://pyscf.org/user/tddft.html) explains conventions.
- [Dreuw and Head-Gordon (2005)](https://doi.org/10.1021/cr0505627) review single-reference excited-state methods and the limits of a singles description.

---

[Benchmarking optimizers and diagnosing failures](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/modern-methods/23-optimizer-benchmarks.md) · [Finding an excited-state minimum](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/25-excited-minimum.md)