# 26 · Constructing the branching plane

[← 25](../excited-states/25-excited-minimum.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 27](../excited-states/27-conical-intersection.md)  |  Helpful first [02](../foundations/02-hessian.md) · [24](../excited-states/24-excited-gradients.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/26-branching-plane.ipynb) · [Notebook](../../notebooks/26-branching-plane.ipynb)

**How can two surfaces meet when neither adiabatic derivative is unique?** Build the nine-determinant electronic Hamiltonian of neutral H₃ in a minimal basis. Compute a local two-state representation, differentiate two independent gap coordinates and recover the plane that lifts the degeneracy. Every plotted point comes from a new integral calculation or an explicitly labeled local expansion.

## 1 · Set up a physical two-state problem

Use three hydrogens, three electrons, two alpha and one beta, with STO-3G and real spin-free integrals. For side lengths $q=(a,b,c)=(r_{12},r_{13},r_{23})$ in bohr place the nuclei at

```math
R_1=(0,0,0),\quad R_2=(a,0,0),\quad
R_3=(u,\sqrt{b^2-u^2},0),\quad u=\frac{a^2+b^2-c^2}{2a}.
```

Subtract the two squared distances to the third nucleus to obtain $u$. Take the positive square root consistently. The chart removes overall translation and rotation and is singular at a linear triangle. We use Euclidean distances in the space of the three side lengths.

## 2 · From atomic integrals to two electronic states

Diagonalize the AO overlap $S=U s U^T$ and choose the symmetric orthogonalizer $C=U s^{-1/2}U^T$. Then $C^T S C=I$. Transform the one-electron matrix and all four indices of the repulsion tensor. With three spatial orbitals the fixed spin-projection sector has $\binom32\binom31=9$ determinants. Full configuration interaction (FCI) in this basis needs no prior SCF optimization.

PySCF's `pspace` constructs matrix elements between selected determinants. Select all nine and restore the determinant address order before diagonalization. For example, a diagonal element is the sum of occupied one-particle energies in that determinant, plus direct Coulomb interactions minus same-spin exchange. Off-diagonal elements connect determinants differing by at most two spin orbitals. Add nuclear repulsion to every eigenvalue once.

## 3 · Compare electronic spaces at different geometries

The overlap of two Slater determinants is the determinant of their occupied-orbital overlap matrix. This follows by expanding both antisymmetrizers. Alpha and beta factors separate. Here each alpha block is a two by two minor and each beta block a scalar. If $D$ is the Kronecker product of these determinant-overlap matrices then the two-state overlap is $M=V_A^T D V_B$. In this three-orbital example the combination order matches the alpha bit-string addresses. For larger spaces use the explicit string order.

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

center = np.full(3,2.45)
ref = h3(center)
print("Ordered spectrum / Eh",ref[0])
print("State overlap at the reference\n",link(ref,ref))
assert np.allclose(link(ref,ref),np.eye(2)) and abs(ref[0][1]-ref[0][0])<1e-9
for state in ref[1].T[:2]:
    s2 = fci.spin_op.spin_square0(state.reshape(3,3),3,(2,1))[0]
    print("S squared",s2)
    assert abs(s2-.75)<1e-8
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
Ordered spectrum / Eh [-1.4175548 -1.4175548 -1.2114446 -0.8712209 -0.8712209 -0.7668648
 -0.7313817 -0.4015907 -0.4015907]
State overlap at the reference
 [[ 1. -0.]
 [-0.  1.]]
S squared 0.7499999999999997
S squared 0.75
```

## 4 · Fix a local electronic frame

At degeneracy the eigenvectors are arbitrary orthogonal combinations. Differentiating their entries directly can create discontinuities. Factor $M=L\Sigma R^T$ and use its closest orthogonal matrix $O=LR^T$. Minimizing $\lVert M-O\rVert_F^2$ is equivalent to maximizing $\mathrm{Tr}(O^TM)$, attained when each singular direction contributes its positive singular value.

Express the diagonal adiabatic Hamiltonian in the reference frame,

```math
H_{\rm loc}=O\,\mathrm{diag}(E_1,E_2)O^T
=\begin{bmatrix}m+a&b\\ b&m-a\end{bmatrix},
\qquad E_\pm=m\pm\sqrt{a^2+b^2}.
```

Here $a,b$ refer to matrix components, distinct from the side labels in Section 1. Sign flips or permutations of the current eigenvectors cancel when energies are permuted consistently. The singular values measure whether a two-dimensional frame still represents both spaces. We reject a minimum singular value below 0.8. This construction is local and depends on the chosen reference.

## 5 · Differentiate the two smooth components

At degeneracy the two equations $a=b=0$ must hold simultaneously. Stack their derivatives as rows of $A$. The gap near the intersection is

```math
\Delta E(q+\delta)=2\sqrt{\delta^T A^TA\delta}+O(\lVert\delta\rVert^2).
```

The row space of $A$ is the branching plane. Its null space is tangent to the seam. A rotation of the electronic reference changes the two rows but leaves the plane invariant. The two singular values determine the opening slopes up to the factor of two.

```python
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

fun = lambda q: local(q,ref)
J = jacobian(fun,center)
A = J[1:]
L,s,Vt = np.linalg.svd(A)
P = Vt[:2].T@Vt[:2]
print("Mean and two splitting rows\n",J)
print("Branch singular values",s,"seam direction",Vt[2])
assert s[1]>.01 and np.linalg.norm(P@basis[0])<1e-6
assert np.allclose(P@P,P) and np.allclose(A,jacobian(fun,center,1e-4)[1:],atol=1e-6)
```

```text
Mean and two splitting rows
 [[-0.0088395 -0.0088395 -0.0088395]
 [ 0.1247065 -0.0802984 -0.0444081]
 [ 0.0207212  0.0976384 -0.1183596]]
Branch singular values [0.1548277 0.1548277] seam direction [0.5773503 0.5773503 0.5773503]
```

## 6 · Measure the opening along independent directions

Compare uniform dilation with the two unequal-side distortions. The symmetry-adapted orthonormal vectors are proportional to $(1,1,1)$, $(2,-1,-1)$ and $(0,1,-1)$. Along the first, the exact gap should stay at numerical zero. For the other two the linear approximation becomes less reliable with increasing distance.

```python
def split(q):
    e = h3(q)[0]
    return e[1]-e[0]
grid = np.linspace(-.18,.18,37)
fig,(ax,bx) = plt.subplots(1,2,figsize=(10.3,3.6),layout="constrained")
E = np.array([h3(center+t*basis[1])[0][:2] for t in grid])
for i,col in enumerate([sea,rust]):
    ax.plot(grid,(E[:,i]-ref[0][0])*1000,color=col)
for name,v,col in zip(["Dilation","Distortion 1","Distortion 2"],basis,[ink,sea,rust]):
    bx.plot(grid,[1000*split(center+t*v) for t in grid],color=col,label=name)
bx.plot(grid,2000*abs(grid)*np.linalg.norm(A@basis[1]),":",color=ink,label="Linear")
ax.set(title="Adiabatic energies",ylabel="Relative energy / mEh")
bx.set(title="Which directions lift the crossing?",ylabel="Gap / mEh")
for a in (ax,bx):
    a.set_xlabel("Side-space displacement / bohr")
bx.legend(fontsize=8)
show(fig)
```

![Electronic energies open in a cone along an unequal-side distortion while uniform expansion retains degeneracy.](../../figures/26-branching-plane-1.png)

## 7 · Rotate around the seam

Choose an angle in the branching plane. The plot holds the displacement norm fixed and compares the actual gap to its first-order prediction. Near the origin symmetry makes the two opening slopes equivalent in this metric. Finite displacements can still distinguish shortening one side from lengthening it.

```python
def draw_triangle(ax,q):
    xy = triangle(q)[:,:2]*BOHR
    ax.plot(*xy[[0,1,2,0]].T,color=ink,lw=2)
    for k,r in enumerate(xy):
        ax.scatter(*r,s=440,color=[ink,sea,rust][k],zorder=3)
        ax.text(*r,f"H{k+1}",color="white",ha="center",va="center",zorder=4)
    ax.set(aspect="equal",xlim=(-.35,1.95),ylim=(-.35,1.72))
    ax.axis("off")

angles = np.arange(0,361,5)
directions = np.array([np.cos(t)*basis[1]+np.sin(t)*basis[2] for t in np.deg2rad(angles)])
def panel(index,radius):
    r = float(radius)
    X = center+r*directions
    gaps = np.array([split(q) for q in X])*1000
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.65),layout="constrained")
    draw_triangle(ax,X[index])
    ax.set_title(f"H₃ at {angles[index]}°  ·  radius {radius}")
    bx.plot(angles,gaps,color=sea,label="FCI")
    bx.plot(angles,2000*r*np.linalg.norm(directions@A.T,axis=1),"--",color=ink,label="First order")
    bx.scatter(angles[index],gaps[index],color=rust,s=75,zorder=4)
    bx.set(title="Circular cut",xlabel="Direction / degrees",ylabel="Gap / mEh")
    bx.legend(fontsize=8)
    return fig

explore(panel,index=widgets.IntSlider(min=0,max=72,value=9,description="Sample",continuous_update=False),
        radius=widgets.ToggleButtons(options=["0.04","0.16"],value="0.16"))
```

![H3 geometry and angular variation of the two-state gap on a circle around the seam.](../../figures/26-branching-plane-2.png)

## 8 · Worked investigation · why the squared gap can mislead

The derivative of $\Delta E^2=4(a^2+b^2)$ vanishes exactly at the crossing. Its Hessian there is $8A^TA$. A zero first derivative has lost the distinction between a rank-one and rank-two lifting. Estimate all three directional second derivatives using independent adiabatic energies.

```python
h = .001
for v in basis:
    fd = (split(center+h*v)**2+split(center-h*v)**2-2*split(center)**2)/h**2
    print("Numerical",fd,"predicted",8*np.linalg.norm(A@v)**2)
    assert abs(fd-8*np.linalg.norm(A@v)**2)<2e-5
```

```text
Numerical 3.1554436208840472e-24 predicted 2.168127479480692e-18
Numerical 0.19177295393390825 predicted 0.19177293860395572
Numerical 0.19177295393402147 predicted 0.19177293659125924
```

## Reading and source map

- [Bearpark, Robb and Schlegel (1994)](https://doi.org/10.1016/0009-2614(94)00433-1) discuss constrained crossing optimization. [Maeda, Ohno and Morokuma (2010)](https://doi.org/10.1021/ct1000268) develop an updated branching plane.
- Inspect [PySCF determinant matrix assembly](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/fci/direct_spin1.py) and [determinant indexing](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/fci/cistring.py). The overlap, polar alignment and finite differences above are implemented directly.

---

[Finding an excited-state minimum](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/25-excited-minimum.md) · [Optimizing a conical intersection](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/27-conical-intersection.md)