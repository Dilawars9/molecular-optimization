# 28 · Transporting a state around an intersection

[← 27](../excited-states/27-conical-intersection.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 29](../excited-states/29-spin-crossing.md)  |  Helpful first [26](../excited-states/26-branching-plane.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/28-geometric-phase.ipynb) · [Notebook](../../notebooks/28-geometric-phase.ipynb)

**Can a state return to the same energy with the opposite sign?** Take a real electronic wavefunction around the H₃ intersection found in Chapter 27. We will distinguish arbitrary eigenvector signs from a gauge-invariant closed-loop measurement. This experiment uses overlaps between displaced molecular wavefunctions.

## 1 · Predict the result with a two-state model

Near a real conical intersection subtract the mean energy and choose coordinates in the two-dimensional space of traceless matrix elements. On a circle of radius $r$,

```math
H(\theta)=r\begin{bmatrix}\cos\theta&\sin\theta\\
\sin\theta&-\cos\theta\end{bmatrix},\qquad
u_-(\theta)=\begin{bmatrix}-\sin(\theta/2)\\ \cos(\theta/2)\end{bmatrix}.
```

Multiplication and the angle subtraction identities give $Hu_-=-ru_-$. At $2\pi$ the Hamiltonian is identical while this continuous real eigenvector has changed sign. The probability density is unchanged. A geometric phase of $\pi$ is detectable through interference. We measure the electronic sign here without simulating nuclear dynamics.

## 2 · Define an observable independent of the eigensolver

At discrete vertices $0,\ldots,N-1$ choose the lowest state and close the polygon with $N\equiv0$. For nonzero real overlaps define

```math
w_i=\frac{\langle\psi_i|\psi_{i+1}\rangle}{|\langle\psi_i|\psi_{i+1}\rangle|},\qquad
W=\prod_{i=0}^{N-1}w_i,\qquad \gamma=\arg W\pmod{2\pi}.
```

Replace each state by $\eta_i\psi_i$ with $\eta_i=\pm1$. Link $i$ picks up $\eta_i\eta_{i+1}$. Every sign occurs twice in the product. Individual link signs can change while $W$ is invariant. Omitting the closing link would leave an arbitrary endpoint sign.

For real isolated states, $W=-1$ indicates a phase of $\pi$. A small overlap makes its sign unreliable. Check the minimum neighboring overlap, the gap to the next root and refinement of the loop. For complex states use normalized complex overlaps and specify orientation.

## 3 · Evaluate physical overlaps in a moving basis

Use neutral H₃ with three electrons and three STO-3G spatial orbitals. The nuclear coordinates are the three side lengths in bohr. Symmetric orthogonalization is performed separately at each geometry. The two orbitals occupied by alpha electrons give a two by two overlap determinant. The beta sector gives a single orbital overlap. Multiply these to form each determinant overlap and contract the bra and ket CI coefficients.

```math
S_{AB}=C_A^T S_{\rm AO}^{AB} C_B,\qquad
\langle\psi_A|\psi_B\rangle=
\sum_{IJ} v^A_I v^B_J
\det S_{I_\alpha,J_\alpha}\det S_{I_\beta,J_\beta}.
```

A bare dot product of CI columns would assume coincident orthonormal orbitals. The cross-AO overlap accounts for the moving nuclei. The order of atom labels must stay fixed throughout the loop.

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

origin = np.full(3,2.69872228)
v,w = basis[1:]
print("Seam energies",h3(origin)[0][:3])
assert abs(v@w)<1e-12 and np.allclose(basis@basis.T,np.eye(3))
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
Seam energies [-1.4204657 -1.4204657 -1.2698113]
```

## 4 · Construct a loop and a control

At the equilateral intersection uniform dilation is tangent to the seam. The other two basis vectors are orthonormal side distortions. A circle in their span need not be a perfect circle in electronic matrix space. Its winding can nevertheless be tested using the physical states.

```math
q_j=q_{\rm CI}+s v+r(\cos\theta_j\,v+\sin\theta_j\,w),\quad
\theta_j=2\pi j/N.
```

Take $s=0$ to enclose the seam and $s=2r$ for a displaced loop. Do not put $s=r$ because the loop then passes through a degeneracy. The number of samples is even so both ends of a diameter are present. We avoid duplicating the first vertex.

```python
def circuit(n,shift=0.,radius=.085):
    angles = 2*np.pi*np.arange(n)/n
    X = np.array([origin+shift*v+radius*(np.cos(t)*v+np.sin(t)*w) for t in angles])
    states = [h3(q) for q in X]
    E = np.array([st[0][:2] for st in states])
    overlaps = np.array([link(states[i],states[(i+1)%n])[0,0] for i in range(n)])
    if np.min(abs(overlaps))<.6 or np.min(E[:,1]-E[:,0])<1e-6:
        raise ValueError("Refine the polygon or move away from the seam")
    return X,E,overlaps

def loop_sign(edges):
    return int(np.prod(np.sign(edges)))

for n in (8,16,32,64):
    for shift in (0.,.17):
        X,E,edges = circuit(n,shift)
        print(n,shift,"min |overlap|",round(min(abs(edges)),5),
              "minimum gap",round(min(E[:,1]-E[:,0]),6),"sign",loop_sign(edges))
        assert loop_sign(edges)==(-1 if shift==0 else 1)
```

```text
8 0.0 min |overlap| 0.91561 minimum gap 0.019473 sign -1
8 0.17 min |overlap| 0.9648 minimum gap 0.019473 sign 1
16 0.0 min |overlap| 0.97801 minimum gap 0.019473 sign -1
16 0.17 min |overlap| 0.98387 minimum gap 0.019473 sign 1
32 0.0 min |overlap| 0.99448 minimum gap 0.019473 sign -1
32 0.17 min |overlap| 0.99505 minimum gap 0.019473 sign 1
```

```text
64 0.0 min |overlap| 0.99861 minimum gap 0.019473 sign -1
64 0.17 min |overlap| 0.99869 minimum gap 0.019473 sign 1
```

## 5 · Parallel transport with one link left over

Choose the first sign as positive. Recursively multiply by the preceding raw link sign. The transported overlap between consecutive vertices becomes positive. On the closing edge the transformed sign equals $W$. Plot an intentionally scrambled gauge to make this distinction visible.

```python
def transported(edges):
    phases = np.r_[1.,np.cumprod(np.sign(edges[:-1]))]
    return phases*edges*np.roll(phases,-1)

cases = {name:circuit(40,s) for name,s in [("Enclosing",0.),("Displaced",.17)]}
edges = cases["Enclosing"][2]
eta = np.random.default_rng(71).choice([-1.,1.],size=len(edges))
scrambled = edges*eta*np.roll(eta,-1)
fixed = transported(scrambled)
assert np.allclose(fixed,transported(edges)) and min(fixed[:-1])>0 and fixed[-1]<0
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
for a,vals,title in [(ax,scrambled,"Arbitrary local signs"),(bx,fixed,"Neighbor-aligned states")]:
    a.scatter(range(len(vals)),vals,c=[sea if u>0 else rust for u in vals])
    a.set(ylim=(-1.25,1.25),xlabel="Link including closure",ylabel="Real overlap",title=title)
show(fig)
```

![Sign changes in raw CI overlaps and the surviving negative closing link after parallel transport.](../../figures/28-geometric-phase-1.png)

## 6 · Inspect the geometry and the energy splitting together

Switch to the displaced loop. The gap stays open in both experiments. Only one curve encloses the seam. Explore each vertex and compare the smallest gap with the angular location closest to the seam. A plot of the two adiabatic energies alone does not give the phase.

```python
def panel(path,index):
    X,E,edges = cases[path]
    z = (X-origin)@basis[1:].T
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.65),layout="constrained")
    ax.plot(*np.vstack([z,z[0]]).T,color=sea)
    ax.scatter(0,0,marker="x",s=80,color=ink)
    ax.scatter(*z[index],color=rust,s=75,zorder=4)
    ax.set(title=f"{path}  ·  sign {loop_sign(edges):+d}",xlabel="Distortion 1 / bohr",ylabel="Distortion 2 / bohr",
           aspect="equal",xlim=(-.12,.29),ylim=(-.13,.13))
    for j,col in enumerate([sea,rust]):
        bx.plot(E[:,j],color=col)
        bx.scatter(index,E[index,j],color=col,s=60)
    bx.set(title=f"Vertex {index}",xlabel="Angular sample",ylabel="FCI energy / Eh")
    return fig

explore(panel,path=widgets.ToggleButtons(options=list(cases)),
        index=widgets.IntSlider(min=0,max=39,value=14,description="Vertex",continuous_update=False))
```

![Moving around the H3 branching plane with side coordinates and the two corresponding FCI energies.](../../figures/28-geometric-phase-2.png)

## 7 · Worked check · two turns and reversed orientation

For real wavefunctions reversing the loop changes the sign of the phase angle but $\pi$ and $-\pi$ are equivalent modulo $2\pi$. Going around twice multiplies the two holonomies and restores the original sign. Verify this without recomputing any electronic states.

```python
for name,(_,_,edges) in cases.items():
    print(name,"once",loop_sign(edges),"reversed",loop_sign(edges[::-1]),
          "twice",loop_sign(np.tile(edges,2)))
    assert loop_sign(np.tile(edges,2))==1
```

```text
Enclosing once -1 reversed -1 twice 1
Displaced once 1 reversed 1 twice 1
```

The phase result concerns an isolated real eigenstate on a closed curve. A value of +1 does not rule out an even number of degeneracies. Chapter 29 changes the symmetry of the problem by placing the two states in different spin sectors.

## Reading and source map

- [Berry (1984)](https://doi.org/10.1098/rspa.1984.0023) derives geometric phase under adiabatic transport. [Geometric phase in hydrogen exchange](https://pubmed.ncbi.nlm.nih.gov/16109876/) connects the electronic topology to reaction dynamics.
- [PySCF cross-basis integrals](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/gto/mole.py) and [FCI determinant addresses](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/fci/cistring.py) support the explicit molecular overlap calculation.

---

[Optimizing a conical intersection](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/27-conical-intersection.md) · [Spin crossings in methylene](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/29-spin-crossing.md)