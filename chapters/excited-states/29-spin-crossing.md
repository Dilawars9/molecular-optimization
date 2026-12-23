# 29 · Spin crossings in methylene

[← 28](../excited-states/28-geometric-phase.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 30](../excited-states/30-minimum-energy-crossing.md)  |  Helpful first [01](../foundations/01-energy-landscapes.md) · [24](../excited-states/24-excited-gradients.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/29-spin-crossing.ipynb) · [Notebook](../../notebooks/29-spin-crossing.ipynb)

**When does changing a bond angle reverse the preferred spin of methylene?** Calculate the two lowest spin-specific energies of CH₂ at fixed CH distances, locate the crossing by bisection and test whether this crossing minimizes energy on the seam. This is a spin-free electronic calculation in a deliberately small basis. It isolates the numerical question of crossing location.

## 1 · Why one constraint is enough here

Let $H$ commute with $\hat S^2$. For a singlet and triplet with eigenvalues zero and two in units of $\hbar^2$,

```math
0=\langle S|[H,\hat S^2]|T\rangle=(2-0)\langle S|H|T\rangle .
```

The electronic coupling vanishes by symmetry. The effective Hamiltonian is diagonal in this spin basis. Degeneracy requires just $c=E_T-E_S=0$. With three independent molecular shape coordinates we generically obtain a two-dimensional seam where $\nabla c$ is nonzero. Compare the two simultaneous conditions of Chapter 26.

A spin–orbit interaction could mix suitable components. For a two-level illustration with coupling $V$ the splitting becomes $\sqrt{c^2+4|V|^2}$. Even locating the spin-free crossing exactly gives no value for $V$ or for an intersystem crossing rate.

## 2 · Set up a reproducible orbital space

Use CH distances $r_1,r_2$ in bohr and angle $\theta$ in radians. Place the carbon at the origin and the H atoms at

```math
R_{1,2}=r_{1,2}(\pm\sin(\theta/2),0,\cos(\theta/2)).
```

Their dot product yields $r_1r_2\cos\theta$. The chart permits unequal stretches. Today we use the slice $r_1=r_2=1.10$ Å. In Chapter 30 all three coordinates will be free.

STO-3G provides seven spatial orbitals for eight electrons. Use symmetric AO orthogonalization $C=S^{-1/2}$, transform one- and two-electron integrals and retain the entire orbital space. Both spin sectors use the same nuclear repulsion and integrals. An orbital rotation within the full space leaves exact FCI energies unchanged.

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

from math import comb
for na,nb in [(4,4),(5,3)]:
    print(na,nb,"determinants",comb(7,na)*comb(7,nb))
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
4 4 determinants 1225
5 3 determinants 735
```

## 3 · Choose a state, then check its identity

The singlet driver uses the exchange-symmetric alpha/beta coefficient matrix in the zero spin-projection sector. A generic zero-projection solve can instead follow the triplet when that becomes lower. The second solver has five alpha and three beta electrons, so it excludes singlets. Fixed spin projection alone does not exclude higher multiplicities. Compute $\langle S^2\rangle$ independently for every returned state.

The starting determinant matters. An iterative eigensolver that begins in a particular spatial symmetry block may converge there and miss a lower state of another symmetry. Use a reproducible dense random initial vector with projections on many configurations. Symmetrize it for the singlet driver. Require solver convergence and the desired spin. Neither property alone proves we have the lowest root. Below we independently test the spectrum near the crossing.

```python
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

r = 1.10/BOHR
angles = np.arange(60.,107.,2.)
energies = np.array([levels([r,r,np.deg2rad(t)]) for t in angles])
print("Endpoints and signed gaps / Eh")
for i in [0,-1]:
    print(angles[i],energies[i],energies[i,1]-energies[i,0])
assert np.prod(energies[[0,-1],1]-energies[[0,-1],0])<0
```

```text
Endpoints and signed gaps / Eh
60.0 [-38.3578418 -38.331099 ] 0.026742817348932135
106.0 [-38.4301142 -38.4661687] -0.036054473691521594
```

## 4 · Bracket a crossing without derivatives

Given a continuous signed gap with $c(a)c(b)<0$, an interval containing a zero can be halved each iteration. Keep the half that still has opposite signs. After $k$ halvings the bracket has width $(b-a)/2^k$. A gap threshold alone gives an angular error estimate only if the local slope is nonzero. In that case $\delta\theta\approx |c|/|dc/d\theta|$.

A discontinuous root switch can also produce opposite signs. The algorithm requires a small actual gap, counts iterations and raises if the interval collapses without one. Crossings where the gap just touches zero require a different strategy.

```python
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

qstar,history = crossing(r)
a = qstar[2]
v = np.array([0.,0.,.001])
slope = (gap(qstar+v)-gap(qstar-v))/.002
print("Angle / degrees",np.rad2deg(a),"gap / Eh",gap(qstar))
print("Bisections",len(history),"gap derivative / Eh per radian",slope)
print("Local angular error estimate / degrees",np.rad2deg(abs(gap(qstar)/slope)))
assert abs(gap(qstar))<1e-7 and abs(slope)>.01
```

```text
Angle / degrees 79.33167266845703 gap / Eh -3.08809333660065e-08
Bisections 18 gap derivative / Eh per radian -0.07552419464218474
Local angular error estimate / degrees 2.342755401338117e-05
```

## 5 · Independently diagonalize the complete determinant blocks

At the crossing, build the entire Hamiltonian for each spin projection. In the zero-projection sector the first two states should contain the singlet and the zero-projection member of the triplet. Compare the unordered pair so a reversed root index cannot cause a false mismatch. This check has different linear algebra but shares the integrals and Hamiltonian conventions.

```python
mol = gto.M(atom=list(zip("CHH",methylene(qstar))),unit="Bohr",basis="sto-3g",verbose=0)
_,h,eri = lowdin(mol)
for ne,expected in [((4,4),np.sort(levels(qstar))),((5,3),levels(qstar)[1:])]:
    n = comb(7,ne[0])*comb(7,ne[1])
    _,H = fci.direct_spin1.pspace(h,eri,7,ne,np=n)
    exact = np.linalg.eigvalsh(H)[:len(expected)]+mol.energy_nuc()
    print(ne,"dense minus iterative",exact-expected)
    assert np.max(abs(exact-expected))<2e-7
```

```text
(4, 4) dense minus iterative [-0. -0.]
(5, 3) dense minus iterative [0.]
```

## 6 · Inspect what the bracket certifies

Read the lower state from the sign of the gap. The residual need not decrease at every midpoint even though the bracket shrinks monotonically. The absolute energy zero is arbitrary, so both panels use differences.

```python
zero = levels(qstar).mean()
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
for j,col,name in [(0,sea,"Singlet"),(1,rust,"Triplet")]:
    ax.plot(angles,1000*(energies[:,j]-zero),color=col,label=name)
ax.scatter(np.rad2deg(a),0,color=ink,s=60,zorder=4)
ax.set(title="Equal CH lengths of 1.10 Å",xlabel="HCH / degrees",ylabel="Relative energy / mEh")
ax.legend()
bx.semilogy([np.rad2deg(b-a) for a,b,t,c in history],"o-",color=ink)
bx.set(title="Guaranteed bracket contraction",xlabel="Bisection index",ylabel="Width / degrees")
show(fig)
```

![Singlet and triplet methylene energies intersect as the bisection interval contracts.](../../figures/29-spin-crossing-1.png)

## 7 · Change the stretch while tracking the zero

Repeat the bracket calculation at several CH lengths. The angle of degeneracy itself changes. Hold the slider at the original 1.10 Å case and compare with the neighboring seam energies. The two states are equal within tolerance at every selected structure. Lowering the energy along this curve is a second task.

```python
radii = np.linspace(1.06,1.30,13)
roots = [crossing(d/BOHR)[0] for d in radii]
curve = np.array([levels(z).mean() for z in roots])
def panel(index):
    z = roots[index]
    x = methylene(z)[:,[0,2]]*BOHR
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    ax.plot(*x[[1,0,2]].T,color=ink,lw=4)
    for p,s in zip(x,"CHH"):
        ax.scatter(*p,color=ink if s=="C" else sea,s=520,zorder=3)
        ax.text(*p,s,ha="center",va="center",color="white",zorder=4)
    ax.set(xlim=(-1.25,1.25),ylim=(-.35,1.45),aspect="equal",title=f"Crossing at {np.rad2deg(z[2]):.2f}°")
    ax.axis("off")
    bx.plot(radii,1000*(curve-zero),"o-",color=sea)
    bx.scatter(radii[index],1000*(curve[index]-zero),s=85,color=rust,zorder=4)
    bx.set(title=f"CH = {radii[index]:.2f} Å",xlabel="Common CH / Å",ylabel="Relative seam energy / mEh")
    return fig

explore(panel,index=widgets.IntSlider(min=0,max=12,value=2,description="Length",continuous_update=False))
```

![Selected methylene structure and the energies of spin-degenerate geometries at different CH distances.](../../figures/29-spin-crossing-2.png)

## 8 · Worked investigation · can a crossing be improved?

Find the lowest discrete sample, estimate the energy recovered relative to the original crossing and identify the omitted direction. Even a zero slope in this scan would leave the antisymmetric stretch untested. At exact exchange symmetry its first derivative vanishes, so check the second derivative as well.

```python
j = np.argmin(curve)
print("Best sampled common length",radii[j],"energy recovered / mEh",1000*(zero-curve[j]))
assert 0<j<len(curve)-1 and curve[j]<zero
```

```text
Best sampled common length 1.2000000000000002 energy recovered / mEh 15.809782135292494
```

## Reading and source map

- [Harvey et al. (1998)](https://doi.org/10.1007/s002140050309) develop a crossing search for noninteracting states. Their molecular example differs from our methylene calculation.
- Compare [PySCF's singlet FCI](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/fci/direct_spin0.py), [fixed-projection FCI](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/fci/direct_spin1.py) and [spin diagnostics](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/fci/spin_op.py).
- [State-specific solutions and symmetry breaking](https://doi.org/10.1021/acs.jpca.3c00603) provides a complementary perspective on electronic state selection.

---

[Transporting a state around an intersection](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/28-geometric-phase.md) · [Minimum-energy crossing points](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/30-minimum-energy-crossing.md)