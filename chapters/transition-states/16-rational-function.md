# 16 · Partitioned rational function optimization

[← 15](../transition-states/15-mode-following.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 17](../transition-states/17-intrinsic-reaction-coordinate.md)  |  Helpful first [08](../classical-optimization/08-trust-regions.md) · [15](../transition-states/15-mode-following.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/16-rational-function.ipynb) · [Notebook](../../notebooks/16-rational-function.ipynb)

**Can we tame a Newton step when the curvature passes through zero?** We will derive the rational model, split it into uphill and downhill problems, find the hydrogen migration saddle of HCN ⇌ HNC and reuse the search for the identity substitution F⁻ + CH₃F ⇌ FCH₃ + F⁻. The two fluorines have different atom indices, even though the unlabeled products are chemically equivalent.

## 1 · Set up a real indefinite problem

Put H above the C–N bond, slightly closer to C. This is a local search and the initial elevated hydrogen supplies chemical information. We supply no bond constraints and no saddle coordinates. All positions entering PySCF are in bohr. Electronic energies include nuclear repulsion. The Hessian blocks $H_{Ai,Bj}$ use atom-major ordering.

Remove infinitesimal rigid motions by the SVD from Chapter 15. In optimization use unit masses and let $U$ denote the resulting orthonormal Cartesian vibrational eigenvectors. Set $f=U^Tg$ and $D=U^THU=\mathrm{diag}(d)$. At a bent triatomic $D$ is three by three.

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

guess = np.array([[.48,1.08,0.],[0,0,0],[1.19,0,0]])/BOHR
g0,H0 = derivatives(electronic(guess))
d0,U0 = modes(guess,H0,np.ones(3))
f0 = U0.T@g0
print("Curvatures",d0,"\nGradient components",f0,"\nNewton step",-f0/d0)
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
```

```text
Curvatures [-0.0611384  0.4646031  2.2050861]
Gradient components [-0.0313941  0.0215213 -0.0492234]
Newton step [-0.5134912 -0.046322   0.0223227]
```

## 2 · A rational continuation of a local quadratic

Work in numerical units of one bohr for the modal displacement $s$, so $s^Ts$ is dimensionless. A different reference length changes the model. The energy change model is

```math
R(s)=\frac{f^Ts+\tfrac12s^TDs}{1+s^Ts}.
```

Expanding $(1+s^Ts)^{-1}$ around zero shows that $R$ and its quadratic numerator agree through second order. For $s=t v$ with unit $v$, $R$ tends to the directional curvature divided by two as $|t|$ grows. An indefinite quadratic would keep falling in a negative direction.

Apply the quotient rule and set the derivative to zero,

```math
(1+s^Ts)\nabla R=f+Ds-2R s=0,\qquad
(D-\lambda I)s=-f,\qquad \lambda=2R.
```

Multiply this relation on the left by $s^T$ and eliminate $s^TDs$ from the definition of $R$. The remaining scalar equation is $f^Ts=\lambda$. Stacking the vector and scalar equations gives

```math
\begin{bmatrix}D&f\\ f^T&0\end{bmatrix}
\begin{bmatrix}s\\1\end{bmatrix}
=\lambda\begin{bmatrix}s\\1\end{bmatrix}.
```

The Rayleigh quotient of this symmetric matrix at $(s,1)$ is $2R$. The lowest eigenvalue gives the minimum, the highest gives the maximum, provided the final entry of the corresponding eigenvector is nonzero. Divide the whole vector by that entry. Setting it to one by hand without rescaling the other entries gives the wrong geometry.

## 3 · Which root should we follow?

In one dimension the roots are

```math
\lambda_\pm=\frac{d\pm\sqrt{d^2+4f^2}}{2},\qquad s_\pm=\lambda_\pm/f.
```

For $d<0$ and small nonzero $f$ the positive root gives $s_+\approx-f/d$. At $d=0$ the magnitude becomes one. The maximizing root for positive curvature and very small force can be enormous. A bounded energy model still needs a step safeguard. Use an eigenvalue solver to avoid cancellation in the scalar formula.

For a saddle, maximize on the one-dimensional target and minimize on its orthogonal complement. **Each block has its own denominator and shift**. Joining these two stationary steps differs from solving for one extreme root of the whole augmented matrix. At negligible projected gradient our local convention leaves that block fixed. A zero final entry for a nonzero gradient triggers an explicit failure.

```python
def rational(d,f,up):
    if np.linalg.norm(f) < 1e-12:
        return np.zeros_like(f)
    A = np.diag(np.r_[d,0.])
    A[:-1,-1] = A[-1,:-1] = f
    values,U = np.linalg.eigh(A)
    v = U[:,-1 if up else 0]
    if abs(v[-1]) < 1e-9:
        raise ArithmeticError("Near-infinite rational step. Choose another starting point.")
    return v[:-1]/v[-1]

def prfo(x,symbols="HCN",charge=0,basis="6-31g(d)",cap=.28,tol=2e-6):
    x = x.copy()
    path,previous = [],None
    for iteration in range(25):
        mf = electronic(x,symbols,charge,basis)
        g,H = derivatives(mf)
        d,U = modes(x,H,np.ones(len(x)))
        j = 0 if previous is None else np.argmax(abs(U.T@previous))
        overlap = 1. if previous is None else abs(U[:,j]@previous)
        previous = U[:,j]
        path.append((x.copy(),mf.e_tot,g,H,d,j,overlap))
        if np.max(abs(g)) < tol:
            if (d < -1e-6).sum()!=1 or d[j] >= -1e-6:
                raise RuntimeError("Stationary point has the wrong index or mode")
            return path
        f = U.T@g
        up = np.arange(len(d))==j
        step = np.empty_like(f)
        step[up] = rational(d[up],f[up],True)
        step[~up] = rational(d[~up],f[~up],False)
        dx = U@step
        x += (dx/max(1.,np.linalg.norm(dx)/cap)).reshape(x.shape)
    raise RuntimeError("Saddle search did not converge")
```

## 4 · Audit the two shifted equations

At the initial geometry print both the rational and Newton predictions. Compute the shifts by contracting $f$ with each candidate. A zero residual checks the algebra before the displacement cap. Rescaling the final joint step generally destroys the two exact shifted equations.

```python
for ind,up in [([0],True),([1,2],False)]:
    d,f = d0[ind],f0[ind]
    s = rational(d,f,up)
    lam = f@s
    R = (f@s+.5*(s*d)@s)/(1+s@s)
    print("uphill" if up else "downhill","step",s,"shift",lam,"2R",2*R)
    assert np.allclose((d-lam)*s+f,0) and np.isclose(lam,2*R)

path = prfo(guess)
print("k       E / Eh       max |g|     target d     overlap")
for k,(x,e,g,H,d,j,ov) in enumerate(path):
    print(f"{k}  {e:15.10f} {max(abs(g)):10.2e} {d[j]:12.7f} {ov:10.6f}")
xs,Es,gs,Hs = path[-1][:4]
print("Saddle in bohr\n",xs)
```

```text
uphill step [-0.4220325] shift 0.013249312374431704 2R 0.013249312374431702
downhill step [-0.0461145  0.0223015] shift -0.002090202000304288 2R -0.002090202000304282
```

```text
k       E / Eh       max |g|     target d     overlap
0   -92.7946572864   4.46e-02   -0.0611384   1.000000
1   -92.7909258017   3.21e-02   -0.1354092   0.994064
2   -92.7914199671   1.47e-03   -0.1525774   0.999394
3   -92.7914189741   6.32e-06   -0.1524773   0.999998
4   -92.7914189741   2.77e-09   -0.1524817   1.000000
Saddle in bohr
 [[ 0.7738023  2.1349004  0.       ]
 [ 0.0918413  0.0616275 -0.       ]
 [ 2.2901991 -0.1556237 -0.       ]]
```

## 5 · Compare the local models

Vary only the curvature in the first panel. Keep the magnitude of the actual initial target gradient and choose the eigenvector sign making it positive. For negative curvature both prescriptions approach each other far from zero. The vertical range clips large predictions. In the second panel the energies come from independent SCF solutions at the capped molecular steps.

```python
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.65),layout="constrained")
force = abs(f0[0])
grid = np.linspace(-.27,.15,421)
newton = np.divide(-force,grid,out=np.full_like(grid,np.nan),where=abs(grid)>1e-6)
ax.plot(grid,newton,"--",color=rust,label="Newton")
ax.plot(grid,(grid+np.hypot(grid,2*force))/(2*force),color=sea,label="Rational maximum")
ax.axvline(0,color=ink,lw=1)
ax.set(ylim=(-2,3),xlabel="Curvature / (hartree per bohr²)",ylabel="Step / bohr",title="A vanishing denominator")
ax.legend()
bx.plot([(row[1]-Es)*kcal for row in path],"o-",color=ink)
bx.axhline(0,color=sea,lw=1)
bx.set(title="The search can climb and descend",xlabel="Iteration",ylabel="E − saddle / (kcal/mol)")
show(fig)
```

![Uphill steps versus curvature near the Newton pole and actual HCN iteration energies.](../../figures/16-rational-function-1.png)

## 6 · Identify the unstable mode chemically

Restore isotopic masses. For mass-weighted eigenvector $u$ the Cartesian velocity with respect to amplitude is $v=M^{-1/2}u$. A pair distance $r_{ij}$ has slope

```math
\frac{d r_{ij}}{da}=\frac{(x_i-x_j)^T(v_i-v_j)}{r_{ij}}.
```

The signs for HC and HN must differ for the expected transfer. A single imaginary frequency on its own could describe an unrelated motion. Choose the phase so HC grows as the amplitude increases. Check that both displaced energies decrease.

```python
def slope(x,v,i,j):
    r = x[i]-x[j]
    return r@(v[i]-v[j])/np.linalg.norm(r)

def unstable(x,H,m,pairs):
    d,V = modes(x,H,np.array(m))
    assert d[0] < 0 < d[1]
    v = V[:,0].reshape(x.shape)/np.sqrt(m)[:,None]
    if slope(x,v,*pairs[0])<0:
        v *= -1
    slopes = np.array([slope(x,v,i,j) for i,j in pairs])
    print("Signed cm^-1",spectrum(d).round(1))
    print("Distance slopes in inverse √u",slopes)
    assert slopes[0]>0>slopes[1]
    return v

v = unstable(xs,Hs,[1.007825,12.,14.003074],[(0,1),(0,2),(1,2)])
a = np.linspace(-.5,.5,21)
geoms = [xs+t*v for t in a]
de = np.array([electronic(x).e_tot-Es for x in geoms])*kcal
assert max(de[9],de[11])<0
```

```text
Signed cm^-1 [-1226.9  2239.1  2858.2]
Distance slopes in inverse √u [ 0.1898134 -0.7107401  0.0240576]
```

## 7 · Inspect the two sides of the saddle

The dashed segments are distances, without any bond assignment. Rotate each frame so C–N stays horizontal. Read the asymmetry in the finite energy scan. The harmonic term alone would give a symmetric curve. Chapter 17 will let the descent direction change at every step.

```python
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

def panel(index):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    x = geoms[index]
    draw(ax,x)
    hc,hn = np.linalg.norm(x[1:]-x[0],axis=1)*BOHR
    ax.set_title(f"HC {hc:.3f} Å    ·    HN {hn:.3f} Å")
    bx.plot(a,de,"o-",color=sea,ms=4)
    bx.scatter(a[index],de[index],s=90,color=rust,zorder=4)
    bx.set(title="Frozen normal coordinate",xlabel="Amplitude / (bohr √u)",ylabel="E − saddle / (kcal/mol)")
    return fig

explore(panel,index=widgets.IntSlider(min=0,max=20,value=10,description="Sample",continuous_update=False))
```

![Moving hydrogen on the unstable HCN normal coordinate and the electronic energy cut.](../../figures/16-rational-function-2.png)

## 8 · Transfer the algorithm to an anionic substitution

Start with nearly axial fluorines and three hydrogens in a ring. Give the central carbon a small offset from the hydrogen plane and choose unequal initial C–F distances. The total nuclear charge is 27 and the anion has 28 electrons. Add diffuse heavy-atom functions with 6-31+G(d). This cell is more expensive because every step computes the full six-atom analytic Hessian. Atom order is F, C, F, H, H, H.

The electronic reference, gradient, Hessian and rigid-motion basis all change. The step code stays the same. An initial guess of this quality deliberately tests local convergence.

```python
theta = 2*np.pi*np.arange(3)/3
methyl = np.column_stack([1.07*np.cos(theta),1.07*np.sin(theta),np.zeros(3)])
sn = np.vstack([[0,0,-1.82],[0,0,.02],[0,0,1.84],methyl])/BOHR
exchange = prfo(sn,"FCFHHH",-1,"6-31+g(d)")
for k,(x,e,g,H,d,j,ov) in enumerate(exchange):
    print(k,e,np.linalg.norm(g),d[:3],ov,flush=True)

vex = unstable(x,H,[18.998403,12.,18.998403]+[1.007825]*3,[(0,1),(2,1)])
r = np.linalg.norm(x[[0,2]]-x[1],axis=1)*BOHR
assert abs(r[0]-r[1])<1e-4
print("amplitude     CF(left) Å   CF(right) Å    ΔE kcal/mol")
for t in [-.18,0.,.18]:
    displaced = x+t*vex
    r1,r2 = np.linalg.norm(displaced[[0,2]]-displaced[1],axis=1)*BOHR
    energy = electronic(displaced,"FCFHHH",-1,"6-31+g(d)").e_tot
    print(f"{t:8.2f} {r1:14.6f} {r2:14.6f} {(energy-e)*kcal:13.6f}")
    if t:
        assert energy < e and (r1-r2)*t>0
```

```text
0 -238.45133046330318 0.01473725670129423 [-0.1986944  0.0339393  0.0339393] 1.0
```

```text
1 -238.45164546386542 0.00036985529389324583 [-0.204198   0.0333571  0.0333571] 0.9997852714126971
```

```text
2 -238.45164570609893 3.976490577210601e-07 [-0.2040008  0.033345   0.033345 ] 0.999999805111662
```

```text
Signed cm^-1 [-636.8  348.   348.   360.  1191.1 1191.1 1386.  1545.8 1545.8 3405.9
 3607.8 3607.8]
Distance slopes in inverse √u [ 0.3308374 -0.3308376]
amplitude     CF(left) Å   CF(right) Å    ΔE kcal/mol
   -0.18       1.815293       1.878318     -0.155412
```

```text
    0.00       1.846805       1.846805      0.000000
    0.18       1.878318       1.815292     -0.155420
```

## 9 · Worked investigation · can the saddle energy give an activation barrier?

The two fluorines exchange roles on changing the sign of $t$. At the symmetric structure the first derivative of the sum of the two distances nearly cancels. Their difference changes to first order. This is why monitoring only the mean C–F distance can hide the reaction.

```python
sl = np.array([slope(x,vex,i,1) for i in (0,2)])
print("Slope of mean",sl.mean(),"slope of difference",sl[0]-sl[1])
assert abs(sl.mean())<1e-4
```

```text
Slope of mean -8.061589482077913e-08 slope of difference 0.6616749409945686
```

The local exchange test establishes a first-order saddle with the expected displacement. To report an electronic barrier, specify the reference. A separated fluoride plus methyl fluoride and an optimized entrance ion–dipole complex are distinct choices. They require further calculations at the same level and a check of connectivity. Thermal activation free energies would also need a thermodynamic convention. The three displaced structures cannot supply those quantities.

## Reading and source map

- [Banerjee, Adams, Simons and Shepard (1985)](https://doi.org/10.1021/j100247a015) gives the rational-function approach. Compare our separate roots and global cap with [geomeTRIC's restricted-step partitioned RFO](https://geometric.readthedocs.io/en/latest/transition.html).
- [Ishida, Morokuma and Komornicki (1977)](https://doi.org/10.1063/1.434152) study the HNC to HCN path. [Wladkowski, Allen and Brauman (1994)](https://doi.org/10.1021/j100102a018) treat the fluoride exchange reaction at higher levels of theory.
- [PySCF RHF gradients](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/grad/rhf.py) and [Hessians](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/hessian/rhf.py) provide the electronic derivatives. The partition, shifts, tracking and geometry loop above are implemented here.

---

[Saddle points and mode following](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/transition-states/15-mode-following.md) · [Following the intrinsic reaction coordinate](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/transition-states/17-intrinsic-reaction-coordinate.md)