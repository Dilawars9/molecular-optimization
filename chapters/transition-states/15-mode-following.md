# 15 · Saddle points and mode following

[← 14](../molecular-optimization/14-geometry-optimizer.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 16](../transition-states/16-rational-function.md)  |  Helpful first [02](../foundations/02-hessian.md) · [06](../classical-optimization/06-newton.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/15-mode-following.ipynb) · [Notebook](../../notebooks/15-mode-following.ipynb)

**How do you find a transition structure when ordinary optimization runs away from it?** Start with pyramidal ammonia close to inversion. Let all twelve Cartesian components change. We will seek the planar saddle without imposing planarity, test the curvature by displacing atoms and recover both pyramids. Chapters 02 and 08 examined symmetry at a known geometry. Here the geometry itself is unknown.

## 1 · What must be stationary?

Take the electronic ground-state model to be closed-shell RHF/6-31G(d), with nuclear repulsion included. Every geometry gets a fresh SCF calculation. Use bohr internally and hartree for energies. Let $x$ be the flattened vector of nuclear positions in atom-major order. At a stationary point $x_s$,

```math
E(x_s+p)=E_s+\tfrac12 p^T H_s p+O(\lVert p\rVert^3),\qquad g_s=0.
```

In an orthonormal vibrational basis a displacement along one Hessian eigenvector changes the energy to second order by half its eigenvalue times the squared amplitude. **Index one** means exactly one negative vibrational eigenvalue. A zero eigenvalue outside rigid motion makes a second-order diagnosis incomplete. Away from stationarity the omitted linear term can dominate. Negative curvature there is a lead for a search.

PySCF returns $T_{ABij}$, the derivative with respect to component $i$ on atom $A$ and component $j$ on atom $B$. Form $H_{3A+i,3B+j}$ by moving the second atom label behind the first component label. Symmetry alone is a weak test of a reshape. We will check the prediction by fresh energy calculations.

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

def ammonia(height):
    t = 2*np.pi*np.arange(3)/3
    ring = np.column_stack([np.cos(t),np.sin(t),np.zeros(3)])
    return np.vstack([[0,0,height],ring])/BOHR

def umbrella(x):
    a,b,c = x[1:]
    normal = np.cross(b-a,c-a)
    return BOHR*(x[0]-a)@normal/np.linalg.norm(normal)

initial = ammonia(.06)
mass = np.array([14.003074]+[1.007825]*3)
print("N H H H in Å\n",initial*BOHR)
print("Oriented height in Å",umbrella(initial))
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
N H H H in Å
 [[ 0.         0.         0.06     ]
 [ 1.         0.         0.       ]
 [-0.5        0.8660254  0.       ]
 [-0.5       -0.8660254  0.       ]]
Oriented height in Å 0.060000000000000005
```

## 2 · Build the space in which the index makes sense

Choose units of mass $m_A$ and repeat each value for three components to build $M$. In coordinates $y=M^{1/2}x$ the quadratic form is

```math
K=M^{-1/2}HM^{-1/2},\quad
t_{A\alpha}=\sqrt{m_A}e_\alpha,\quad
r_{A\alpha}=\sqrt{m_A}\, e_\alpha\times(x_A-\bar x).
```

Here $\bar x$ is the corresponding center of mass. Stack the three translations and three infinitesimal rotations in a tall matrix. In its full SVD, the left singular vectors after its numerical rank give an orthonormal complement $Q$. An economy SVD would throw away precisely the columns we need. Linear molecules lose one rotation. This rank test assumes a molecular length scale of a few bohr.

Diagonalize $Q^TKQ=V\mathrm{diag}(d)V^T$ and lift to $U=QV$. During optimization we use unit masses so $U$ is Cartesian. At the result use isotope masses to obtain actual mass-weighted modes. Rotation removal away from stationarity defines a local choice of directions. A rotation through a finite angle follows a curved orbit and its second derivative includes a gradient term.

```math
\tilde\nu_i=\frac{1}{2\pi c}\sqrt{\frac{|d_i|E_h}{a_0^2 m_u}}.
```

With SI constants divide by 100 for inverse centimeters. A negative printed number flags an imaginary frequency.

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

for weights in [np.ones(4),mass]:
    Q = complement(initial,weights)
    print("Basis shape",Q.shape,"orthogonality error",np.linalg.norm(Q.T@Q-np.eye(6)))
    assert Q.shape==(12,6)
```

```text
Basis shape (12, 6) orthogonality error 5.989936039747515e-16
Basis shape (12, 6) orthogonality error 4.466397155348978e-16
```

## 3 · Turn a minimizer into a mode follower

Write $p=Us$ and $f=U^Tg$. In these coordinates the local quadratic separates into $f_i s_i+d_i s_i^2/2$. Its stationary step is $-f_i/d_i$. At a good index-one saddle estimate the negative denominator already makes one direction ascend. Farther away, curvature can soften or change sign. Choose a target $j$ and replace the signed denominators explicitly,

```math
a_i=\max(|d_i|,\epsilon),\qquad
s_j=+f_j/a_j,\qquad s_{i\ne j}=-f_i/a_i .
```

Then $f_j s_j$ is positive for nonzero target force. The sum over all components can have either sign. Requiring a decrease in total energy at every step would reject legitimate moves. We use a displacement cap of 0.24 bohr and a curvature floor of 0.02 hartree per squared bohr. These are local safeguards. No global convergence theorem follows.

At the first point select the lowest eigenvalue. At subsequent points maximize $|u_i^T u_{\rm old}|$. A sign reversal of an eigenvector also reverses its projected gradient, leaving its Cartesian step unchanged. Overlap assumes the frames have stayed aligned. For an almost degenerate cluster, track the whole subspace with a projector.

```python
def follow(x,saddle=True):
    x,old = x.copy(),None
    rows = []
    for it in range(30):
        mf = electronic(x,"NHHH")
        g,H = derivatives(mf)
        d,U = modes(x,H,np.ones(4))
        j = 0 if old is None else np.argmax(abs(U.T@old))
        ov = 1. if old is None else abs(U[:,j]@old)
        old = U[:,j]
        f = U.T@g
        s = -f/np.maximum(abs(d),.02)
        if saddle:
            s[j] *= -1
        dx = U@s
        dx /= max(1.,np.linalg.norm(dx)/.24)
        rows.append((x.copy(),mf.e_tot,np.max(abs(g)),d[j],ov,g@dx))
        if np.max(abs(g)) < 1e-6:
            assert np.sum(d < -1e-6)==int(saddle) and np.min(abs(d))>1e-6
            return rows,mf,H
        x += dx.reshape(x.shape)
    raise RuntimeError("Inspect curvature, overlap and cap")

log,mf,H = follow(initial)
xs,Es = log[-1][:2]
print("step    height Å       E (Eh)      max |g|    d_target  overlap    g·dx")
for i,(x,e,err,dj,ov,work) in enumerate(log):
    print(f"{i:3} {umbrella(x):11.6f} {e:15.9f} {err:10.2e} {dj:10.5f} {ov:8.5f} {work:10.2e}")
assert abs(umbrella(xs)) < 2e-5
```

```text
step    height Å       E (Eh)      max |g|    d_target  overlap    g·dx
  0    0.060000   -56.173391525   1.33e-02   -0.08372  1.00000   4.89e-04
  1   -0.021978   -56.173387527   3.57e-03   -0.11355  0.99288   1.31e-04
  2    0.001034   -56.173325298   2.28e-04   -0.11911  0.99944   6.47e-08
  3   -0.000004   -56.173325266   6.37e-07   -0.11955  1.00000   3.88e-12
```

## 4 · Read the log as a prediction

The residual is the largest **unprojected** gradient component. A tiny step alone could result from a cap, a bad projection or a large Hessian. Read the last column as a first-order prediction for the proposed move. The last row records a proposal that we never take. Compare its scale with the initial row.

```python
fig,(ax,bx) = plt.subplots(1,2,figsize=(9,3.3),layout="constrained")
ax.plot([umbrella(row[0]) for row in log],"o-",color=sea)
ax.axhline(0,color=ink,lw=1)
ax.set(title="The inversion coordinate",xlabel="Iteration",ylabel="Signed height / Å")
bx.semilogy([row[2] for row in log],"o-",color=rust)
bx.axhline(1e-6,color=ink,ls="--",lw=1)
bx.set(title="Stop on the physical gradient",xlabel="Iteration",ylabel="Max |g| / (hartree per bohr)")
show(fig)
```

![Nitrogen approaches the hydrogen plane as the Cartesian force drops.](../../figures/15-mode-following-1.png)

## 5 · Check the spectrum with a second implementation

The PySCF routine uses a complex square root for imaginary frequencies. Give it the same masses and the original four-index Hessian layout. Splitting or mixing in a degenerate pair makes componentwise eigenvector comparisons misleading. Compare sorted signed wavenumbers instead.

```python
from pyscf.hessian.thermo import harmonic_analysis
d,U = modes(xs,H,mass)
tensor = H.reshape(4,3,4,3).transpose(0,2,1,3)
freq = harmonic_analysis(mf.mol,tensor,mass=mass)["freq_wavenumber"]
print("Our signed spectrum / cm^-1",spectrum(d).round(2))
print("PySCF / cm^-1",freq.round(2))
assert d[0]<0<d[1]
assert np.allclose(spectrum(d),np.sort(freq.real-abs(freq.imag)),atol=.2)
```

```text
Our signed spectrum / cm^-1 [-976.11 1735.57 1735.57 3829.53 4044.38 4044.38]
PySCF / cm^-1 [   0.  +976.11j 1735.57  +0.j   1735.57  +0.j   3829.53  +0.j
 4044.38  +0.j   4044.38  +0.j  ]
```

## 6 · Does the molecule actually move downhill?

For a mass-weighted unit vector $u$ choose $x(a)=x_s+a M^{-1/2}u$. The scalar $a$ has units of bohr times the square root of u. A Taylor expansion at both signs cancels the cubic and linear terms,

```math
\frac{E(a)-2E(0)+E(-a)}{a^2}=u^TKu+O(a^2).
```

Use an unstable and a stable vector. The dots below are actual displaced atoms, viewed obliquely to separate the hydrogens.

```python
amplitudes = np.linspace(-.24,.24,13)
def displaced(j,a):
    return xs+a*(U[:,j]/np.sqrt(np.repeat(mass,3))).reshape(4,3)

scans = {}
for j in (0,1):
    scans[j] = np.array([electronic(displaced(j,a),"NHHH").e_tot-Es for a in amplitudes])
    h = .01
    fd = sum(electronic(displaced(j,a),"NHHH").e_tot-Es for a in [-h,h])/h**2
    print(j,"energy curvature",fd,"analytic",d[j])
    assert abs(fd-d[j]) < 2e-4
assert np.all(scans[0][[0,-1]]<0) and np.all(scans[1][[0,-1]]>0)
```

```text
0 energy curvature -0.036053775573918756 analytic -0.03605699735715493
```

```text
1 energy curvature 0.11399298301739691 analytic 0.11399239895707208
```

## 7 · Move through the inversion

Switch the mode and move the sample index through 6. Predict where a harmonic approximation is least accurate. The two panels share the selected displacement. A line through a normal mode holds all other mode amplitudes fixed.

```python
def panel(mode,index):
    j = 0 if mode=="Inversion" else 1
    a = amplitudes[index]
    x = displaced(j,a)*BOHR
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    xy = x@np.array([[.84,.16],[.54,-.25],[0.,.95]])
    for h in xy[1:]:
        ax.plot(*np.array([xy[0],h]).T,color="#94a6b8",lw=4)
    for i,p in enumerate(xy):
        ax.scatter(*p,s=500,color=ink if i==0 else sea,zorder=4)
        ax.text(*p,"N" if i==0 else "H",ha="center",va="center",color="white",zorder=5)
    ax.set(xlim=(-1.3,1.3),ylim=(-.8,.8),aspect="equal",title=f"{mode}   ·   sample {index}")
    ax.axis("off")
    bx.plot(amplitudes,scans[j]*kcal,"o-",color=sea,label="RHF")
    bx.plot(amplitudes,.5*d[j]*amplitudes**2*kcal,"--",color=ink,label="Quadratic")
    bx.scatter(a,scans[j][index]*kcal,color=rust,s=95,zorder=5)
    bx.set(title="One direction through the saddle",xlabel="Amplitude / (bohr √u)",ylabel="ΔE / (kcal/mol)")
    bx.legend()
    return fig

explore(panel,mode=widgets.ToggleButtons(options=["Inversion","Stable"]),
        index=widgets.IntSlider(min=0,max=12,value=10,description="Sample",continuous_update=False))
```

![Molecular motion in ammonia beside the calculated energy and quadratic prediction.](../../figures/15-mode-following-2.png)

## 8 · Release the other degrees of freedom

Displace along the imaginary mode in both directions and switch off uphill tracking. The modified Newton minimizer uses positive denominators everywhere. The endpoints must have opposite oriented heights, small gradients and positive vibrational spectra. The three hydrogen labels stay fixed throughout. Permuting two would reverse the definition of the height.

```python
ends = []
for sign in (-1,1):
    path,ref,hess = follow(displaced(0,sign*.38),False)
    x,e = path[-1][:2]
    vibr = spectrum(modes(x,hess,mass)[0])
    assert min(vibr)>0
    print("height Å",umbrella(x),"barrier kcal/mol",(Es-e)*kcal,"modes",vibr.round(1))
    ends.append((umbrella(x),e))
assert ends[0][0]*ends[1][0]<0 and abs(ends[0][1]-ends[1][1])<1e-8
```

```text
height Å 0.36993700982492383 barrier kcal/mol 6.518686389332067 modes [1210.7 1851.3 1851.3 3683.8 3816.5 3816.5]
```

```text
height Å -0.3699370098256649 barrier kcal/mol 6.518686389184929 modes [1210.7 1851.3 1851.3 3683.8 3816.5 3816.5]
```

## 9 · Worked investigation · what happens if we start exactly at the saddle?

A downhill code that checks only the gradient could return the planar structure as an optimized molecule. Both signs of the displacement cost zero to first order. Our minimum search explicitly checks the index before returning. Even a positive-definite approximation to the Hessian cannot manufacture a nonzero step from an exactly vanishing gradient.

```python
try:
    follow(xs,False)
except AssertionError:
    print("The minimum test rejected the planar stationary structure.")
else:
    raise RuntimeError("Stationary-point classification changed")
```

```text
The minimum test rejected the planar stationary structure.
```

Both relaxed pyramids represent equivalent ammonia structures. Their agreement tests the inversion symmetry of the numerical calculation. Displacement followed by minimization shows the nearby basins. Chapter 17 will trace the entire steepest-descent curve and quantify integration error. The electronic barrier here omits zero-point motion, tunneling and correlation beyond RHF.

## Reading and source map

- [Baker, An algorithm for the location of transition states (1986)](https://doi.org/10.1002/jcc.540070402) develops eigenvector following. Compare its treatment of step sizes with our explicit curvature floor.
- [geomeTRIC transition-state optimization](https://geometric.readthedocs.io/en/latest/transition.html) describes practical mode selection and rational steps.
- Trace [PySCF RHF Hessian construction](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/hessian/rhf.py) and [harmonic analysis](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/hessian/thermo.py). Locate the mass factors and translation/rotation projection in the latter.

---

[Building a molecular geometry optimizer](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/molecular-optimization/14-geometry-optimizer.md) · [Partitioned rational function optimization](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/transition-states/16-rational-function.md)