# 07 · Learning curvature with BFGS and L-BFGS

[← 06](../classical-optimization/06-newton.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 08](../classical-optimization/08-trust-regions.md)  |  Helpful first [05](../classical-optimization/05-line-search.md) · [06](../classical-optimization/06-newton.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/07-quasi-newton.ipynb) · [Notebook](../../notebooks/07-quasi-newton.ipynb)

**Can a sequence of forces teach us curvature without an analytic Hessian?** We will construct both forms of BFGS, derive the limited-memory recursion and compare their matrix actions before optimizing anything. Then we optimize symmetric water and a distorted, unconstrained formaldehyde molecule. An independent analytic Hessian is reserved for validation.

Run on a CPU. This notebook runs independently of the earlier chapters. Within this chapter run the cells in order. We use RHF/6-31G, hartree and bohr. A gradient is the negative of a force.

## 1 · What two gradients actually measure

Suppose a line search accepts $q_+=q+s$. Set $y=g(q+s)-g(q)$. Integrating the derivative of the gradient along that segment gives

```math
y=\int_0^1 \nabla^2E(q+ts)s\,dt=\bar B s.
```

The pair samples the **average** Hessian in one direction. For a quadratic the Hessian is constant. For a molecule a long step can mix regions with different curvature.

Write $B$ for an approximate Hessian and $H$ for an approximate inverse. The secant conditions are $B_+s=y$ or $H_+y=s$. A symmetric matrix of dimension $n$ has $n(n+1)/2$ independent entries. A single nonzero displacement supplies only $n$ scalar equations. We need another principle to choose an update. Positive definiteness would require $s^Ty=s^TB_+s\gt0$.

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
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
```

## 2 · Measure a real secant before approximating it

Our two displacements describe symmetric water. The H centers are at $(\pm q_1/\sqrt2,0,q_2/\sqrt2)$ in bohr. The map $x=Pq$ preserves lengths, so multiplying the full gradient by $P^T$ gives the reduced gradient. Pick a downhill trial and print its measured curvature. The Rayleigh quotient of the averaged Hessian along this step is $s^Ty/(s^Ts)$.

```python
P = np.array([[0,0,0,1,0,0,-1,0,0],
              [0,0,0,0,0,1, 0,0,1]],dtype=float).T/np.sqrt(2)
np.testing.assert_allclose(P.T@P,np.eye(2),atol=1e-14)

def geometry(r_ang,angle_deg):
    t = np.deg2rad(angle_deg)/2
    return np.sqrt(2)*r_ang/BOHR*np.array([np.sin(t),np.cos(t)])

def physical(q):
    return np.linalg.norm(q)*BOHR/np.sqrt(2), 2*np.rad2deg(np.arctan2(*q))

def solve(symbols,xyz):
    mol = gto.M(atom=list(zip(symbols,xyz)),basis="6-31g",unit="Bohr",verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = (1e-12, 1e-7) if symbols == "COHH" else (1e-13, 1e-9)
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF failed. Inspect the trial geometry.")
    return mf

def water(q):
    if np.min(q) <= 0:
        raise ValueError("Outside the chosen water coordinate chart")
    return solve("OHH",(P@q).reshape(3,3))

def fg(q):
    mf = water(q)
    return mf.e_tot, P.T@mf.nuc_grad_method().kernel().ravel()

q0 = geometry(1.12,92.)
tol = 1e-5  # Euclidean norm in the two-dimensional subspace, Eh/bohr

f0,g0 = fg(q0)
s0 = -2*g0
f1,g1 = fg(q0+s0)
y0 = g1-g0
print("s (bohr)",s0,"   y (Eh/bohr)",y0)
print("s·y (Eh)",s0@y0,"   sampled curvature",s0@y0/(s0@s0))
assert f1 < f0 and s0@y0 > 0
```

```text
s (bohr) [-0.1580202 -0.2283509]    y (Eh/bohr) [-0.0534916 -0.0414992]
s·y (Eh) 0.01792913858206969    sampled curvature 0.23250014685147122
```

## 3 · Build the direct BFGS update from two rank-one terms

Start with a symmetric positive-definite $B$. First remove its action along $s$ by subtracting the symmetric rank-one matrix $(Bs)(Bs)^T/(s^TBs)$. The result annihilates $s$. Next add a rank-one term along $y$ that maps $s$ exactly to $y$.

```math
B_+=B-\frac{Bss^TB}{s^TBs}+\frac{yy^T}{y^Ts}.
```

Test positivity on a nonzero $z$. The first two contributions are nonnegative by Cauchy–Schwarz in the B inner product. Equality requires $z$ parallel to $s$. The final term is then strictly positive since $s^Ty$ is positive. This proves preservation of positive definiteness. The rank construction is one choice among several secant updates.

## 4 · Derive the inverse action and check both forms

To solve $B_+u=v$, multiply by $s^T$. The secant condition gives $y^Tu=s^Tv$. Substitute this into the direct update and rearrange with $\rho=1/(s^Ty)$.

```math
Bu= v-\rho y s^Tv + Bs\frac{s^TBu}{s^TBs}.
```

Thus $u=w+\gamma s$ with $w=H(I-\rho ys^T)v$. Imposing $y^Tu=s^Tv$ gives $\gamma=\rho(s^Tv-y^Tw)$. Combine terms to obtain

```math
H_+=(I-\rho sy^T)H(I-\rho ys^T)+\rho ss^T.
```

A literal matrix product costs cubic work for dense matrices. Expand the products and reuse $Hy$ to implement a quadratic-cost update. Protect the denominator using a relative curvature threshold. This angle-based test does not bound the absolute size of an update in the presence of very small noisy gradients.

```python
def good_pair(s,y):
    return s@y > 1e-10*np.linalg.norm(s)*np.linalg.norm(y)

def direct(B,s,y):
    if not good_pair(s,y):
        return B.copy()
    Bs = B@s
    return B-np.outer(Bs,Bs)/(s@Bs)+np.outer(y,y)/(s@y)

def inverse(H,s,y):
    if not good_pair(s,y):
        return H.copy()
    rho = 1/(s@y)
    Hy = H@y
    return (H-rho*(np.outer(Hy,s)+np.outer(s,Hy))
            +rho*(1+rho*(y@Hy))*np.outer(s,s))

I = np.eye(2)
B1,H1 = direct(I,s0,y0),inverse(I,s0,y0)
print("Updated B\n",B1,"\nUpdated H\n",H1)
np.testing.assert_allclose(B1@s0,y0,atol=1e-12)
np.testing.assert_allclose(H1@y0,s0,atol=1e-12)
np.testing.assert_allclose(B1@H1,I,atol=1e-12)
assert np.linalg.eigvalsh(H1).min() > 0
```

```text
Updated B
 [[ 0.8357832 -0.3441152]
 [-0.3441152  0.4198642]]
Updated H
 [[1.8058662 1.4800643]
 [1.4800643 3.594764 ]]
```

## 5 · Derive L-BFGS by applying the factors to a vector

Storing an inverse Hessian requires $n^2$ numbers. Suppose we retain only the last $m$ accepted curvature pairs. Define $V_i=I-\rho_i s_i y_i^T$. The newest update applied to $v$ is

```math
H_{i+1}v=V_i H_i V_i^T v+\rho_i s_i(s_i^T v).
```

Apply the right factor first. Store $\alpha_i=\rho_i s_i^Tv$, then replace $v$ by $v-\alpha_i y_i$. Repeat newest to oldest. At the center multiply by a scalar initial inverse $\gamma I$. On the return pass, oldest to newest, compute $\beta_i=\rho_i y_i^Tr$ and add $(\alpha_i-\beta_i)s_i$ to $r$. This is the two-loop recursion.

Minimizing $\lVert \gamma y-s\rVert^2$ for the latest pair gives $\gamma=s^Ty/(y^Ty)$. This scale is positive for accepted pairs. Starting again with this scale each iteration and discarding old pairs changes the model relative to dense BFGS. Verify agreement by replaying **identical** pairs from **identical** initial scales.

```python
def two_loop(v,pairs,gamma):
    q = v.copy()
    saved = []
    for s,y in reversed(pairs):
        alpha = s@q/(s@y)
        q -= alpha*y
        saved.append(alpha)
    r = gamma*q
    for (s,y),alpha in zip(pairs,reversed(saved)):
        beta = y@r/(s@y)
        r += (alpha-beta)*s
    return r

def scaled_action(v,pairs):
    if not pairs:
        return v.copy()
    s,y = pairs[-1]
    return two_loop(v,pairs,(s@y)/(y@y))

s1 = -.3*H1@g1
y1 = fg(q0+s0+s1)[1]-g1
pairs = [(s0,y0),(s1,y1)]
assert all(good_pair(s,y) for s,y in pairs)
dense = .7*I
for s,y in pairs:
    dense = inverse(dense,s,y)
for v in np.eye(2):
    np.testing.assert_allclose(two_loop(v,pairs,.7),dense@v,atol=1e-12)
print("Two-loop matrix reconstructed from basis vectors\n",
      np.column_stack([two_loop(v,pairs,.7) for v in I]))
```

```text
Two-loop matrix reconstructed from basis vectors
 [[0.9603952 0.7797662]
 [0.7797662 2.7740302]]
```

## 6 · Supply curvature with a line search

Use the strong-Wolfe search from Chapter 05. If $s=\alpha p$ and the initial directional derivative $d_0$ is negative, the final derivative satisfies $d_1\geq c_2d_0$. Therefore $s^Ty=\alpha(d_1-d_0)\geq\alpha(c_2-1)d_0\gt0$. The relative safeguard in section 4 still protects near-orthogonal pairs.

Trial lengths double until the line turns or a sufficient-decrease test fails. The inner bisection then refines that bracket. A cap prevents unbounded extrapolation. Here $c_2=0.9$ admits a broad range of steps, appropriate when we want to try a full quasi-Newton update first.

```python
def strong_wolfe(fun,q,f,g,p,initial=1.,c1=1e-4,c2=.4,cap=12.):
    d0 = g@p
    if d0 >= 0 or not (0 < c1 < c2 < 1 and 0 < initial <= cap):
        raise ValueError("Invalid Wolfe inputs")
    trials = []
    def sample(a):
        v,h = fun(q+a*p)
        trials.append((a,v,h@p))
        return v,h,h@p

    def zoom(lo,hi,flo):
        for _ in range(40):
            a = (lo+hi)/2
            v,h,d = sample(a)
            if v > f+c1*a*d0 or v >= flo:
                hi = a
            else:
                if abs(d) <= -c2*d0:
                    return a,v,h,trials
                if d*(hi-lo) >= 0:
                    hi = lo
                lo,flo = a,v
        raise RuntimeError("Zoom interval exhausted")

    prev,old,a = 0.,f,initial
    for k in range(25):
        v,h,d = sample(a)
        if v > f+c1*a*d0 or (k > 0 and v >= old):
            return zoom(prev,a,old)
        if abs(d) <= -c2*d0:
            return a,v,h,trials
        if d >= 0:
            return zoom(a,prev,v)
        if a == cap:
            break
        prev,old,a = a,v,min(2*a,cap)
    raise RuntimeError("No Wolfe bracket within the allowed interval")
```

## 7 · A single driver for both methods

The dense branch updates one inverse Hessian. The limited branch keeps at most $m$ pairs and never allocates a square approximation. The retained trace contains scalar diagnostics and copies of the current geometry for plotting. In a large calculation, stream or omit that history.

The first direction uses the identity in atomic units. Require descent at each iteration, verify the most recent dense secant residual and track all electronic evaluations. The gradient termination test uses the full vector provided by each molecular problem.

```python
def optimize(fun,start,memory=None,limit=80):
    if memory is not None and memory < 1:
        raise ValueError("Memory must be positive")
    q = start.copy()
    f,g = fun(q)
    H = np.eye(q.size) if memory is None else None
    pairs,log,positions = [],[],[]
    calls,skips = 1,0
    for k in range(limit+1):
        log.append([calls,f,np.linalg.norm(g)])
        positions.append(q.copy())
        if np.linalg.norm(g) < tol:
            return q,np.array(log),np.array(positions),skips
        if k == limit:
            break
        p = -(H@g if memory is None else scaled_action(g,pairs))
        assert g@p < 0
        a,v,h,trace = strong_wolfe(fun,q,f,g,p,c2=.9)
        calls += len(trace)
        s,y = a*p,h-g
        if good_pair(s,y):
            if memory is None:
                H = inverse(H,s,y)
                np.testing.assert_allclose(H@y,s,rtol=1e-7,atol=1e-11)
            else:
                pairs.append((s,y))
                pairs = pairs[-memory:]
        else:
            skips += 1
        q,f,g = q+s,v,h
    raise RuntimeError("Gradient tolerance not reached")

def audit(q):
    mf = water(q)
    cart = mf.nuc_grad_method().kernel()
    r, angle = physical(q)
    print(f"OH {r:.6f} Å   angle {angle:.5f}°   E {mf.e_tot:.10f} Eh")
    print(f"Max Cartesian gradient {abs(cart).max():.3e} Eh/bohr")
    assert np.linalg.norm(P.T@cart.ravel()) < tol
    assert abs(cart).max() < 2*tol
    # Independent reference from Chapter 02, rounded to the printed precision.
    assert abs(r-.9496306) < .0001 and abs(angle-111.54537) < .01

def report(label,result):
    q,t,_,skips = result
    print(f"{label:12} {len(t)-1:2d} moves  {int(t[-1,0]):2d} calls  "
          f"{skips} skipped   E {t[-1,1]:.10f}   norm {t[-1,2]:.2e}")
    assert np.all(np.diff(t[:,1]) <= 1e-11)

for m in [None,3]:
    run = optimize(fg,q0,m)
    report("Water "+("dense" if m is None else "m=3"),run)
    audit(run[0])
```

```text
Water dense   8 moves  10 calls  0 skipped   E -75.9853591764   norm 1.16e-06
OH 0.949631 Å   angle 111.54563°   E -75.9853591764 Eh
Max Cartesian gradient 8.194e-07 Eh/bohr
```

```text
Water m=3     7 moves   9 calls  0 skipped   E -75.9853591764   norm 1.11e-07
OH 0.949631 Å   angle 111.54539°   E -75.9853591764 Eh
Max Cartesian gradient 7.700e-08 Eh/bohr
```

## 8 · Remove symmetry constraints in formaldehyde

Use twelve Cartesian variables in atom order C, O, H, H. Unequal CH distances and a small out-of-plane distortion deliberately break symmetry. No geometry constraints are applied. Use SCF energy and orbital gradient tolerances of 1e-12 and 1e-7 for formaldehyde. Tighter thresholds can stall at numerical noise. The outer nuclear gradient target is 1e-5. Translation invariance gives zero net force. Rotations and translations mean two correct results can have different raw coordinates. Compare pair distances and energies instead.

A positive-definite approximate inverse on all twelve components is an optimization aid. Its eigenvalues do not give physical vibrational frequencies. We calculate those separately after convergence.

```python
xyz = np.array([[0.,0.,0.],[1.32,.06,0.],[-.64,.97,.13],[-.42,-.85,.04]])/BOHR
def formal(q):
    mf = solve("COHH",q.reshape(-1,3))
    grad = mf.nuc_grad_method().kernel()
    np.testing.assert_allclose(grad.sum(axis=0),0.,atol=1e-7)
    return mf.e_tot,grad.ravel()

def distances(q):
    x = q.reshape(-1,3)
    i,j = np.triu_indices(len(x),1)
    return BOHR*np.linalg.norm(x[i]-x[j],axis=1)

runs = {}
for m in [None,1,3,6]:
    label = "Dense" if m is None else f"m={m}"
    runs[label] = optimize(formal,xyz.ravel(),m)
    report(label,runs[label])
best = runs["Dense"][0]
for q,t,_,_ in runs.values():
    np.testing.assert_allclose(distances(q),distances(best),atol=2e-4,rtol=0)
    assert abs(t[-1,1]-runs["Dense"][1][-1,1]) < 1e-8
print("C–O, C–H, C–H, O–H, O–H, H–H in Å\n",distances(best))
```

```text
Dense        16 moves  17 calls  0 skipped   E -113.8083665463   norm 3.95e-06
```

```text
m=1          18 moves  22 calls  0 skipped   E -113.8083665462   norm 9.61e-06
```

```text
m=3          14 moves  17 calls  0 skipped   E -113.8083665463   norm 7.08e-06
```

```text
m=6          13 moves  14 calls  0 skipped   E -113.8083665463   norm 3.35e-06
C–O, C–H, C–H, O–H, O–H, H–H in Å
 [1.2101153 1.0815431 1.0815462 2.0024576 2.0024589 1.8402513]
```

## 9 · Explore memory length and the changing structure

**Experiment.** Compare memory one with memory six and dense BFGS. Select a fraction of a trajectory. The drawing projects the structure onto the original xy plane, while the annotated CO length and all six distances above use three dimensions. Look for steps that lower energy while increasing the gradient norm. Check how many calls the search spent between accepted points.

```python
def memory_view(method,percent):
    _,trace,path,_ = runs[method]
    k = round(percent*(len(path)-1)/100)
    pts = path[k].reshape(4,3)*BOHR
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.3,3.8),layout="constrained")
    for j in [1,2,3]:
        ax.plot(*pts[[0,j],:2].T,color=ink,lw=3)
    for atom,row,color in zip("COHH",pts,[ink,rust,sea,sea]):
        ax.scatter(*row[:2],s=510,color=color,zorder=3)
        ax.text(*row[:2],atom,color="white",ha="center",va="center",zorder=4)
    ax.set(aspect="equal",xlim=(-1.2,1.85),ylim=(-1.4,1.4),xticks=[],yticks=[],
           title=f"{method}   ·   step {k} of {len(path)-1}",
           xlabel=f"CO {distances(path[k])[0]:.5f} Å   ·   gradient norm {trace[k,2]:.2e}")
    ax.spines[["left","bottom"]].set_visible(False)
    for (label,(_,t,_,_)),color in zip(runs.items(),[ink,rust,sea,gold]):
        bx.semilogy(t[:,0],t[:,2],".-",label=label,color=color,lw=2.5 if label==method else 1.)
    bx.scatter(trace[k,0],trace[k,2],s=70,color=gold,edgecolor=ink,zorder=5)
    bx.set(title="Formaldehyde   ·   all 12 coordinates",xlabel="Energy + gradient evaluations",
           ylabel="Gradient norm (Eh/bohr)")
    bx.legend(fontsize=8,ncol=2)
    return fig

explore(memory_view,method=widgets.ToggleButtons(options=list(runs)),
        percent=widgets.IntSlider(min=0,max=100,value=30,description="Progress %",continuous_update=False))
```

![Formaldehyde coordinates from a selected optimization step and convergence for four memory choices.](../../figures/07-quasi-newton-1.png)

## 10 · Independently classify the final point

Compute an analytic Cartesian Hessian at the dense solution. Follow Chapter 02's projection through PySCF's harmonic analysis helper. Four nonlinear atoms give six internal modes. Positive squared frequencies and a small Cartesian gradient support a local minimum on this surface. Use the same check to reject an apparent convergence to a saddle.

```python
from pyscf.hessian import thermo
final = solve("COHH",best.reshape(4,3))
wn = thermo.harmonic_analysis(final.mol,final.Hessian().kernel())["freq_wavenumber"]
print("Unscaled RHF harmonic wavenumbers (cm⁻¹)",wn.round(2))
assert len(wn)==6 and abs(wn.imag).max() < 1e-5 and min(wn.real) > 0
fig,ax = plt.subplots(figsize=(8.2,3.1),layout="constrained")
ax.bar(np.arange(1,7),wn.real,color=sea,width=.62)
ax.set(title="Independent check   ·   formaldehyde",xlabel="Internal mode",ylabel="Wavenumber (cm⁻¹)")
show(fig)
```

```text
Unscaled RHF harmonic wavenumbers (cm⁻¹) [1328.81 1373.4  1673.44 1909.28 3207.39 3299.05]
```

![Harmonic wavenumbers at the optimized formaldehyde geometry from an independent analytic Hessian.](../../figures/07-quasi-newton-2.png)

## 11 · Worked challenge, a negative curvature pair and storage cost

Reverse the first measured gradient difference while keeping the displacement fixed. Any exact secant fit would now require negative curvature along that displacement. Confirm the safeguard skips it. A skip preserves positive definiteness and loses the latest curvature information. Repeated skips warrant checking derivative quality and the search.

For $n$ variables and $m$ pairs, a dense double-precision matrix needs $8n^2$ bytes. The pairs require $16mn$ bytes plus scalar coefficients and work vectors. Compute that difference without allocating a large array.

```python
np.testing.assert_array_equal(inverse(I,s0,-y0),I)
n,m = 30000,10
print(f"Dense {8*n*n/1e9:.2f} GB   pairs {16*m*n/1e6:.2f} MB")
print("These counts exclude electronic structure, work arrays and trajectory storage.")
```

```text
Dense 7.20 GB   pairs 4.80 MB
These counts exclude electronic structure, work arrays and trajectory storage.
```

Limited memory helps the optimizer's storage cost. It does not remove the cost of obtaining molecular forces. Comparing four separate optimizations of a small molecule illustrates the algebra and the cost accounting. It cannot establish a universal optimum for the memory length.

## Reading and source map

- [Fletcher, The Computer Journal 13, 317–322 (1970)](https://doi.org/10.1093/comjnl/13.3.317) is one of the original variable-metric contributions to BFGS.
- [Nocedal, Mathematics of Computation 35, 773–782 (1980)](https://doi.org/10.1090/S0025-5718-1980-0572855-7) introduces the limited-storage construction. Compare with [Numerical Optimization, chapters 6–7](https://doi.org/10.1007/978-0-387-40065-5).
- [PySCF harmonic analysis](https://pyscf.org/_modules/pyscf/hessian/thermo.html) · Inspect the projection in `harmonic_analysis`. For a production comparison, [SciPy BFGS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.BFGS.html) documents skip and damping strategies.

---

[Newton steps and negative curvature](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/classical-optimization/06-newton.md) · [Trust regions and the hard case](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/classical-optimization/08-trust-regions.md)