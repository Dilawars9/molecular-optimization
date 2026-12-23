# 05 · Line searches and the Wolfe conditions

[← 04](../classical-optimization/04-gradient-descent.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 06](../classical-optimization/06-newton.md)  |  Helpful first [04](../classical-optimization/04-gradient-descent.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/05-line-search.ipynb) · [Notebook](../../notebooks/05-line-search.ipynb)

**When does a lower energy still make a poor step?** Compare a tiny displacement, a nearly optimal step on a line and a step that has gone too far. Then implement two search algorithms and run them to convergence on water. We will count rejected trials, verify the inequalities on every accepted update and connect Wolfe curvature to Chapter 07's Hessian updates.

Run all cells on a CPU. This chapter needs dot products and a first derivative. It uses RHF/6-31G and performs every energy and gradient calculation directly.

## 1 · Restrict the optimization to one line

Let $q$ be the current geometry and $p$ a direction held fixed during the search. Define

```math
\phi(\alpha)=E(q+\alpha p),\qquad
\phi'(\alpha)=g(q+\alpha p)^Tp,\qquad
\phi''(\alpha)=p^TH(q+\alpha p)p .
```

Descent requires $d_0=\phi'(0)\lt0$. If $p=-g$ the slope is minus the squared gradient norm. Normalizing $p$ rescales the coefficient that produces the same displacement. Always report whether the algorithm normalizes it. We use unnormalized gradients.

Our coordinates are $\sqrt{2}$ times the horizontal and vertical offsets of one H in a symmetric water geometry. Oxygen sits at the origin, the other hydrogen reflects across the z axis. The columns of $P$ below preserve displacement length. They map two coordinates in bohr to nine Cartesian entries. Differentiating $E(Pq)$ gives $P^Tg_x$.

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

## 2 · Determine what an exact line search would solve

For positive directional curvature $b=p^TBp$, the stationary point of the local quadratic is $\alpha_Q=-d_0/b$. The true line minimum need not occur there, because $b$ changes along the line. Locate a stationary point by bisection of the measured slope. We only claim a bracketed root. A negative-to-positive crossing suggests a local minimum.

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
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-9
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
p0 = -g0
d0 = g0@p0
def line(a):
    f,g = fg(q0+a*p0)
    return f,g@p0

h = .001
b = (line(h)[1]-line(-h)[1])/(2*h)
assert b > 0
lo,hi = 0.,6.
assert line(lo)[1] < 0 < line(hi)[1]
for _ in range(22):
    mid = (lo+hi)/2
    if line(mid)[1] > 0:
        hi = mid
    else:
        lo = mid
root = (lo+hi)/2
print(f"Initial slope {d0:.8f}   second derivative {b:.8f}")
print(f"Quadratic step {-d0/b:.5f}   bracketed stationary step {root:.5f}")
print("Residual directional derivative",line(root)[1])
assert abs(line(root)[1]) < 1e-7
```

```text
Initial slope -0.01927863   second derivative 0.00294471
Quadratic step 6.54686   bracketed stationary step 3.27362
Residual directional derivative 6.352143702963858e-09
```

For exact minimization with $p_k=-g_k$, the new gradient is orthogonal to the old one because $g_{k+1}^T p_k=0$. It need not vanish. Repeating line minimizations can zigzag across a narrow valley. More electronic calculations along one direction may achieve little improvement in the full gradient.

## 3 · Armijo sufficient decrease

Accept if the actual energy lies below a line with a prescribed fraction of the initial slope,

```math
\phi(\alpha)\leq\phi(0)+c_1\alpha d_0,\qquad 0\lt c_1\lt1.
```

Dividing by the negative quantity $\alpha d_0$ reverses the inequality. The measured decrease must be at least fraction $c_1$ of the linear prediction. Differentiability ensures small positive steps pass because the ratio tends to one. If the gradient is Lipschitz along the segment, Chapter 04's upper bound gives the sufficient interval

```math
0\lt\alpha\leq\frac{2(1-c_1)(-d_0)}{L\|p\|^2}.
```

Repeatedly multiply a positive initial trial by a number between zero and one. Eventually this reaches the interval in exact arithmetic. A finite trial budget protects us when the computed gradient and energy disagree. For a transparent cost comparison each trial here requests both quantities. An energy-only implementation can defer the gradient until acceptance.

```python
def armijo(fun,q,f,g,p,initial=1.,c1=1e-4,shrink=.5):
    slope = g@p
    if slope >= 0 or initial <= 0 or not (0 < c1 < 1 and 0 < shrink < 1):
        raise ValueError("Check descent direction, length and parameters")
    a, trials = initial, []
    for _ in range(35):
        new_f,new_g = fun(q+a*p)
        trials.append((a,new_f,new_g@p))
        if new_f <= f+c1*a*slope:
            return a,new_f,new_g,trials
        a *= shrink
    raise RuntimeError("No acceptable step within budget")

a1,f1,g1,history = armijo(fg,q0,f0,g0,p0,initial=8.)
print("  α      actual ΔE / mEh      upper bound / mEh   slope")
for a,f,d in history:
    print(f"{a:5.2f}    {1e3*(f-f0):+12.5f}          {1e3*1e-4*a*d0:+10.5f}    {d:+.6f}")
tiny = armijo(fg,q0,f0,g0,p0,initial=.001)
print("Tiny step accepted",tiny[0],"  retained slope fraction",tiny[2]@p0/d0)
assert tiny[0]==.001 and tiny[2]@p0/d0 > .99
```

```text
  α      actual ΔE / mEh      upper bound / mEh   slope
 8.00      +168.14241            -0.01542    +0.115971
 4.00       -34.90397            -0.00771    +0.008308
Tiny step accepted 0.001   retained slope fraction 0.9998472232219252
```

## 4 · Add a curvature condition

The tiny step passed but left nearly the same slope. Weak Wolfe requires $\phi'(\alpha)\geq c_2d_0$. Strong Wolfe adds an upper bound to limit overshoot. In both cases impose Armijo and $0\lt c_1\lt c_2\lt1$.

```math
|\phi'(\alpha)|\leq c_2 |d_0|
\quad\Longleftrightarrow\quad
c_2d_0\leq\phi'(\alpha)\leq-c_2d_0.
```

On a positive quadratic the slope is $d_0+b\alpha$. Substituting into both tests gives two analytic windows.

```math
\text{Armijo: }\alpha\leq 2(1-c_1)\alpha_Q,\qquad
\text{strong curvature: }(1-c_2)\alpha_Q\leq\alpha\leq(1+c_2)\alpha_Q .
```

On a molecular line there may be multiple intervals. A finite scan only shows sampled points. **Experiment.** Adjust the two constants and the trial index. The green dots pass both tests. Compare the prediction above with the molecular data and inspect the slope at a rejected point.

```python
grid = np.linspace(0,6.4,65)
values,slopes = np.array([line(a) for a in grid]).T

def acceptance(c1,c2,index):
    bound = c1*grid*d0
    ok = (grid>0)&(values-f0<=bound)&(abs(slopes)<=-c2*d0)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.5,3.9),layout="constrained")
    ax.plot(grid,1e3*(values-f0),color=ink,label="RHF")
    ax.plot(grid,1e3*bound,color=rust,ls="--",label="Armijo limit")
    ax.scatter(grid[ok],1e3*(values[ok]-f0),s=23,color=sea,label="Pass both",zorder=4)
    bx.axhspan(c2*d0,-c2*d0,color="#cbece8")
    bx.plot(grid,slopes,color=ink)
    bx.axhline(0,lw=.9,color=sea)
    for axis,y in [(ax,1e3*(values-f0)),(bx,slopes)]:
        axis.axvline(grid[index],color=gold,lw=1.3)
        axis.scatter(grid[index],y[index],color=gold,zorder=6,s=65)
        axis.set_xlabel("Step coefficient α")
    ax.set(title="Sufficient decrease",ylabel="Energy change (mEh)")
    ax.legend(fontsize=8)
    bx.set(title=f"α = {grid[index]:.1f}   ·   "+("accept" if ok[index] else "reject"),
           ylabel="Directional slope (Eh per unit α)")
    return fig

explore(acceptance,c1=widgets.FloatSlider(min=.001,max=.2,value=.05,step=.001,
        description="Decrease",readout_format=".3f",continuous_update=False),
        c2=widgets.FloatSlider(min=.25,max=.95,value=.4,step=.05,description="Curvature",
        continuous_update=False),index=widgets.IntSlider(min=1,max=64,value=40,
        description="Trial index",continuous_update=False))
```

![Water line energy and directional slope with adjustable Armijo line and strong Wolfe band.](../../figures/05-line-search-1.png)

## 5 · Implement expansion, bracketing and zoom

Start at one. If the energy decreases and the slope remains too negative, double the coefficient. A failure of sufficient decrease or a rise relative to a previous acceptable energy creates a bracket. A nonnegative slope after sufficient decrease can also close it.

Inside `zoom`, **lo** denotes the preferred endpoint satisfying Armijo. It can be numerically larger than **hi**. Bisect the interval. If the midpoint violates Armijo or fails to improve the preferred endpoint, move the other end inward. Otherwise test curvature. When the midpoint derivative points uphill toward **hi**, move **hi** to the former **lo** before promoting the midpoint. This keeps a descent direction into the new bracket.

The search assumes a smooth line with reliable evaluations and imposes a finite cap. It raises an exception if the available interval cannot supply a step. A production implementation also handles invalid geometries, SCF failures and near-duplicate floating-point steps.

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

for start in (1.,4.,8.):
    a,v,g,trace = strong_wolfe(fg,q0,f0,g0,p0,initial=start)
    print("Trials", [round(float(t[0]),5) for t in trace], "  final slope",round(g@p0,7))
    assert v <= f0+1e-4*a*d0 and abs(g@p0) <= -.4*d0
```

```text
Trials [1.0, 2.0, 4.0, 3.0]   final slope -0.0026245
Trials [4.0, 2.0, 3.0]   final slope -0.0026245
Trials [8.0, 4.0, 2.0, 3.0]   final slope -0.0026245
```

## 6 · Check the implementation against SciPy

The inequalities specify a set of acceptable coefficients. Different interpolation policies can return different members. Give SciPy the same initial energy and gradient, independently evaluate its returned step and compare the acceptance conditions. Neither this comparison nor the bisection root enters our optimization loop.

```python
from scipy.optimize import line_search
a_lib = line_search(lambda q: fg(q)[0],lambda q: fg(q)[1],q0,p0,
                    gfk=g0,old_fval=f0,c1=1e-4,c2=.4,amax=12.)[0]
assert a_lib is not None
v,d = line(a_lib)
print(f"SciPy α {a_lib:.6f}   exact-line reference {root:.6f}   slope {d:+.6e}")
assert v <= f0+1e-4*a_lib*d0 and abs(d) <= -.4*d0
```

```text
SciPy α 3.200683   exact-line reference 3.273616   slope -7.243306e-04
```

## 7 · Optimize the molecule and audit each trial

Pass the accepted energy and gradient forward to avoid paying twice. Both methods start with the same proposed coefficient of four on every outer iteration. Keep the initial evaluation and all rejected samples in the accounting. Never use the number of iterations as a proxy for electronic cost without this information.

```python
def optimize(search,limit=100):
    q = q0.copy()
    f,g = fg(q)
    trace = [(1,f,np.linalg.norm(g),0.,0.)]
    for k in range(limit):
        if np.linalg.norm(g) < tol:
            return q,np.array(trace)
        p = -g
        a,v,h,trial = search(fg,q,f,g,p,initial=4.)
        assert v <= f+1e-4*a*(g@p)
        if search is strong_wolfe:
            assert abs(h@p) <= .4*abs(g@p)
        s,y = a*p,h-g
        trace.append((trace[-1][0]+len(trial),v,np.linalg.norm(h),a,s@y))
        q,f,g = q+s,v,h
    raise RuntimeError("Outer iteration limit")

results = {}
for search in [armijo,strong_wolfe]:
    q,trace = optimize(search)
    results[search.__name__] = q,trace
    calls = int(trace[-1,0])
    print(f"{search.__name__:14} {len(trace)-1} moves   {calls} calls   "
          f"{calls-len(trace)} rejected   residual {trace[-1,2]:.2e}")
```

```text
armijo         22 moves   31 calls   8 rejected   residual 4.19e-06
```

```text
strong_wolfe   15 moves   28 calls   12 rejected   residual 2.35e-06
```

## 8 · Why a quasi-Newton optimizer cares about the slope

For an accepted step let $s=\alpha p$ and $y=g_{\rm new}-g$. Weak Wolfe already provides

```math
s^Ty=\alpha[\phi'(\alpha)-d_0]\geq\alpha(c_2-1)d_0\gt0.
```

This positive curvature pair is the input to BFGS. Armijo alone gives no such theorem, even if every measured pair in a particular run happens to be positive. A stronger curvature test can require more rejected steps. Compare residuals against both budgets.

```python
assert min(results["strong_wolfe"][1][1:,4]) > 0
fig,axes = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
for (name,(_,t)),color in zip(results.items(),[rust,sea]):
    for ax,x in zip(axes,[np.arange(len(t)),t[:,0]]):
        ax.semilogy(x,t[:,2],".-",label=name.replace("_"," ").title(),color=color)
for ax,label in zip(axes,["Accepted steps","Energy + gradient evaluations"]):
    ax.axhline(tol,ls=":",color=ink,lw=1)
    ax.set(title=label,xlabel=label,ylabel="Gradient norm (Eh/bohr)")
axes[0].legend(fontsize=8)
show(fig)
```

![Gradient residual against accepted moves and actual electronic evaluations for two line searches.](../../figures/05-line-search-2.png)

## 9 · Worked challenge, an Armijo step with negative curvature

Test the first small step in stretched hydrogen fluoride at 3 bohr. Compress the bond by 0.05 bohr. A bond in the attractive region can release energy **and** develop a steeper restoring slope as it contracts. Compute the curvature pair and diagnose whether it would be safe for a positive-definite update.

```python
def hf(r):
    m = solve("FH",[[0,0,0],[0,0,r]])
    return m.e_tot,m.nuc_grad_method().kernel()[1,2]
f,g = hf(3.)
v,d = hf(2.95)
s = -.05
print(f"Energy change {v-f:+.7f} Eh   slopes {g:.7f} → {d:.7f}   s·y {s*(d-g):+.7f}")
assert v <= f+1e-4*s*g and s*(d-g) < 0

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

for q,_ in results.values():
    audit(q)
```

```text
Energy change -0.0065680 Eh   slopes 0.1303716 → 0.1323337   s·y -0.0000981
OH 0.949633 Å   angle 111.54391°   E -75.9853591763 Eh
Max Cartesian gradient 5.894e-06 Eh/bohr
OH 0.949632 Å   angle 111.54484°   E -75.9853591764 Eh
Max Cartesian gradient 2.942e-06 Eh/bohr
```

The energy-only test accepts the compression. The curvature pair is negative, so a positive-definite matrix cannot map $s$ to $y$. This example motivates two different responses. Chapter 06 inspects the Hessian and modifies the step. Chapter 07 protects an approximation learned from gradient differences.

## 10 · Worked challenge, respect a maximum displacement

Suppose a geometry driver refuses to move more than 0.10 bohr along the initial water direction. Convert this length into a coefficient by dividing by the norm of the direction. Can the search satisfy the requested strong curvature reduction before hitting that limit? Probe the admissible range. An exhausted search should report failure instead of labeling a smaller Armijo step as a Wolfe step.

```python
cap = .10/np.linalg.norm(p0)
trial_grid = np.linspace(0,cap,9)
sampled = np.array([line(t)[1] for t in trial_grid])
print(f"Maximum α {cap:.5f}   sampled |slope| minimum {min(abs(sampled)):.6f}")
print(f"Strong curvature upper limit {.4*abs(d0):.6f}")
try:
    strong_wolfe(fg,q0,f0,g0,p0,initial=cap/2,cap=cap)
except RuntimeError as error:
    print("Expected diagnostic",error)
else:
    raise AssertionError("An unexpectedly acceptable trial requires investigation")
```

```text
Maximum α 0.72021   sampled |slope| minimum 0.016814
Strong curvature upper limit 0.007711
Expected diagnostic No Wolfe bracket within the allowed interval
```

The sampled slopes are evidence about this specific search. A finite grid cannot prove infeasibility at every unsampled point. If a physical constraint truly requires such a short step, the algorithm can explicitly relax its curvature condition or adopt a radius-based approach. It must still protect an inverse Hessian update against unreliable curvature pairs.

## Reading and source map

- [Armijo, Pacific Journal of Mathematics 16, 1–3 (1966)](https://msp.org/pjm/1966/16-1/pjm-v16-n1-p01-p.pdf) develops a decrease test under gradient regularity.
- [Wolfe, SIAM Review 11, 226–235 (1969)](https://doi.org/10.1137/1011036) motivates the second condition. See also [Numerical Optimization, chapter 3](https://doi.org/10.1007/978-0-387-40065-5) for the strong-Wolfe zoom algorithm.
- [SciPy line_search](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.line_search.html) documents the independent check. Its source links lead to interpolation safeguards that our bisection implementation omits.

---

[Steepest descent and the choice of metric](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/classical-optimization/04-gradient-descent.md) · [Newton steps and negative curvature](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/classical-optimization/06-newton.md)