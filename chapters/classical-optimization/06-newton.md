# 06 · Newton steps and negative curvature

[← 05](../classical-optimization/05-line-search.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 07](../classical-optimization/07-quasi-newton.md)  |  Helpful first [02](../foundations/02-hessian.md) · [03](../foundations/03-derivatives.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/06-newton.ipynb) · [Notebook](../../notebooks/06-newton.ipynb)

**Why can an exact Hessian tell an optimizer to stretch an already stretched bond?** Newton's method seeks a zero of the gradient. A minimizer needs additional information about curvature. We will implement a local Newton step, examine a failed direction on hydrogen fluoride and construct a safeguarded molecular optimizer. Then we will test its convergence rate and its dependence on the coordinate system.

Run all cells on a CPU. We use RHF/6-31G with coordinates in bohr. The two-dimensional water calculation uses the same geometry and tolerance as Chapter 04. The hydrogen fluoride calculation has only one independent distance.

## 1 · Two routes to the Newton equation

Start from the gradient residual $g=\nabla E$. Linearize the equation $g(q+s)=0$,

```math
g(q+s)=g(q)+B(q)s+O(\|s\|^2),\qquad Bs_N=-g,\quad B=\nabla^2 E.
```

Alternatively expand the energy. Differentiating the quadratic with respect to the displacement gives exactly the same system,

```math
m(s)=E+g^Ts+\tfrac12s^TBs,\qquad \nabla_s m=g+Bs .
```

If $B$ is positive definite, completing the square gives $m(s)-m(s_N)=(s-s_N)^TB(s-s_N)/2$. Therefore the unique stationary point of this model minimizes it. In that case

```math
g^Ts_N=-s_N^TBs_N\lt0,\qquad
m(0)-m(s_N)=-\tfrac12g^Ts_N .
```

If $B$ is indefinite the quadratic is unbounded below along any negative mode. Solving the stationary equation still makes sense when $B$ is invertible. The returned step may point uphill.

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

## 2 · Build the Hessian that corresponds to the gradient

Set $x=Pq$ for symmetric water with H at $(\pm q_1/\sqrt{2},0,q_2/\sqrt{2})$ and O fixed at zero. Then $g=P^Tg_x$ and $B=P^TH_xP$. This simple expression relies on $P$ being independent of position. A nonlinear coordinate system generally contributes a second term.

PySCF's Hessian has indices $(A,B,\alpha,\beta)$. Transpose the atomic and Cartesian slots to flatten into $(3A+\alpha,3B+\beta)$. The analytic calculation includes orbital response. Verify both columns by differentiating reduced gradients at displaced geometries.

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

def fgh(q):
    mf = water(q)
    gx = mf.nuc_grad_method().kernel().ravel()
    tensor = mf.Hessian().kernel()
    H = tensor.transpose(0,2,1,3).reshape(9,9)
    B = P.T@H@P
    assert abs(B-B.T).max() < 1e-6
    return mf.e_tot, P.T@gx, (B+B.T)/2

f0,g0,B0 = fgh(q0)
h = 1e-4
check = np.column_stack([(fg(q0+h*v)[1]-fg(q0-h*v)[1])/(2*h) for v in np.eye(2)])
print("Projected Hessian (Eh/bohr²)\n",B0)
print(f"Finite-difference discrepancy {abs(check-B0).max():.3e}")
np.testing.assert_allclose(B0,check,rtol=0,atol=3e-6)
```

```text
Projected Hessian (Eh/bohr²)
 [[0.1997768 0.0179839]
 [0.0179839 0.1053328]]
Finite-difference discrepancy 3.248e-09
```

## 3 · Compute and interrogate one update

Use a linear solve. Forming an explicit inverse costs extra work and is unnecessary for a single right-hand side. If $B=V\Lambda V^T$, the coefficients along the eigenvectors are

```math
s_N=-\sum_i\frac{v_i^Tg}{\lambda_i}v_i.
```

Small eigenvalues can create large steps even when their corresponding forces are small. Print each modal coefficient, the linear solve residual and the error of the predicted energy. The test of $Bs_N+g$ concerns linear algebra. The test of the actual energy concerns whether the model is accurate over the proposed movement.

```python
p0 = np.linalg.solve(B0,-g0)
lam,V = np.linalg.eigh(B0)
print("λ, projected g, projected step\n",np.column_stack([lam,V.T@g0,V.T@p0]))
np.testing.assert_allclose(p0,-V@((V.T@g0)/lam),atol=1e-12)
np.testing.assert_allclose(B0@p0,-g0,atol=1e-12)
for fraction in [1.,.5,.25,.125]:
    s = fraction*p0
    pred = -(g0@s+.5*s@B0@s)
    actual = f0-water(q0+s).e_tot
    print(f"Fraction {fraction:.3f}   predicted drop {pred*1e3:+.4f}   "
          f"observed {actual*1e3:+.4f} mEh   ratio {actual/pred:+.4f}")
```

```text
λ, projected g, projected step
 [[ 0.1020242 -0.0979951  0.9605079]
 [ 0.2030854 -0.0983646  0.4843511]]
Fraction 1.000   predicted drop +70.8840   observed -26.6710 mEh   ratio -0.3763
Fraction 0.500   predicted drop +53.1630   observed +43.1774 mEh   ratio +0.8122
Fraction 0.250   predicted drop +31.0118   observed +29.8950 mEh   ratio +0.9640
Fraction 0.125   predicted drop +16.6134   observed +16.4814 mEh   ratio +0.9921
```

## 4 · A real negative curvature example

Fix F at the origin and move H along z. Take $r$ in bohr. The derivative $g$ is the z entry for H and the scalar curvature $b$ comes from the H,H,z,z Hessian element. At 3 bohr the attractive force points inward while curvature is negative. Newton's equation $s=-g/b$ predicts further extension. The local model has a maximum at that step.

By contrast, subtracting a small multiple of the gradient lowers the energy. Verify the signs with small moves. We avoid interpreting a distant extrapolation of the quadratic as reliable dissociation physics.

```python
def bond(r):
    m = solve("FH",[[0,0,0],[0,0,r]])
    return m.e_tot,m.nuc_grad_method().kernel()[1,2],m.Hessian().kernel()[1,1,2,2]

ref,slope,curv = bond(3.)
raw = -slope/curv
print(f"dE/dr {slope:+.7f}   d²E/dr² {curv:+.7f}   raw Newton step {raw:+.5f} bohr")
for s in [-.05,.05]:
    print(f"Move {s:+.2f} bohr   change {(bond(3+s)[0]-ref)*1e3:+.4f} mEh")
assert curv < 0 and raw*slope > 0 and bond(2.95)[0] < ref < bond(3.05)[0]
```

```text
dE/dr +0.1303716   d²E/dr² -0.0400082   raw Newton step +3.25862 bohr
```

```text
Move -0.05 bohr   change -6.5680 mEh
Move +0.05 bohr   change +6.4680 mEh
```

## 5 · Stabilize eigenvalues and restrict length

A positive floor $\delta$ gives $\widehat\lambda_i=\max(\lambda_i,\delta)$. Use these modified eigenvalues only in the step computation. The descent test follows from

```math
g^Ts=-\sum_i (v_i^Tg)^2/\widehat\lambda_i \lt 0
```

for nonzero $g$. Multiplying the step by a positive factor to cap its norm preserves this property. Flooring, a uniform level shift and a trust-region solution can give different directions. In particular, clipping a positive step length does not repair the sign of an uphill direction.

**Experiment.** Move from compressed HF through the inflection region and change the floor. The left panel shows the measured energy and the original quadratic. The right compares the raw and safeguarded step as functions of the expansion point. The raw step is clipped for display only. Read its actual value in the title. The gold dotted line shows the floored step before applying the cap, also clipped to the drawing range. Notice when the 0.45 bohr cap masks a change in floor.

```python
def direction(B,g,floor=.08,maximum=.45):
    if floor <= 0 or maximum <= 0:
        raise ValueError("Positive floor and cap required")
    lam,U = np.linalg.eigh(B)
    p = -U@((U.T@g)/np.maximum(lam,floor))
    return p/max(1.,np.linalg.norm(p)/maximum)

dist = np.linspace(1.45,3.45,41)
F,G,K = np.array([bond(r) for r in dist]).T
def compare_steps(index,floor):
    r = dist[index]
    delta = dist-r
    model = F[index]+G[index]*delta+.5*K[index]*delta**2
    safe = np.array([direction(np.array([[b]]),np.array([g]),floor)[0] for g,b in zip(G,K)])
    direct = np.divide(-G,K,out=np.full_like(G,np.nan),where=abs(K)>1e-10)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.5,3.9),layout="constrained")
    ax.plot(dist,1e3*(F-F.min()),color=ink,label="RHF")
    ax.plot(dist,1e3*(model-F.min()),"--",color=rust,label="Quadratic")
    ax.scatter(r,1e3*(F[index]-F.min()),s=58,color=gold,zorder=4)
    ax.set(title=f"HF at {r:.2f} bohr   ·   curvature {K[index]:+.3f}",
           ylabel="Above sampled minimum (mEh)",ylim=(-20,240))
    floored = -G/np.maximum(K,floor)
    bx.plot(dist,np.clip(floored,-1,1),ls=":",color=gold,label=f"Floor {floor:.2f}, before cap")
    bx.axhline(0,lw=1,color=ink)
    bx.plot(dist,np.clip(direct,-1,1),"o",ms=3,color=rust,label="Raw, clipped at ±1")
    bx.plot(dist,safe,color=sea,label="Modified, cap 0.45")
    bx.scatter(r,safe[index],color=gold,s=60,zorder=4)
    bx.axvline(r,ls=":",color=ink,lw=1)
    bx.set(title=f"Raw {direct[index]:+.3f}   ·   modified {safe[index]:+.3f}",
           ylabel="Signed step (bohr)",ylim=(-1.28,1.28))
    for axis in (ax,bx):
        axis.set_xlabel("H–F distance (bohr)")
        axis.legend(fontsize=8)
    return fig

explore(compare_steps,index=widgets.IntSlider(min=0,max=40,value=31,description="HF index",
        continuous_update=False),floor=widgets.FloatSlider(min=.02,max=.6,step=.02,value=.12,
        description="Floor",continuous_update=False))
```

![Hydrogen fluoride energy near the selected bond length and signed steps across the inflection.](../../figures/06-newton-1.png)

## 6 · Combine the modified solve with backtracking

A safe direction still needs a length test. Use the sufficient decrease inequality $E(q+\alpha p)\le E(q)+c_1\alpha g^Tp$ from Chapter 05. Begin with a unit step and halve until the inequality holds. A successful line search returns the gradient together with the accepted point.

To avoid repeating SCF work we retain the mean-field object for the last trial. Compute the expensive Hessian only at current, unconverged geometries. The following counts exclude the independent diagnostics above and below.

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

def newton(start,limit=25):
    last = {}
    def evaluate(q):
        m = water(q)
        last["mf"] = m
        return m.e_tot,P.T@m.nuc_grad_method().kernel().ravel()

    q = start.copy()
    f,g = evaluate(q)
    points,log,calls = [q.copy()],[],1
    for _ in range(limit):
        if np.linalg.norm(g) < tol:
            return np.array(points),np.array(log),calls
        T = last["mf"].Hessian().kernel()
        B = P.T@T.transpose(0,2,1,3).reshape(9,9)@P
        B = (B+B.T)/2
        p = direction(B,g)
        assert g@p < 0
        a,v,h,trials = armijo(evaluate,q,f,g,p)
        calls += len(trials)
        log.append([np.linalg.norm(g),np.linalg.eigvalsh(B)[0],np.linalg.norm(p),
                    a,np.linalg.norm(h),np.linalg.norm(B@p+g)])
        q,f,g = q+a*p,v,h
        points.append(q.copy())
    raise RuntimeError("Newton did not converge")

points,log,calls = newton(q0)
print("  norm g     min λ      norm p      α      next norm g   raw solve residual")
for row in log:
    print(" ".join(f"{v:10.3e}" for v in row))
print(len(log),"steps,",calls,"energy + gradient calls,",len(log),"Hessians")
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

audit(points[-1])
```

```text
  norm g     min λ      norm p      α      next norm g   raw solve residual
 1.388e-01  1.020e-01  4.500e-01  1.000e+00  3.674e-02  8.076e-02
 3.674e-02  1.229e-01  2.167e-01  1.000e+00  2.426e-03  7.758e-18
 2.426e-03  1.063e-01  1.584e-02  1.000e+00  1.188e-05  6.133e-19
 1.188e-05  1.053e-01  5.010e-05  1.000e+00  2.786e-10  1.694e-21
4 steps, 5 energy + gradient calls, 4 Hessians
OH 0.949631 Å   angle 111.54537°   E -75.9853591764 Eh
Max Cartesian gradient 1.947e-10 Eh/bohr
```

## 7 · Why quadratic convergence returns near a regular minimum

Assume the Hessian is Lipschitz with constant $L_H$ and its eigenvalues stay above $\mu>0$ near the solution. If the floor and length cap are inactive and the full step is accepted, the Newton equation cancels the linear term of the gradient.

```math
g(q+p)=\int_0^1[B(q+tp)-B(q)]p\,dt,\qquad
\|g(q+p)\|\leq\frac{L_H}{2}\|p\|^2
\leq\frac{L_H}{2\mu^2}\|g(q)\|^2 .
```

For the energy, the leading drop is $-g^Tp/2$ with a third-order remainder. For $c_1\lt1/2$ this eventually satisfies Armijo under these assumptions. The cancellation is visible in the final rows of the log. A small number of steps alone cannot establish asymptotic order. Plot both the residual and a diagnostic ratio. Early clipped steps need not follow the bound.

```python
norms = np.r_[log[:,0],log[-1,4]]
ratio = log[:,4]/log[:,0]**2
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
ax.semilogy(norms,"o-",color=sea)
ax.axhline(tol,color=ink,lw=1,ls=":")
ax.set(title="Water   ·   stationarity",xlabel="Accepted steps",ylabel="Gradient norm (Eh/bohr)")
full = (log[:,5]<1e-10)&(log[:,3]==1)
bx.bar(np.arange(len(log)),ratio,color=[sea if ok else rust for ok in full])
bx.set(title="Teal marks full Newton steps",xlabel="Step index",ylabel="Next norm / current norm²")
show(fig)
assert full[-1]
```

![Water gradient residuals and the ratio of the new norm to the square of the old norm.](../../figures/06-newton-2.png)

## 8 · Worked challenge, does a change of coordinates change the step?

Let $q=Dz$ for nonsingular constant $D$. Then $g_z=D^Tg$ and $B_z=D^TBD$. Solving $B_zp_z=-g_z$ gives $Dp_z=-B^{-1}g$. Verify that property and compare the capped and floored versions. A Euclidean sphere in one coordinate system becomes an ellipsoid in the other.

```python
D = np.diag([.3,2.])
gz,Bz = D.T@g0,D.T@B0@D
equivalent = D@np.linalg.solve(Bz,-gz)
np.testing.assert_allclose(equivalent,p0,atol=1e-12)
print("Unmodified steps",p0,equivalent)
print("Modified, original chart",direction(B0,g0))
print("Modified, rescaled chart",D@direction(Bz,gz))
assert np.linalg.norm(direction(B0,g0)-D@direction(Bz,gz)) > .01
```

```text
Unmodified steps [-0.3025647 -1.0322916] [-0.3025647 -1.0322916]
Modified, original chart [-0.1265703 -0.4318332]
Modified, rescaled chart [-0.054007  -0.8248432]
```

For a nonlinear map $q(z)$ the Hessian acquires $\sum_i g_i\nabla_z^2 q_i$, which vanishes at exact stationarity. Away from stationarity, even the unmodified Newton direction may depend on that nonlinear choice. For a free molecule, translations and rotations also complicate a raw Cartesian solve. Here the two-coordinate chart removed those motions explicitly.

## 9 · Cost and limits

Count one molecular Hessian per attempted Newton direction. The cost includes orbital response and storage of many second derivatives. On a larger molecule a sequence of additional gradient calls can be cheaper. Chapter 07 replaces repeated second derivatives with observed changes of the gradient. Chapter 08 replaces the heuristic cap with a constrained quadratic minimization.

## 10 · Recover the missing angular curvature

Verify the nonlinear term directly on our original water geometry. Let $t$ be the full bond angle in radians and $R$ the common bond length in bohr. Then

```math
q(t)=\sqrt{2}R(\sin(t/2),\cos(t/2))^T,\qquad
q'(t)=\tfrac12(q_2,-q_1)^T,\quad q''(t)=-q(t)/4.
```

Differentiate the angular slope $g^Tq'$ using the product rule. The exact curvature is $(q')^TBq'+g^Tq''$. The second term can even change the sign of the measured curvature when the molecular gradient is large. Compare both predictions with independent RHF energies along the curved path.

```python
t0 = np.deg2rad(92.)
tangent = np.array([q0[1],-q0[0]])/2
linear_part = tangent@B0@tangent
geometric = -g0@q0/4
def angular(t):
    return water(geometry(1.12,np.rad2deg(t))).e_tot

dt = .001
measured = (angular(t0+dt)-2*f0+angular(t0-dt))/dt**2
print(f"Projected {linear_part:.7f}   geometric {geometric:+.7f}   sum {linear_part+geometric:.7f}")
print(f"Second difference {measured:.7f} Eh/radian²")
assert abs(measured-linear_part-geometric) < 2e-6 and abs(geometric) > .01
```

```text
Projected 0.2977413   geometric -0.1018787   sum 0.1958626
Second difference 0.1958626 Eh/radian²
```

This is why an optimizer that builds an internal-coordinate Hessian far from equilibrium must specify how it treats coordinate curvature. The Cartesian Hessian itself was accurate in section 2.

## Reading and source map

- [Nocedal and Wright, Numerical Optimization, chapter 3](https://doi.org/10.1007/978-0-387-40065-5) covers local convergence and modification of indefinite Hessians.
- [PySCF RHF Hessian](https://pyscf.org/_modules/pyscf/hessian/rhf.html) · Inspect `solve_mo1` and `hess_elec` to locate coupled orbital response.
- [Baker, Journal of Computational Chemistry 7, 385–395 (1986)](https://doi.org/10.1002/jcc.540070402) gives a transition-state perspective. The minimization safeguards here would suppress the uphill direction required in a saddle search.

---

[Line searches and the Wolfe conditions](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/classical-optimization/05-line-search.md) · [Learning curvature with BFGS and L-BFGS](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/classical-optimization/07-quasi-newton.md)