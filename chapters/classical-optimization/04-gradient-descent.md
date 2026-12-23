# 04 · Steepest descent and the choice of metric

[← 03](../foundations/03-derivatives.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 05](../classical-optimization/05-line-search.md)  |  Helpful first [01](../foundations/01-energy-landscapes.md) · [03](../foundations/03-derivatives.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/04-gradient-descent.ipynb) · [Notebook](../../notebooks/04-gradient-descent.ipynb)

**Can the forces point downhill and still lead to a higher energy?** Start with water at 1.12 Å and 92°. We will derive a descent direction, run a fixed-step optimizer, deliberately destabilize it and change the geometry of the step itself. Chapter 02 used a library optimizer to obtain a reference. Here every update is ours.

Choose **Runtime → Run all** on a CPU. The first plot computes a grid of molecular energies. The controls reuse the results. All calculations are isolated-molecule RHF/6-31G. Energies, coordinates and gradients use hartree, bohr and hartree per bohr unless indicated.

## 1 · A common experiment for Chapters 04–08

Fix oxygen at the origin, keep equal OH lengths and put H atoms at $(a,0,b)$ and $(-a,0,b)$. Define $q=\sqrt{2}(a,b)^T$. For the stacked Cartesian coordinates $x=Pq$, the columns of $P$ are orthonormal. Indeed a small movement has squared length

```math
\|\delta x\|^2=2(\delta a^2+\delta b^2)=\|\delta q\|^2 .
```

This preserves the length of a displacement in our fixed frame. Scaling each independent hydrogen displacement by one instead would change the learning rate. The inverse map uses $r=\lVert q\rVert/\sqrt{2}$ and $\theta=2\mathrm{atan2}(q_1,q_2)$ with the angle measured from the bisector. The chart assumes positive coordinates. It excludes the asymmetric stretch and allows no rigid motion.

By virtual work $dE=g_x^T P dq$, hence $g=P^Tg_x$. In particular the first component is the difference of hydrogen x gradients divided by $\sqrt{2}$. The second uses the sum of their z gradients. Symmetry alone never substitutes for checking the final Cartesian gradient.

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

## 2 · Connect the energy and gradient to PySCF

Every call below solves the electronic problem at a new geometry. The nuclear gradient includes nuclear repulsion and the moving basis terms of Chapter 03. Keep the electronic tolerance much tighter than the geometry tolerance. At a new trial we check the SCF convergence flag before using the energy.

The common termination rule is $\lVert g\rVert_2 \lt 10^{-5}$ in the two coordinates. A force threshold, a maximum component and an RMS norm are distinct statistics. The RMS in this space is $\lVert g\rVert_2/\sqrt{2}$.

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
print("q in bohr",q0,"    reconstructed geometry",np.round(physical(q0),6))
print("Energy",f0,"Eh    reduced gradient",g0)
v = np.array([.6,-.8])
h = 1e-4
fd = (water(q0+h*v).e_tot-water(q0-h*v).e_tot)/(2*h)
print("Analytic and finite-difference slopes",g0@v,fd)
assert abs(fd-g0@v) < 1e-6
```

```text
q in bohr [2.1531088 2.079233 ]     reconstructed geometry [ 1.12 92.  ]
Energy -75.94060570314683 Eh    reduced gradient [0.0790101 0.1141755]
Analytic and finite-difference slopes -0.04393431942826594 -0.04393432000426856
```

## 3 · Derive the steepest direction

The first-order change in energy for displacement $s$ is $g^Ts$. Without a length constraint this linear model is unbounded when $g$ is nonzero. Impose a Euclidean budget $\lVert s\rVert\leq\Delta$. Cauchy–Schwarz gives

```math
g^Ts\geq-\|g\|\,\|s\|\geq-\Delta\|g\|,\qquad
s_{\rm best}=-\Delta g/\|g\|.
```

Equality requires antiparallel vectors and a step on the boundary. At a zero gradient there is no unique steepest direction. Avoid division by zero and examine the Hessian. A constant-length update also remains large near a minimum. Choosing $\Delta=\alpha\lVert g\rVert$ instead gives the familiar rule

```math
q_{k+1}=q_k-\alpha g_k,\qquad
\left.\frac{dE(q_k-\alpha g_k)}{d\alpha}\right|_{\alpha=0}=-\|g_k\|^2.
```

The coefficient $\alpha$ has units of bohr squared per hartree. Its product with the gradient is the displacement. Compare two steps from exactly the same point.

```python
for alpha in (1.,6.):
    step = -alpha*g0
    actual = water(q0+step).e_tot-f0
    print(f"α {alpha:.1f}   length {np.linalg.norm(step):.4f} bohr   "
          f"linear {1e3*g0@step:+.3f}   measured {1e3*actual:+.3f} mEh")
assert water(q0-g0).e_tot < f0 < water(q0-6*g0).e_tot
```

```text
α 1.0   length 0.1388 bohr   linear -19.279   measured -17.584 mEh
α 6.0   length 0.8331 bohr   linear -115.672   measured +14.510 mEh
```

## 4 · Derive a sufficient step bound

Assume a Lipschitz gradient with constant $L$ on the whole segment. Integrate the directional derivative along that segment. By Cauchy–Schwarz the integrand after subtracting the initial slope is bounded by $Lt\lVert s\rVert^2$.

```math
E(q+s)-E(q)-g(q)^Ts
=\int_0^1[g(q+ts)-g(q)]^Ts\,dt\leq\tfrac12 L\|s\|^2 .
```

Substituting the gradient step gives

```math
E(q-\alpha g)-E(q)\leq-\alpha(1-\alpha L/2)\|g\|^2.
```

For $0\lt\alpha\lt2/L$ we obtain strict decrease away from stationarity. For $\alpha=1/L$ and a lower bound $E_{\rm low}$, summing the inequality and bounding the smallest squared norm by the average yields

```math
\min_{0\le k\lt K}\|g_k\|^2\leq\frac{2L[E(q_0)-E_{\rm low}]}{K}.
```

This bound addresses stationarity. It supplies neither a global minimum guarantee nor a usable global $L$ for colliding nuclei. A Hessian at one point estimates local curvature only.

## 5 · Implement a complete fixed-step loop

Store every evaluated geometry, including the initial state. A limit of 60 moves allows 61 evaluations. Separate a stalled run from a converged run. An optional positive-definite matrix $A$ will change the direction in section 7. For now it is the identity.

```python
def descend(start, alpha, A=None, limit=60):
    if alpha <= 0:
        raise ValueError("A positive step coefficient is required")
    A = np.eye(len(start)) if A is None else np.asarray(A)
    np.testing.assert_allclose(A,A.T,atol=1e-12)
    np.linalg.cholesky(A)
    q, rows = start.copy(), []
    for k in range(limit+1):
        f,g = fg(q)
        rows.append((q.copy(),f,g.copy()))
        if np.linalg.norm(g) < tol:
            return rows,"converged"
        if k < limit:
            q = q-alpha*(A@g)
    return rows,"step limit"

plain, status = descend(q0,2.5)
print(status,"  steps",len(plain)-1)
print(" k    OH / Å     angle / deg      energy / Eh       gradient norm")
for k,(q,f,g) in enumerate(plain):
    if k < 4 or k%8 == 0 or k == len(plain)-1:
        r,t = physical(q)
        print(f"{k:2d}   {r:.6f}    {t:10.5f}     {f:.10f}     {np.linalg.norm(g):.3e}")
assert status == "converged"
```

```text
converged   steps 28
 k    OH / Å     angle / deg      energy / Eh       gradient norm
 0   1.120000      92.00000     -75.9406057031     1.388e-01
 1   0.992966      94.94167     -75.9756460240     5.657e-02
 2   0.954706      99.24413     -75.9810977196     3.275e-02
 3   0.959765     102.86090     -75.9832472602     2.229e-02
 8   0.950941     109.78282     -75.9852773233     4.196e-03
16   0.949743     111.39529     -75.9853585893     3.519e-04
24   0.949640     111.53237     -75.9853591720     3.046e-05
28   0.949634     111.54154     -75.9853591760     8.972e-06
```

## 6 · Predict which mode will oscillate

At the endpoint form the projected Hessian $B=P^TH_xP$. This projection is exact for our linear map, even away from the stationary point. If the quadratic displacement error is $e_k=q_k-q_{\min}$, then $g_k=B e_k$ on that model. With $B=V\Lambda V^T$,

```math
V^T e_{k+1}=(I-\alpha\Lambda)V^T e_k.
```

A multiplier below zero reverses a component. Magnitude greater than one amplifies it. Evaluate the local boundary and run a coefficient just beyond it on the **actual molecule**. Our step limit is intentional.

```python
def fgh(q):
    mf = water(q)
    gx = mf.nuc_grad_method().kernel().ravel()
    tensor = mf.Hessian().kernel()
    H = tensor.transpose(0,2,1,3).reshape(9,9)
    B = P.T@H@P
    assert abs(B-B.T).max() < 1e-6
    return mf.e_tot, P.T@gx, (B+B.T)/2

qstar = plain[-1][0]
_,_,B = fgh(qstar)
lam,V = np.linalg.eigh(B)
print("Eigenvalues",lam,"  local stability limit",2/lam[-1])
for alpha in (2.5,3.6):
    print("α",alpha,"  local multipliers",1-alpha*lam)
unstable, flag = descend(q0,3.6,limit=24)
print("Larger step",flag,"  largest single increase (mEh)",
      1e3*max(np.diff([row[1] for row in unstable])))
assert flag == "step limit" and max(np.diff([row[1] for row in unstable])) > 0
```

```text
Eigenvalues [0.1053086 0.5888336]   local stability limit 3.3965452497796598
α 2.5   local multipliers [ 0.7367285 -0.472084 ]
α 3.6   local multipliers [ 0.6208891 -1.119801 ]
```

```text
Larger step step limit   largest single increase (mEh) 3.559138776893178
```

## 7 · Change the metric and derive preconditioning

For a symmetric positive-definite metric $M$, a fixed length is now $s^TMs=\Delta^2$. Let $z=M^{1/2}s$. Then the objective is $(M^{-1/2}g)^Tz$. Apply section 3 in z coordinates and transform back.

```math
s_{\rm best}=-\Delta\frac{M^{-1}g}{\sqrt{g^TM^{-1}g}} .
```

Equivalently minimize $g^Ts+s^TMs/(2\alpha)$ by differentiating with respect to $s$. This gives $s=-\alpha A g$ with $A=M^{-1}$. The step is downhill to first order because $g^TAg$ is positive. Rescaling coordinates by $q=Dz$ and taking ordinary gradient steps in $z$ gives $A=DD^T$.

Build a fixed metric using approximate stretch and bend stiffnesses. Form a radial unit vector along the initial geometry and a tangent orthogonal to it. Give the softer tangent more mobility. These illustrative parameters are specified before the run. They do not use the converged Hessian.

```python
u = q0/np.linalg.norm(q0)
v = np.array([-u[1],u[0]])
A = np.outer(u,u)/.55 + np.outer(v,v)/.15
scaled, flag = descend(q0,.8,A)
print("Inverse metric\n",A)
print("Scaled steps",len(scaled)-1,flag)
assert flag == "converged"
np.testing.assert_allclose(scaled[-1][0],qstar,atol=2e-4,rtol=0)
```

```text
Inverse metric
 [[ 4.1578194 -2.4227656]
 [-2.4227656  4.3270291]]
Scaled steps 17 converged
```

## 8 · Inspect the path on the actual surface

**Experiment.** Choose a trajectory and move the slider. The displayed fraction refers to accepted fixed updates, including any uphill moves. Contours interpolate a finite grid of new RHF evaluations. The trajectories use direct gradients at every step. Compare the stiff-mode oscillations with the residual norm, which can temporarily rise even during energy descent.

```python
runs = {"Fixed":plain,"Scaled":scaled,"Large step":unstable}
qp = np.vstack([row[0] for run in runs.values() for row in run])
lo, hi = qp.min(axis=0)-.06, qp.max(axis=0)+.06
xs,ys = [np.linspace(l,h,12) for l,h in zip(lo,hi)]
Z = np.array([[water(np.array([x,y])).e_tot for x in xs] for y in ys])

def trajectory(method,percent):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    ax.contour(xs,ys,1e3*(Z-plain[-1][1]),levels=[1,3,6,10,15,25,40,60],
               colors="#b7cad2",linewidths=1.)
    for (name,run),color in zip(runs.items(),[ink,sea,rust]):
        path = np.array([r[0] for r in run])
        norms = np.array([np.linalg.norm(r[2]) for r in run])
        active = name==method
        ax.plot(*path.T,".-",alpha=1 if active else .24,color=color)
        bx.semilogy(norms,label=name,color=color,lw=2.5 if active else 1.2)
        if active:
            i = round(percent*(len(run)-1)/100)
            ax.scatter(*path[i],s=85,c=gold,zorder=5)
            bx.scatter(i,norms[i],s=85,c=gold,zorder=5)
            ax.set_title(f"{method}   ·   step {i} of {len(run)-1}")
    ax.set(xlabel="q₁ (bohr)",ylabel="q₂ (bohr)")
    bx.axhline(tol,color=ink,ls=":",lw=1)
    bx.set(title="Distance from stationarity",xlabel="Iteration",ylabel="Gradient norm (Eh/bohr)")
    bx.legend(fontsize=8)
    return fig

explore(trajectory,method=widgets.ToggleButtons(options=list(runs)),
        percent=widgets.IntSlider(value=25,min=0,max=100,description="Progress %",continuous_update=False))
```

![Three water trajectories on computed contours with a movable marker and gradient norms.](../../figures/04-gradient-descent-1.png)

## 9 · Worked challenge, diagnose an energy-only stopping rule

Would a small energy change imply a small gradient? Shrink the step coefficient to almost zero at the initial geometry. The first-order decrease scales with the coefficient and can vanish below a threshold while the gradient barely moves. Compare this experiment with the two final structures. Also plot the components of the large-step run along the local eigenvectors. Their signs show which mode fails to decay.

```python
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

audit(plain[-1][0])
audit(scaled[-1][0])
tiny,gt = fg(q0-1e-8*g0)
print(f"Tiny step   |ΔE| {abs(tiny-f0):.3e} Eh    gradient norm {np.linalg.norm(gt):.3e}")
assert abs(tiny-f0) < 1e-8 and np.linalg.norm(gt) > 100*tol
proj = (np.array([row[0] for row in unstable])-qstar)@V
fig,ax = plt.subplots(figsize=(8,3.4),layout="constrained")
for i,(label,color) in enumerate([("Soft",sea),("Stiff",rust)]):
    ax.plot(proj[:,i],"o-",ms=4,color=color,label=label)
ax.axhline(0,color=ink,lw=.8)
ax.set(title="Large fixed steps   ·   projected water displacement",
       xlabel="Iteration",ylabel="Signed displacement (bohr)")
ax.legend()
show(fig)
```

```text
OH 0.949634 Å   angle 111.54154°   E -75.9853591760 Eh
Max Cartesian gradient 1.109e-05 Eh/bohr
OH 0.949635 Å   angle 111.54332°   E -75.9853591762 Eh
Max Cartesian gradient 9.342e-06 Eh/bohr
Tiny step   |ΔE| 1.928e-10 Eh    gradient norm 1.388e-01
```

![Signed components along the soft and stiff eigenvectors expose the persistent oscillation.](../../figures/04-gradient-descent-2.png)

The large-step trajectory is nonlinear. Its oscillation need not grow without bound just because the minimum is locally unstable. A force check detects the failure. Chapter 05 replaces the fixed coefficient with a test of each proposed step.

## 10 · Can the speedup be predicted from curvature?

For the scaled iteration the local error matrix is $I-\alpha A B$. The product $AB$ need not be symmetric. Let $A=LL^T$ via Cholesky factorization. Substitute $e=Lw$ into the error iteration and multiply by $L^{-1}$. In this chart the recurrence becomes

```math
w_{k+1}=(I-\alpha L^T B L)w_k.
```

The transformed curvature is symmetric. Its condition number measures how much the two local stiffnesses differ. The maximum absolute multiplier predicts the asymptotic contraction on the quadratic model. Compare this prediction to the ratio of the final two molecular gradient norms. The ratio depends on the remaining mixture of modes, so equality at a particular iteration is unnecessary.

```python
for label,metric,alpha,run in [("Fixed",np.eye(2),2.5,plain),("Scaled",A,.8,scaled)]:
    L = np.linalg.cholesky(metric)
    eig = np.linalg.eigvalsh(L.T@B@L)
    rho = max(abs(1-alpha*eig))
    ratio = np.linalg.norm(run[-1][2])/np.linalg.norm(run[-2][2])
    print(f"{label:7}   condition {eig[-1]/eig[0]:.4f}   worst factor {rho:.4f}   last ratio {ratio:.4f}")
    assert rho < 1
```

```text
Fixed     condition 5.5915   worst factor 0.7367   last ratio 0.7367
Scaled    condition 2.5544   worst factor 0.5660   last ratio 0.5661
```

This comparison uses the converged Hessian only for interpretation. The fixed metric was built entirely from the starting geometry and the two chosen stiffness estimates.

## Reading and source map

- [Nocedal and Wright, Numerical Optimization, chapters 2–3](https://doi.org/10.1007/978-0-387-40065-5) develops descent directions and convergence on quadratic objectives.
- [Lindh et al., Chemical Physics Letters 241, 423–428 (1995)](https://doi.org/10.1016/0009-2614(95)00646-L) motivates geometry-dependent force constants. Our two-direction metric is a teaching choice.
- [PySCF nuclear gradients](https://pyscf.org/_modules/pyscf/grad/rhf.html) and [RHF Hessians](https://pyscf.org/_modules/pyscf/hessian/rhf.html) supply the Cartesian derivatives. Follow `grad_elec` and `hess_elec` before the projection.

---

[Computing and checking derivatives](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/foundations/03-derivatives.md) · [Line searches and the Wolfe conditions](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/classical-optimization/05-line-search.md)