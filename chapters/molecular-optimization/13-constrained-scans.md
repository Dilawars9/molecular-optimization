# 13 · Constraints and relaxed torsion scans

[← 12](../molecular-optimization/12-model-hessians.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 14](../molecular-optimization/14-geometry-optimizer.md)  |  Helpful first [05](../classical-optimization/05-line-search.md) · [11](../molecular-optimization/11-back-transformation.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/13-constrained-scans.ipynb) · [Notebook](../../notebooks/13-constrained-scans.ipynb)

**Can an optimized structure have a nonzero force?** At a fixed peroxide torsion, the remaining bonds and angles can relax while a torque is still required to hold the molecule there. We will build a constrained optimizer, measure that torque in three ways and compare a rigid scan with a relaxed scan.

Run all cells on a CPU. The scan performs multiple RHF/6-31G(d) optimizations. We work with isolated H₂O₂, no solvent or zero-point correction. Each point starts from the same five shape parameters so the starting structures are reproducible.

## 1 · State the constrained problem

Let $x$ stack twelve Cartesian coordinates. Minimize the energy while enforcing $c(x)=\phi(x)-t=0$ in a local unwrapped torsion chart. Use the sign convention

```math
\mathcal L(x,\lambda;t)=E(x)+\lambda[\phi(x)-t].
```

Write $A$ for the row gradient of the constraint. At a regular stationary point,

```math
g_x+A^T\lambda=0,\qquad c=0.
```

Feasible infinitesimal motions satisfy $A\,dx=0$. Each must have zero first-order energy change, yet $g_x$ itself can be nonzero. Multiplying the stationarity equation by A gives the least-squares multiplier and the force left after removing the constraint reaction,

```math
\lambda=-(AA^T)^{-1}Ag_x,\qquad
g_{\rm tan}=[I-A^T(AA^T)^{-1}A]g_x .
```

For several constraints this formula assumes independent rows. Dependent constraints require a rank test and a compatible right-hand side. With one regular torsion the inverse is division by the squared row norm.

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

def electronic(x,symbols="HOOH"):
    mol = gto.M(atom=list(zip(symbols,x)),unit="Bohr",basis="6-31g(d)",verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.max_cycle = 100
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF did not converge at the trial geometry")
    return mf

def peroxide(phi=110., lengths=(.97,1.46,.97), bends=(100.,100.)):
    r,d,s = np.array(lengths)/BOHR
    a,b,t = np.deg2rad([*bends,phi])
    return np.array([[r*np.cos(a),r*np.sin(a),0.],
                     [0.,0.,0.],[d,0.,0.],
                     [d-s*np.cos(b),s*np.sin(b)*np.cos(t),s*np.sin(b)*np.sin(t)]])
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
```

## 2 · Eliminate the constraint exactly

Write $q=(r,d,s,\alpha,\beta,\phi)$ in bohr and radians. The positions are those of Chapter 09 with O₁ at zero and O₂ at $(d,0,0)$. The H atoms are

```math
x_0=(r\cos\alpha,r\sin\alpha,0),\qquad
x_3=(d-s\cos\beta,s\sin\beta\cos\phi,s\sin\beta\sin\phi).
```

Set $\phi=t$ at every trial. Our unconstrained variable $u$ consists of the first five entries. No finite penalty parameter is required. All five entries remain free, even though this molecule has equivalent OH groups at a symmetric stationary point.

Differentiate the builder column by column to get $J=\partial x/\partial q$. The OO column moves **both** the second oxygen and the last hydrogen. Virtual work then gives $g_q=J^Tg_x$. For example the last column is the angular velocity vector of the rotating hydrogen,

```math
\frac{\partial x_3}{\partial\phi}=(0,-s\sin\beta\sin\phi,s\sin\beta\cos\phi).
```

```python
def build(q):
    return peroxide(np.rad2deg(q[5]),q[:3]*BOHR,np.rad2deg(q[3:5]))

def jacobian(q):
    r,d,s,a,b,t = q
    ca,cb,ct = np.cos([a,b,t])
    sa,sb,st = np.sin([a,b,t])
    J = np.zeros((4,3,6))
    J[0,:,0] = [ca,sa,0]
    J[2:,0,1] = 1.
    J[3,:,2] = [-cb,sb*ct,sb*st]
    J[0,:,3] = [-r*sa,r*ca,0]
    J[3,:,4] = [s*sb,s*cb*ct,s*cb*st]
    J[3,:,5] = [0,-s*sb*st,s*sb*ct]
    return J.reshape(12,6)

def evaluate(q):
    mf = electronic(build(q))
    gx = mf.nuc_grad_method().kernel().ravel()
    return mf.e_tot,jacobian(q).T@gx,gx

u0 = np.r_[np.array([.97,1.46,.97])/BOHR,np.deg2rad([100.,100.])]
q0 = np.r_[u0,np.pi/3]
eps = 1e-5
Jfd = np.column_stack([((build(q0+eps*v)-build(q0-eps*v))/(2*eps)).ravel()
                       for v in np.eye(6)])
print("Jacobian shape",Jfd.shape,"    max error",abs(Jfd-jacobian(q0)).max())
np.testing.assert_allclose(Jfd,jacobian(q0),atol=1e-9,rtol=0)
```

```text
Jacobian shape (12, 6)     max error 4.814260101682066e-11
```

## 3 · Implement an optimizer in the free variables

Elimination gives $F_t(u)=E(x(u,t))$ and $\nabla_u F_t=J_u^T g_x$. Initialize an approximate inverse Hessian with the reciprocal stretch and bend stiffnesses from Chapter 12. At iteration $k$ propose $p=-H_k g_u$, cap the largest component with a common factor, then halve the length until Armijo decrease holds.

For the accepted free displacement $s$ and gradient change $y$, use inverse BFGS only for positive reliable curvature,

```math
\rho=1/(y^Ts),\quad V=I-\rho sy^T,\quad
H_{k+1}=V H_k V^T+\rho ss^T.
```

Reinitializing at every angle prevents old curvature information from being mistaken for the current subproblem. Termination checks the five **free** derivatives. We audit Cartesian stationarity and the constraint independently below.

```python
chain = [(0,1),(1,2),(2,3),(0,1,2),(1,2,3),(0,1,2,3)]
def springs(x,defs=chain,symbols="HOOH"):
    period = {"H":0,"C":1,"N":1,"O":1,"F":1}
    ref = np.array([[1.35,2.10],[2.10,2.87]])
    alpha = np.array([[1.,.3949],[.3949,.28]])
    def rho(i,j):
        a,b = period[symbols[i]],period[symbols[j]]
        r2 = (x[i]-x[j])@(x[i]-x[j])
        return np.exp(alpha[a,b]*(ref[a,b]**2-r2))
    base = {2:.45,3:.15,4:.005}
    return np.array([base[len(ids)]*np.prod([rho(i,j) for i,j in zip(ids,ids[1:])])
                     for ids in defs])

def relax(t,start=u0,tol=1e-6):
    u = start.copy()
    q = np.r_[u,t]
    H = np.diag(1/springs(build(q))[:5])
    E,g,gx = evaluate(q)
    trace = [E]
    initial = E
    calls = 1
    for _ in range(50):
        if abs(g[:5]).max() < tol:
            return dict(q=q,E=E,rigid=initial,g=g,gx=gx,trace=trace,calls=calls)
        p = -H@g[:5]
        p /= max(1.,max(abs(p)/np.array([.12,.12,.12,.2,.2])))
        assert g[:5]@p < 0
        for j in range(20):
            s = p*2.**(-j)
            trial = np.r_[u+s,t]
            if min(trial[:3])<=0 or min(trial[3:5])<=0 or max(trial[3:5])>=np.pi:
                continue
            V,h,hx = evaluate(trial)
            calls += 1
            if V <= E+1e-4*(g[:5]@s):
                break
        else:
            raise RuntimeError("No acceptable feasible step")
        y = h[:5]-g[:5]
        if y@s > 1e-9*np.linalg.norm(y)*np.linalg.norm(s):
            W = np.eye(5)-np.outer(s,y)/(s@y)
            H = W@H@W.T+np.outer(s,s)/(s@y)
        q,u,E,g,gx = trial,trial[:5],V,h,hx
        trace.append(E)
    raise RuntimeError("Constrained optimization did not converge")

trial = relax(np.pi/3)
print("60° energy trace in Eh\n",np.array(trial["trace"]))
print("Final 6 internal derivatives",trial["g"])
print(f"Cartesian norm {np.linalg.norm(trial['gx']):.5f} Eh/bohr")
assert np.max(abs(trial["g"][:5])) < 1e-6 and abs(trial["g"][5]) > 1e-3
```

```text
60° energy trace in Eh
 [-150.7526934 -150.7559211 -150.7566587 -150.7566831 -150.7566838
 -150.7566838 -150.7566838]
Final 6 internal derivatives [ 0.0000001 -0.0000001  0.0000001 -0.0000001 -0.0000001 -0.0114204]
Cartesian norm 0.01497 Eh/bohr
```

## 4 · Recover the multiplier without using the builder derivatives

Define an independent torsion measurement from the two projected OH arms. Obtain its Cartesian derivative by central differences with wrapped angle increments. A useful consistency identity is $AJ=(0,0,0,0,0,1)$ because measuring the torsion after constructing the geometry returns exactly the last input.

Calculate $\lambda$ using the full Cartesian gradient. Evaluate the actual residual angle rather than trusting the label assigned to the geometry. A projected gradient alone cannot detect an incorrect target.

```python
def wrap(t):
    return np.arctan2(np.sin(t),np.cos(t))

def angle(x):
    e = x[2]-x[1]
    e = e/np.linalg.norm(e)
    a,b = x[0]-x[1],x[3]-x[2]
    u,v = a-e*(a@e),b-e*(b@e)
    return np.arctan2(e@np.cross(u,v),u@v)

def certify(row,t):
    x,gx = build(row["q"]),row["gx"]
    assert abs(wrap(angle(x)-t)) < 1e-10
    h = 1e-5
    A = np.array([wrap(angle(x+h*v)-angle(x-h*v))/(2*h)
                  for v in np.eye(12).reshape(12,4,3)])
    np.testing.assert_allclose(A@jacobian(row["q"]),np.eye(6)[-1],atol=2e-9)
    multiplier = -(A@gx)/(A@A)
    rem = gx+multiplier*A
    assert abs(rem).max() < 5e-6
    return multiplier,np.linalg.norm(rem)

mult,residual = certify(trial,np.pi/3)
print(f"Multiplier {mult:+.8f} Eh/radian   tangent residual {residual:.3e} Eh/bohr")
```

```text
Multiplier +0.01142032 Eh/radian   tangent residual 2.270e-07 Eh/bohr
```

## 5 · Differentiate the relaxed energy, with signs

Let $E_{\rm rel}(t)=E(x(t))$ along a smooth branch of constrained optima. Differentiating $\phi(x(t))=t$ gives $Ax'(t)=1$. Substituting the stationarity condition,

```math
\frac{dE_{\rm rel}}{dt}=g_x^T x'(t)=-\lambda A x'(t)=-\lambda .
```

In the reduced coordinates the derivative is also $g_\phi$ because $g_u$ vanishes. Check both predictions by **reoptimizing** the other five coordinates at the neighboring angles. Microscopic solver noise and incomplete relaxation are amplified by division by the step.

```python
t = np.pi/3
delta = .002
plus,minus = [relax(t+sign*delta,tol=2e-7) for sign in (1,-1)]
fd = (plus["E"]-minus["E"])/(2*delta)
print(f"Relaxed FD {fd:+.8f}   internal {trial['g'][-1]:+.8f}   −λ {-mult:+.8f} Eh/radian")
assert max(abs(fd+mult),abs(fd-trial["g"][-1])) < 3e-6
```

```text
Relaxed FD -0.01142033   internal -0.01142036   −λ -0.01142032 Eh/radian
```

## 6 · Scan the torsion and separate strain from the energy zero

Compute 13 independent optimizations from 0° through 180°. The mirror branch follows by reflection for the isolated molecule. Report both curves relative to the **same** lowest sampled relaxed energy. The vertical gap is the energy recovered by relaxing the five free coordinates at that specific angle. It must be nonnegative because the rigid structure is itself feasible and every accepted step lowers the energy.

**Experiment.** Move the marker and inspect how the OO length and HOO angles respond. Compare the torque at the endpoints with the torque at 60°. A vanishing torsional derivative alone does not classify an endpoint.

```python
degrees = np.arange(0,181,15)
rows = [relax(np.deg2rad(a)) for a in degrees]
checks = np.array([certify(row,np.deg2rad(a)) for row,a in zip(rows,degrees)])
rigid = np.array([z["rigid"] for z in rows])
relaxed = np.array([z["E"] for z in rows])
assert np.all(relaxed <= rigid+1e-10)
print(" angle     rigid / Eh     relaxed / Eh     gain / mEh   calls")
for a,z in zip(degrees,rows):
    print(f"{a:5}   {z['rigid']:.8f}   {z['E']:.8f}    {1000*(z['rigid']-z['E']):8.4f}   {z['calls']:3}")
print("Largest tangent residual",checks[:,1].max())
print("Lowest sampled relaxed torsion",degrees[relaxed.argmin()],"degrees")

def scan(index):
    phi = degrees[index]
    q = rows[index]["q"]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.3,3.8),layout="constrained",width_ratios=[1.5,1])
    for values,label,color in [(rigid,"Rigid",rust),(relaxed,"Relaxed",sea)]:
        z = 1000*(values-relaxed.min())
        ax.plot(degrees,z,"o-",ms=4,color=color,label=label)
        ax.scatter(phi,z[index],color=gold,s=70,zorder=4)
    ax.axvline(phi,color=ink,ls=":",lw=1)
    ax.set(title=f"Rotation by {phi}°   ·   gain {1000*(rigid[index]-relaxed[index]):.2f} mEh",
           xlabel="H–O–O–H (degrees)",ylabel="Relative energy (mEh)")
    ax.legend()
    bx.plot(degrees,1000*checks[:,0],".-",color=ink)
    bx.scatter(phi,1000*checks[index,0],color=gold,s=70,zorder=4)
    bx.axhline(0,lw=.9,color=ink)
    bx.set(title=f"OO {q[1]*BOHR:.4f} Å   ·   HOO {np.rad2deg(q[3]):.2f}°",
           xlabel="H–O–O–H (degrees)",ylabel="Torque (mEh/radian)")
    return fig

explore(scan,index=widgets.IntSlider(min=0,max=12,value=4,description="Point",continuous_update=False))
```

```text
 angle     rigid / Eh     relaxed / Eh     gain / mEh   calls
    0   -150.74262090   -150.74778335      5.1624     6
   15   -150.74353897   -150.74854104      5.0021     6
   30   -150.74600404   -150.75063332      4.6293     7
   45   -150.74931412   -150.75356692      4.2528     6
   60   -150.75269341   -150.75668378      3.9904     7
   75   -150.75554929   -150.75936983      3.8205     7
   90   -150.75756292   -150.76122949      3.6666     7
  105   -150.75867114   -150.76215178      3.4806     7
  120   -150.75900598   -150.76227301      3.2670     7
  135   -150.75882018   -150.76188173      3.0616     7
  150   -150.75840935   -150.76130973      2.9004     7
  165   -150.75804035   -150.76084250      2.8022     7
  180   -150.75789581   -150.76066559      2.7698     7
Largest tangent residual 7.663759518344378e-07
Lowest sampled relaxed torsion 120 degrees
```

![Rigid and relaxed peroxide scans, with the selected structure and its measured torque.](../../figures/13-constrained-scans-1.png)

## 7 · Is the constrained point a minimum on its allowed surface?

For nonlinear constraints the relevant Cartesian curvature is the Hessian of the Lagrangian projected onto feasible directions. In our exact parameterization that term appears automatically. Twice differentiate the constraint with respect to free coordinates $u_i,u_j$ to get $A x_{ij}=-x_i^T H_\phi x_j$, where $x_i$ here denotes a coordinate derivative of the entire structure. Then

```math
\frac{\partial^2 F_t}{\partial u_i\partial u_j}
=x_i^TH_E x_j+g_x^T x_{ij}
=x_i^T(H_E+\lambda H_\phi)x_j.
```

Check the five-dimensional Hessian at 60° by finite differences of free gradients. This tests local curvature at one angle. For the rest of the grid we have checked stationarity and energy decrease. Those checks cannot certify a global constrained minimum.

```python
h = 5e-4
cols = []
for e in np.eye(6)[:5]:
    gp,gm = [evaluate(trial["q"]+sign*h*e)[1][:5] for sign in (1,-1)]
    cols.append((gp-gm)/(2*h))
H = np.column_stack(cols)
print("Free Hessian asymmetry",abs(H-H.T).max())
eig = np.linalg.eigvalsh((H+H.T)/2)
print("Five free curvatures",eig)
assert abs(H-H.T).max() < 5e-4 and min(eig)>0
```

```text
Free Hessian asymmetry 7.596773948879282e-08
Five free curvatures [0.2237472 0.2716509 0.4859857 0.5866717 0.590893 ]
```

## 8 · Worked challenge, is a relaxed scan a reaction path?

At each angle the gradient can only point normal to the constraint surface. A minimum-energy path instead requires the gradient to be parallel to the path tangent away from stationary points. In a curved coordinate chart the normal to a fixed-torsion surface need not align with the tangent of the curve of optimized structures.

Plot the structural changes and report the two endpoint offsets. Interpret them as **sampled electronic energy differences on this branch**. A continuum minimum may lie between grid points. Zero-point contributions and tunneling also require separate calculations.

```python
structures = np.array([z["q"] for z in rows])
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.4),layout="constrained")
for axis,y,base,title,unit in [(ax,structures[:,1]*BOHR,1.46,"O–O stretch","Distance (Å)"),
        (bx,np.rad2deg(structures[:,3]),100.,"Left HOO bend","Angle (degrees)")]:
    axis.axhline(base,color=rust,ls="--",label="Rigid")
    axis.plot(degrees,y,"o-",ms=4,color=sea,label="Relaxed")
    axis.set(title=title,ylabel=unit,xlabel="Torsion (degrees)")
ax.legend(fontsize=8)
show(fig)
print("Cis and trans offsets (mEh)",1000*(relaxed[[0,-1]]-relaxed.min()))
```

![Relaxed O–O distance and HOO angle as functions of torsion, with rigid reference values.](../../figures/13-constrained-scans-2.png)

```text
Cis and trans offsets (mEh) [14.4896647  1.607416 ]
```

## 9 · Check dependence on the starting geometry

Repeat the 60° calculation from a deliberately asymmetric structure. If two optimizations land at different solutions, both can still meet first-order tests. A single forward scan can inherit a local branch from the previous point. On a larger molecule try several starting conformers and propagate good candidates in both directions.

```python
alternative = relax(t,np.r_[np.array([1.01,1.50,.94])/BOHR,np.deg2rad([94.,106.])])
certify(alternative,t)
print(f"Energy difference between starts {alternative['E']-trial['E']:+.3e} Eh")
assert abs(alternative["E"]-trial["E"])<1e-8
```

```text
Energy difference between starts +2.274e-13 Eh
```

## Reading and source map

- [Nocedal and Wright, Numerical Optimization, chapters 12 and 18](https://doi.org/10.1007/978-0-387-40065-5) covers equality constraints, second-order conditions and sequential quadratic programming.
- [Qiu et al., Driving torsion scans with wavefront propagation (2020)](https://doi.org/10.1063/5.0009232) explains how multiple starting structures and propagation affect a torsion scan. Our independent grid has no wavefront propagation.
- [geomeTRIC constraints](https://geometric.readthedocs.io/en/latest/constraints.html) describes fixed, set and scanned coordinates. [PySCF geometry optimization](https://pyscf.org/user/geomopt.html) shows how a constraints file enters a production calculation.

---

[Model Hessians and coordinate scaling](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/molecular-optimization/12-model-hessians.md) · [Building a molecular geometry optimizer](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/molecular-optimization/14-geometry-optimizer.md)