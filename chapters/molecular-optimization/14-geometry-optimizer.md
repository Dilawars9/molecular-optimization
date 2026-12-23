# 14 · Building a molecular geometry optimizer

[← 13](../molecular-optimization/13-constrained-scans.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 15](../transition-states/15-mode-following.md)  |  Helpful first [07](../classical-optimization/07-quasi-newton.md) · [11](../molecular-optimization/11-back-transformation.md) · [12](../molecular-optimization/12-model-hessians.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/14-geometry-optimizer.ipynb) · [Notebook](../../notebooks/14-geometry-optimizer.ipynb)

**Build a working molecular geometry optimizer and verify it against a production calculation.** Starting from distorted hydrogen peroxide, we will measure internal coordinates, transform analytic gradients, initialize a model Hessian, solve the nonlinear coordinate conversion, test energy decrease and learn curvature from accepted steps. Then we will check the result with geomeTRIC, an independent frequency calculation, a constrained run and a second molecule.

Run all cells on a CPU. The notebook is standalone. Chapters 09–13 give longer derivations of its components. Our optimizer uses NumPy and calls PySCF for electronic energies and nuclear gradients. Only the reference calculation uses geomeTRIC. All comparisons use the same RHF/6-31G(d) surface.

## 1 · Define what this optimizer accepts

Supply a nonlinear isolated molecule, an ordered list of atom symbols, Cartesian coordinates in bohr and exactly $3N-6$ independent primitive coordinates. A pair of indices means a distance, a triple a bend at the middle atom and a quadruple a signed torsion about its middle bond. The order stays fixed throughout the run.

The implementation supports the period parameters for H, C, N, O and F in closed-shell examples, a fixed bonding topology and an optional subset of frozen primitive values. It assumes nonsingular bends and torsions. It does not automatically generate a coordinate system, change electronic states or repair a broken bond. These limits make each algorithmic choice visible.

The initial peroxide has unequal OH distances, a stretched OO bond and a 78° twist. We impose no equality constraint on the two ends.

```python
import os, sys, subprocess, io
os.environ["OMP_NUM_THREADS"] = "1"
if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "pyscf==2.15.0", "ipywidgets>=8", "geometric==1.1.1"])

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

x0 = peroxide(78.,(1.05,1.58,.92),(94.,106.))
print("Starting coordinates in Å\n",x0*BOHR)
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
Starting coordinates in Å
 [[-0.0732443  1.0474423  0.       ]
 [ 0.         0.         0.       ]
 [ 1.58       0.         0.       ]
 [ 1.8335864  0.1838689  0.8650354]]
```

## 2 · Implement the coordinate interface

For $q=q(x)$, the Wilson matrix has rows $B_i=\partial q_i/\partial x$. The first-order maps follow from $dq=Bdx$ and virtual work,

```math
C=B^+,\qquad dx=C\,dq,\qquad g_q=C^Tg_x,\qquad g_x=B^Tg_q .
```

The last equality holds on the internal subspace. Numerical discrepancies measure unresolved components. The pseudoinverse uses singular values to discard directions below a relative threshold. Our driver requires a full set of independent rows. Feeding it a redundant set would require further projection and a consistent rule for updating the model.

A bend derivative follows by differentiating its cosine. A torsion derivative combines the azimuth changes of both outer arms and the motion of their common axis. Wrap differences in torsions so that an apparent change of almost a full turn does not pollute a curvature pair.

```python
chain = [(0,1),(1,2),(2,3),(0,1,2),(1,2,3),(0,1,2,3)]

def unit(v):
    r = np.linalg.norm(v)
    if r < 1e-10:
        raise ValueError("Zero length or undefined coordinate")
    return v/r,r

def primitive(x,ids):
    row = np.zeros_like(x,dtype=float)
    i,j = ids[:2]
    a = x[i]-x[j]
    u,r = unit(a)
    if len(ids)==2:
        val = r
        row[i],row[j] = u,-u
    elif len(ids)==3:
        k = ids[2]
        v,s = unit(x[k]-x[j])
        c,sine = u@v,np.linalg.norm(np.cross(u,v))
        if sine < 1e-8:
            raise ValueError("Linear bend requires a different chart")
        val = np.arctan2(sine,c)
        row[i] = (c*u-v)/(r*sine)
        row[k] = (c*v-u)/(s*sine)
        row[j] = -row[i]-row[k]
    else:
        k,l = ids[2:]
        e,d = unit(x[k]-x[j])
        b = x[l]-x[k]
        U,R = unit(a-e*(e@a))
        V,S = unit(b-e*(e@b))
        val = np.arctan2(e@np.cross(U,V),U@V)
        row[i] = -np.cross(e,U)/R
        row[l] =  np.cross(e,V)/S
        axis = -((e@a)*row[i]+(e@b)*row[l])/d
        row[j] = -row[i]-axis
        row[k] = -row[l]+axis
    return val,row.ravel()

def internal(x,defs=chain):
    values,rows = zip(*(primitive(x,ids) for ids in defs))
    return np.array(values),np.array(rows)

def difference(a,b,defs=chain):
    dq = a-b
    for j,ids in enumerate(defs):
        if len(ids)==4:
            dq[j] = np.arctan2(np.sin(dq[j]),np.cos(dq[j]))
    return dq

def inverse(B,rtol=1e-10):
    U,s,Vt = np.linalg.svd(B,full_matrices=False)
    keep = s > s[0]*rtol
    return (Vt[keep].T/s[keep])@U[:,keep].T

q0,B0 = internal(x0)
print("Initial lengths in Å",q0[:3]*BOHR,"  angles in degrees",np.rad2deg(q0[3:]))
print("Rank",np.linalg.matrix_rank(B0),"  condition",np.linalg.cond(B0))
np.testing.assert_allclose(B0@inverse(B0),np.eye(6),atol=1e-11)
```

```text
Initial lengths in Å [1.05 1.58 0.92]   angles in degrees [ 94. 106.  78.]
Rank 6   condition 2.8450399955132126
```

## 3 · Separate the inner and outer iterations

The inner target is $q_t=q_k+\alpha p_k$. With a trial structure $z$, set $r=q_t-q(z)$ and solve the linearized equation $B(z)d=r$ by the minimum-norm inverse. Recompute the Jacobian after every accepted correction. A successful conversion requires a small measured internal residual.

This loop uses no electronic evaluations. It can fail because of singular geometry, inconsistent targets or an excessive step. Such a failure prompts a shorter **outer** trial. A failed electronic solve instead stops the calculation with an explicit error. We cannot use an unconverged SCF energy to certify a step.

```python
def backtransform(x,target,defs=chain,tol=1e-10,maxiter=30):
    x = x.copy()
    history = []
    for iteration in range(maxiter+1):
        q,B = internal(x,defs)
        residual = difference(target,q,defs)
        error = np.linalg.norm(residual)
        history.append((x.copy(),error))
        if error < tol:
            return x,history,True
        if iteration == maxiter:
            break
        dx = (inverse(B)@residual).reshape(x.shape)
        for j in range(15):
            trial = x+dx*2.**(-j)
            try:
                candidate = internal(trial,defs)[0]
            except ValueError:
                continue
            if np.linalg.norm(difference(target,candidate,defs)) < error:
                x = trial
                break
        else:
            break
    return x,history,False

test = q0+np.array([0.,-.05,0.,0.,0.,.2])
z,trace,ok = backtransform(x0,test)
print("Inner residuals"," → ".join(f"{r:.2e}" for _,r in trace))
assert ok and np.linalg.norm(difference(internal(z)[0],test))<1e-10
```

```text
Inner residuals 2.06e-01 → 1.42e-02 → 3.09e-05 → 3.23e-10 → 3.14e-16
```

## 4 · Choose the initial inverse and the first direction

For a primitive spanning a sequence of edges, multiply its reference stiffness by the distance weights of those edges,

```math
K_{ii}=k_{\rm type}\prod_{ab\in i}\exp[\alpha_{ab}((r_{ab}^0)^2-r_{ab}^2)],
\quad H_0=K^{-1}.
```

The diagonal model is initialized once. In this chapter H denotes the approximate **inverse** Hessian on free coordinates. The first direction is $p=-H g$. Scale every component by a common factor so no proposed distance changes by more than 0.15 bohr and no angle by more than 0.25 radian. Such a positive scalar preserves descent. The caps are choices for this experiment.

```python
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

m0 = electronic(x0)
g0 = inverse(B0).T@m0.nuc_grad_method().kernel().ravel()
k0 = springs(x0)
raw = -g0/k0
caps = np.r_[np.full(3,.15),np.full(3,.25)]
p0 = raw/max(1.,max(abs(raw)/caps))
print("Stiffness, gradient, raw and capped steps\n",np.column_stack([k0,g0,raw,p0]))
print("First-order energy change",g0@p0,"Eh")
assert g0@p0 < 0
```

```text
Stiffness, gradient, raw and capped steps
```

```text
 [[ 0.5423959  0.0803584 -0.1481545 -0.0424707]
 [ 0.3722009  0.0860747 -0.2312586 -0.0662937]
 [ 0.778331  -0.0404167  0.0519275  0.0148858]
 [ 0.1495409 -0.017549   0.1173523  0.0336408]
 [ 0.2145893  0.0269973 -0.1258091 -0.036065 ]
 [ 0.0086217 -0.0075189  0.8720991  0.25     ]]
First-order energy change -0.013164466489763558 Eh
```

## 5 · Accept a move and learn from the realized displacement

During backtracking propose a shorter step each time the internal conversion or sufficient decrease fails. For frozen coordinates reset their targets to the exact initial values. After conversion measure the actual free change $s$ and accept only when

```math
g^Ts\lt0,\qquad E_{\rm trial}\leq E_k+10^{-4}g^Ts.
```

Only accepted structures require new electronic gradients. Compute $y=g_{k+1}-g_k$ using each gradient's **own** Wilson matrix. A stale Jacobian would mix a geometry change with a coordinate transformation error. Use the inverse BFGS update

```math
\rho=(s^Ty)^{-1},\qquad
H_{k+1}=(I-\rho sy^T)H_k(I-\rho ys^T)+\rho ss^T .
```

This preserves positive definiteness for a positive curvature pair. Armijo alone does not guarantee that condition. We skip nearly orthogonal or negative pairs, symmetrize roundoff and check the factorization.

The gradient test uses the maximum absolute free derivative, with numerical threshold $3\times10^{-6}$ in hartree per bohr or hartree per radian. An unconstrained calculation must also meet that threshold in the full Cartesian gradient. For a constrained calculation the Cartesian gradient may contain a physical constraint reaction.

```python
def minimize_geometry(x,symbols="HOOH",defs=chain,fixed=(),tol=3e-6,limit=60):
    x = np.array(x,dtype=float,copy=True)
    fixed = tuple(fixed)
    if x.shape != (len(symbols),3) or any(i not in range(len(defs)) for i in fixed):
        raise ValueError("Check atom count and frozen indices")
    q,B = internal(x,defs)
    free = np.array([i for i in range(len(q)) if i not in fixed],dtype=int)
    if len(q)!=x.size-6 or np.linalg.matrix_rank(B,tol=1e-10*np.linalg.norm(B,2))!=len(q) or not free.size:
        raise ValueError("Choose independent coordinates for a nonlinear molecule")
    locked = q.copy()
    H = np.diag(1/springs(x,defs,symbols)[free])
    mf = electronic(x,symbols)
    gx = mf.nuc_grad_method().kernel().ravel()
    calls,skips,history = 1,0,[]
    for iteration in range(limit+1):
        gq = inverse(B).T@gx
        g = gq[free]
        history.append(dict(x=x.copy(),q=q.copy(),energy=mf.e_tot,gx=gx,
                            gq=gq,calls=calls,skips=skips))
        if np.max(abs(g)) < tol and (fixed or np.max(abs(gx)) < tol):
            return history
        if iteration==limit:
            break
        p = -H@g
        # A single scale factor preserves descent while respecting all caps.
        caps = np.array([.15 if len(ids)==2 else .25 for ids in defs])[free]
        p /= max(1.,np.max(abs(p)/caps))
        if g@p >= 0:
            raise ArithmeticError("No descent direction")
        for j in range(20):
            target = locked.copy()
            target[free] = q[free]+p*2.**(-j)
            trial,inner,ok = backtransform(x,target,defs)
            if not ok:
                continue
            qt,Bt = internal(trial,defs)
            if np.linalg.matrix_rank(Bt,tol=1e-10*np.linalg.norm(Bt,2))!=len(q):
                continue
            s = difference(qt,q,defs)[free]
            if g@s >= 0:
                continue
            mt = electronic(trial,symbols)
            calls += 1
            if mt.e_tot <= mf.e_tot+1e-4*(g@s):
                break
        else:
            raise RuntimeError("Line search exhausted")
        gt_cart = mt.nuc_grad_method().kernel().ravel()
        gt = (inverse(Bt).T@gt_cart)[free]
        y = gt-g
        if s@y > 1e-9*np.linalg.norm(s)*np.linalg.norm(y):
            rho = 1/(s@y)
            V = np.eye(len(g))-rho*np.outer(s,y)
            H = V@H@V.T+rho*np.outer(s,s)
            H = (H+H.T)/2
            np.linalg.cholesky(H)
        else:
            skips += 1
        history[-1].update(halvings=j,inner=len(inner)-1,step=s.copy())
        x,q,B,mf,gx = trial,qt,Bt,mt,gt_cart
    raise RuntimeError("Optimization failed to reach the gradient threshold")
```

## 6 · Run the optimization and inspect its accounting

Each record contains the geometry, measured internal vector, both gradient representations, electronic energy and cumulative cost. An outgoing step records how many times the trial was halved and how many inner corrections the accepted conversion used. A final stationary record has no outgoing step.

Do not equate a move with an electronic evaluation. Rejected converted structures can consume energy calls. Geometry corrections inside the conversion require neither energy nor gradient calls.

```python
path = minimize_geometry(x0)
end = path[-1]
print(" k       E / Eh      max |gx|    max |gq|    calls   halves   inner")
for i,row in enumerate(path):
    print(f"{i:2d}  {row['energy']:.9f}   {max(abs(row['gx'])):.2e}   "
          f"{max(abs(row['gq'])):.2e}    {row['calls']:3d}       "
          f"{row.get('halvings','–')}       {row.get('inner','–')}")
print("Accepted moves",len(path)-1,"   skipped updates",end["skips"])
print("Final distances (Å)",end["q"][:3]*BOHR)
print("Final angles (degrees)",np.rad2deg(end["q"][3:]))
assert np.all(np.diff([row["energy"] for row in path]) < 0)
for before,after in zip(path,path[1:]):
    s = difference(after["q"],before["q"])
    np.testing.assert_allclose(s,before["step"],atol=1e-12)
    assert after["energy"] <= before["energy"]+1e-4*(s@before["gq"])
```

```text
 k       E / Eh      max |gx|    max |gq|    calls   halves   inner
 0  -150.729973842   8.93e-02   8.61e-02      1       0       4
 1  -150.741954543   7.46e-02   7.70e-02      2       0       4
 2  -150.757145589   4.25e-02   4.02e-02      3       0       4
 3  -150.762095728   8.74e-03   6.87e-03      4       0       3
 4  -150.762291208   1.43e-03   2.51e-03      5       0       3
 5  -150.762303358   1.22e-03   1.31e-03      6       0       2
 6  -150.762305634   1.60e-04   1.54e-04      7       0       2
 7  -150.762305703   1.27e-05   1.35e-05      8       0       2
 8  -150.762305704   4.15e-06   2.98e-06      9       0       2
 9  -150.762305704   1.21e-06   1.31e-06     10       –       –
Accepted moves 9    skipped updates 0
Final distances (Å) [0.9494636 1.3968936 0.949465 ]
Final angles (degrees) [102.0221397 102.0221343 115.0036564]
```

## 7 · Inspect an accepted trajectory

**Experiment.** Move the slider and switch between gradient norm and energy excess. Notice when the central bond is close to its final length while the torsion is still changing. The electronic gradients are exact derivatives within the numerical RHF calculation. The line segments connect successive accepted geometries for visualization. They have no physical time scale.

```python
def draw(ax,x):
    # Fixed orthographic view, lengths in Å for the drawing.
    uv = x@np.array([[.8,0],[-.36,.8],[.48,.6]])*BOHR
    for i,j in chain[:3]:
        ax.plot(*uv[[i,j]].T,lw=4,color="#92a9b8")
    for z,label in zip(uv,"HOOH"):
        ax.scatter(*z,s=500 if label=="O" else 300,color=rust if label=="O" else ink,zorder=4)
        ax.text(*z,label,ha="center",va="center",color="white",zorder=5)
    ax.set_aspect("equal")
    ax.margins(.3)
    ax.axis("off")

def trajectory(index,quantity):
    row = path[index]
    q = row["q"]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.3,3.9),layout="constrained")
    draw(ax,row["x"])
    ax.set_title(f"Step {index}   ·   HOOH {np.rad2deg(q[5]):.2f}°")
    ax.text(.5,-.21,f"OO {q[1]*BOHR:.5f} Å    OH {q[0]*BOHR:.5f}, {q[2]*BOHR:.5f} Å",
            transform=ax.transAxes,ha="center")
    if quantity=="Gradient":
        y = [np.linalg.norm(p["gx"]) for p in path]
        bx.set_yscale("log")
        bx.set_ylabel("Cartesian norm (Eh/bohr)")
    else:
        y = [1000*(p["energy"]-end["energy"]) for p in path]
        bx.set_ylabel("Above final energy (mEh)")
    bx.plot(y,"o-",color=sea,ms=4)
    bx.scatter(index,y[index],color=gold,s=82,zorder=4)
    bx.set(title=f"{quantity}   ·   {row['calls']} energy calls so far",
           xlabel="Accepted steps",xticks=range(len(path)))
    return fig

explore(trajectory,index=widgets.IntSlider(min=0,max=len(path)-1,value=2,
        description="Step",continuous_update=False),
        quantity=widgets.ToggleButtons(options=["Gradient","Energy"]))
```

![Distorted peroxide relaxing step by step with the selected structure and energy or gradient convergence.](../../figures/14-geometry-optimizer-1.png)

## 8 · Compare with a production geometry optimizer

Start a separate PySCF/geomeTRIC run with exactly the same initial Cartesian geometry, basis, charge, spin and electronic tolerances. The reference uses its own coordinate construction, step policy and stopping tests. We request tight thresholds to make the endpoint comparison meaningful.

The small subprocess keeps geomeTRIC's logging configuration and working files separate from the notebook. Only the starting atom coordinates and element labels are passed in. The reference has no access to the final teaching geometry. Require the optimizer's convergence flag before reading its coordinates. The files are local and temporary.

```python
import tempfile
from pathlib import Path
import geometric

def reference(x,symbols):
    # geomeTRIC configures Python logging. Run it in a separate process.
    import subprocess,json
    source = """
import sys,json,numpy as np
from pyscf import gto,scf
from pyscf.geomopt import geometric_solver
inp=json.load(open('input.json'))
mol=gto.M(atom=list(zip(inp['symbols'],inp['x'])),basis='6-31g(d)',unit='Bohr',verbose=0)
mf=scf.RHF(mol)
mf.conv_tol,mf.conv_tol_grad=1e-11,1e-7
mf.max_cycle=100
ok,final=geometric_solver.kernel(mf,maxsteps=60,convergence_energy=1e-9,
    convergence_grms=2e-6,convergence_gmax=3e-6,
    convergence_drms=1e-5,convergence_dmax=2e-5)
if not ok:
    raise RuntimeError('Reference geometry did not converge')
np.save('opt.npy',final.atom_coords())
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p/"input.json").write_text(json.dumps(dict(symbols=symbols,x=x.tolist())))
        run = subprocess.run([sys.executable,"-c",source],cwd=td,capture_output=True,
                             text=True,timeout=300)
        if run.returncode:
            raise RuntimeError((run.stdout+run.stderr)[-2000:])
        return np.load(p/"opt.npy")

print("geomeTRIC",geometric.__version__)
ref = reference(x0,"HOOH")
ref_mf = electronic(ref)
ref_q = internal(ref)[0]
dq = difference(end["q"],ref_q)
print("Difference in lengths (Å)",dq[:3]*BOHR)
print("Difference in angles (degrees)",np.rad2deg(dq[3:]))
print(f"Energy difference {end['energy']-ref_mf.e_tot:+.3e} Eh")
print(f"Reference max Cartesian derivative {abs(ref_mf.nuc_grad_method().kernel()).max():.3e}")
assert abs(end["energy"]-ref_mf.e_tot) < 1e-8
assert max(abs(dq[:3])) < 5e-5 and max(abs(dq[3:])) < 3e-4
```

```text
geomeTRIC 1.1.1
```

```text
Difference in lengths (Å) [-0.0000002  0.0000002  0.0000012]
Difference in angles (degrees) [0.0000092 0.0000036 0.0005032]
Energy difference +1.307e-12 Eh
Reference max Cartesian derivative 7.943e-09
```

## 9 · Decide whether the endpoint is a minimum

Compare all six pair distances to avoid frame artifacts. The signed torsion above checks the handedness that distances alone cannot resolve. Then compute the **analytic** Cartesian Hessian of our endpoint. The positive-definite inverse used during optimization would be unsuitable for this test since we deliberately forced it to remain positive.

Use PySCF's harmonic analysis to project translations and rotations. Six positive internal curvatures and a small gradient support a local minimum for this electronic solution. They do not establish global minimality or electronic stability against every possible orbital symmetry breaking.

```python
from pyscf.hessian import thermo
def distances(z):
    i,j = np.triu_indices(len(z),1)
    return BOHR*np.linalg.norm(z[i]-z[j],axis=1)

delta = distances(end["x"])-distances(ref)
np.testing.assert_allclose(delta,0.,atol=1e-4)
final = electronic(end["x"])
freq = thermo.harmonic_analysis(final.mol,final.Hessian().kernel())["freq_wavenumber"]
print("Unscaled harmonic wavenumbers (cm⁻¹)",freq.round(2))
print("Max Cartesian gradient",abs(final.nuc_grad_method().kernel()).max())
assert len(freq)==6 and max(abs(freq.imag))<1e-6 and min(freq.real)>0
assert abs(final.nuc_grad_method().kernel()).max()<3e-6
fig,(ax,bx) = plt.subplots(1,2,figsize=(10.6,3.7),layout="constrained")
ax.bar(np.arange(1,7),freq.real,color=sea)
ax.set(title="Independent curvature check",xlabel="Vibrational mode",ylabel="Wavenumber (cm⁻¹)")
bx.bar(np.arange(6),delta*1e6,color=[rust if d<0 else ink for d in delta])
bx.axhline(0,lw=1,color=ink)
bx.set_xticks(range(6),["0–1","0–2","0–3","1–2","1–3","2–3"])
bx.set(title="Teaching code minus geomeTRIC",xlabel="Atom pair",ylabel="Distance difference (10⁻⁶ Å)")
show(fig)
```

```text
Unscaled harmonic wavenumbers (cm⁻¹) [ 407.85 1144.88 1496.06 1632.48 4076.09 4077.15]
Max Cartesian gradient 1.2056584086650446e-06
```

![Six peroxide harmonic modes and differences from geomeTRIC in all six pair distances.](../../figures/14-geometry-optimizer-2.png)

## 10 · Reproduce a constrained point by another route

At 60° freeze the sixth primitive, index 5. Chapter 13 enforced the constraint by explicit elimination in a fixed frame. The present optimizer instead iterates the inverse map and recalculates all Cartesian coordinates. Require agreement with the independently recorded relaxed energy, and check the realized torsion throughout the entire trajectory.

For one constraint the component of $g_x$ along the torsion row is allowed. Subtract that projection to verify the remaining Cartesian forces.

```python
locked = minimize_geometry(peroxide(60.),fixed=(5,))
for row in locked:
    assert abs(difference(row["q"],locked[0]["q"])[5]) < 1e-9
last = locked[-1]
A = internal(last["x"])[1][5]
gx = last["gx"]
tangent = gx-A*(A@gx)/(A@A)
print("Constrained energy",last["energy"],"Eh")
print("Full and projected gradient norms",np.linalg.norm(gx),np.linalg.norm(tangent))
print("Torsion",np.rad2deg(last["q"][5]),"degrees")
assert abs(last["energy"]-(-150.75668378)) < 2e-8
assert max(abs(tangent)) < 1e-5 and np.linalg.norm(gx) > 1e-3
```

```text
Constrained energy -150.75668377760314 Eh
Full and projected gradient norms 0.01496699318811278 3.709508911833432e-06
Torsion 60.00000000000001 degrees
```

## 11 · Worked challenge, change molecule and test a bad chart

Use water with atom order O,H,H, two distinct bond lengths and a 99° angle. Optimize all three independent variables. Equal OH distances should emerge without enforcing equality. For an isolated nonlinear triatomic molecule the three internals span the entire shape space. Do not reuse the earlier 6-31G water reference because we now include heavy-atom polarization functions.

Then add a redundant terminal H–H distance. This implementation must reject the overspecified chart, even though the Wilson pseudoinverse itself can be evaluated. The quasi-Newton update assumes independent variables, and arbitrary targets in the redundant space can be inconsistent.

```python
a = np.deg2rad(99.)
water0 = np.array([[0.,0.,0.],[1.04,0.,0.],[.91*np.cos(a),.91*np.sin(a),0.]])/BOHR
water_defs = [(0,1),(0,2),(1,0,2)]
wp = minimize_geometry(water0,"OHH",water_defs)
w = wp[-1]
print("OH lengths (Å)",w["q"][:2]*BOHR,"  angle",np.rad2deg(w["q"][2]))
print("Steps",len(wp)-1,"   final energy",w["energy"],"Eh")
assert abs(w["q"][0]-w["q"][1]) < 2e-5 and max(abs(w["gx"])) < 3e-6
try:
    minimize_geometry(water0,"OHH",water_defs+[(1,2)])
except ValueError as err:
    print("Expected diagnostic",err)
else:
    raise AssertionError("Redundant chart was incorrectly accepted")
```

```text
OH lengths (Å) [0.9475628 0.9475631]   angle 105.58475067012752
Steps 7    final energy -76.00934133074203 Eh
Expected diagnostic Choose independent coordinates for a nonlinear molecule
```

## 12 · Reuse the optimized geometry

An XYZ record uses Å, while the solver stores bohr. Keep the electronic method, basis, charge and spin in the comment. Reparse the text as a final units check. This copyable record is useful for a subsequent frequency or pathway calculation.

```python
def xyz_text(symbols,z):
    lines = [str(len(z)),"RHF/6-31G(d) charge 0 spin 0 | coordinates in angstrom"]
    for label,row in zip(symbols,z*BOHR):
        lines.append(f"{label:2} "+" ".join(f"{v: .10f}" for v in row))
    return "\n".join(lines)

record = xyz_text("HOOH",end["x"])
print(record)
coords = np.array([line.split()[1:] for line in record.splitlines()[2:]],float)
np.testing.assert_allclose(coords/BOHR,end["x"],atol=2e-10,rtol=0)
```

```text
4
RHF/6-31G(d) charge 0 spin 0 | coordinates in angstrom
H  -0.1253280475  0.9713960347 -0.1245443593
O   0.1293590687  0.0945049325  0.1356049592
O   1.5169487662  0.1363754795 -0.0198089333
H   1.8193622825  0.0290347470  0.8737836893
```

## Reading and source map

- [PySCF geometry optimization guide](https://pyscf.org/user/geomopt.html) and [geometric_solver.py](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/geomopt/geometric_solver.py) explain the interface used in section 8. Follow `kernel` to the gradient scanner and the returned convergence flag.
- [Wang and Song (2016)](https://doi.org/10.1063/1.4952956) introduces translation–rotation internal coordinates. [geomeTRIC, How It Works](https://geometric.readthedocs.io/en/latest/how-it-works.html) describes the larger optimizer's coordinate and trust-region machinery.
- [Bakken and Helgaker (2002)](https://doi.org/10.1063/1.1515483) and [Fletcher (1970)](https://doi.org/10.1093/comjnl/13.3.317) motivate the initial curvature model and the secant update.
- [PySCF harmonic analysis](https://pyscf.org/_modules/pyscf/hessian/thermo.html) supplies the final vibrational check. A future saddle-point search will need to retain a negative direction in the model.

---

[Constraints and relaxed torsion scans](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/molecular-optimization/13-constrained-scans.md)