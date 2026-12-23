# 11 · From an internal step to Cartesian atoms

[← 10](../molecular-optimization/10-wilson-matrix.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 12](../molecular-optimization/12-model-hessians.md)  |  Helpful first [10](../molecular-optimization/10-wilson-matrix.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/11-back-transformation.ipynb) · [Notebook](../../notebooks/11-back-transformation.ipynb)

**A geometry optimizer proposes a 65° torsion change. Where should each atom go?** A single pseudoinverse maps infinitesimal changes. Applying it once to a finite rotation can stretch the bonds dramatically. We will implement iterative back-transformation, check it against a known geometry, cross the torsion seam, and expose a target that cannot be reached.

The inner iterations here cost geometry operations only. PySCF enters later to quantify the energy error introduced by a bad conversion. Run on a CPU. We use bohr for distances and radians for angles.

## 1 · Pose an inverse problem

Start at $x_0$ and ask for $q_t=q(x_0)+s$. Define a residual in internal space and relinearize at $x_k$,

```math
r_k=q_t-q(x_k),\qquad
q(x_k+d)=q(x_k)+B_kd+O(\lVert d\rVert^2).
```

For angular variables representing a full rotation, take the principal signed residual. Bond angles stay between zero and π and do not wrap. At every inner iteration solve

```math
d_k=B_k^+r_k,\qquad d_k\in\arg\min_d\lVert B_kd-r_k\rVert^2,
\qquad x_{k+1}=x_k+\eta_kd_k .
```

More precisely, minimize the residual first and select the minimum-length member of the minimizing set. The singular value decomposition gives $d_k=B_k^+r_k$. For full row rank, the first-order residual vanishes with $\eta_k=1$. The omitted nonlinear term remains. For redundant coordinates the linear residual can itself be nonzero.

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

## 2 · Implement the forward measurements and the inverse differential

Our chain is H₀–O₁–O₂–H₃. The Wilson matrix maps twelve Cartesian entries to three lengths, two angles and one torsion. For each bond take the normalized difference of the end positions. For each bend differentiate the normalized dot product. For the torsion use the signed rotation between the two projected outer arms, including the moving central axis. The full derivation is in Chapter 10.

The rows have different numerical scales. We use an unweighted Euclidean residual in the stated units. Redundant sets may give a different least-squares compromise after rescaling.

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

start = peroxide(65.)
goal = peroxide(130.)
q0,B0 = internal(start)
target = internal(goal)[0]
step = difference(target,q0)
print("Requested internal displacement",step)
print("Wilson shape",B0.shape,"   condition number",np.linalg.cond(B0))
```

```text
Requested internal displacement [0.       0.       0.       0.       0.       1.134464]
Wilson shape (6, 12)    condition number 2.8279526378375763
```

## 3 · Predict the error of a single linear correction

For any component with second Cartesian derivative $K_i$, Taylor expansion gives

```math
q_i(x+d)=q_i(x)+B_i d+\tfrac12 d^TK_i d+O(\lVert d\rVert^3).
```

If $B d=s$ and the requested displacement is multiplied by $t$, the residual after one linear correction is $-t^2d^TK_i d/2$ to leading order. Halving the request should reduce a nonzero leading error roughly fourfold. Measure both the total residual and the spurious motion of the OH lengths.

```python
linear = (inverse(B0)@step).reshape(start.shape)
once = start+linear
previous = None
for factor in (1.,.5,.25,.125,.0625):
    measured = internal(start+factor*linear)[0]
    error = difference(q0+factor*step,measured)
    norm = np.linalg.norm(error)
    print(f"Scale {factor:6.4f}   error {norm:.6e}   ratio {previous/norm if previous else 0:.3f}"
          f"   left OH drift {-BOHR*error[0]:+.6f} Å")
    previous = norm
assert np.linalg.norm(difference(target,internal(once)[0])) > .01
```

```text
Scale 1.0000   error 4.134321e-01   ratio 0.000   left OH drift +0.131917 Å
Scale 0.5000   error 1.071921e-01   ratio 3.857   left OH drift +0.034604 Å
Scale 0.2500   error 2.711909e-02   ratio 3.953   left OH drift +0.008766 Å
Scale 0.1250   error 6.810421e-03   ratio 3.982   left OH drift +0.002199 Å
Scale 0.0625   error 1.705846e-03   ratio 3.992   left OH drift +0.000550 Å
```

## 4 · Backtrack the geometry residual

Choose the merit function $F(x)=r^Tr/2$. Away from a torsion discontinuity, its directional derivative along the pseudoinverse correction is

```math
\nabla F^Td=-r^TBB^+r=-\lVert BB^+r\rVert^2.
```

The last equality follows because $BB^+$ is an orthogonal projector. Halving the proposed correction can rescue an overshoot. If the residual is entirely perpendicular to the attainable space, that slope vanishes. A tiny correction does not certify success. Check the **actual residual** and return an explicit failure flag when no trial reduces it.

This inner search ignores molecular energy. An outer optimizer must test the energy separately. The code stores intermediate geometries so we can inspect the iterations.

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

solved,history,ok = backtransform(start,target)
assert ok
print("Iteration   residual      measured torsion")
for i,(z,err) in enumerate(history):
    print(f"{i:6d}    {err:12.4e}    {np.rad2deg(internal(z)[0][-1]):10.6f}°")
print("Net translation of centroid (bohr)",(solved-start).mean(axis=0))
np.testing.assert_allclose(internal(solved)[0],target,atol=1e-10,rtol=0)
```

```text
Iteration   residual      measured torsion
     0      1.1345e+00     65.000000°
     1      4.1343e-01    124.237640°
     2      2.1310e-02    130.476215°
     3      1.0463e-04    129.997653°
     4      1.8574e-09    130.000000°
     5      3.1402e-16    130.000000°
Net translation of centroid (bohr) [-0.  0.  0.]
```

## 5 · Watch the inner iterations

**Experiment.** Choose a target angle and move through the iterations. The left panel shows the projected atomic positions. On the right the marker identifies the current residual. Check how many iterations are needed to restore bond lengths after a large twist. The line between iteration results is a numerical history, not a reaction trajectory.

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

def iterate(angle,percent):
    t = internal(peroxide(angle))[0]
    z,trace,success = backtransform(start,t)
    assert success
    j = round((len(trace)-1)*percent/100)
    pos = trace[j][0]
    err = np.maximum([p[1] for p in trace],1e-16)
    q = internal(pos)[0]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    draw(ax,pos)
    ax.set_title(f"Target {angle}°   ·   measured {np.rad2deg(q[-1]):.3f}°")
    ax.text(.5,-.21,f"OH {q[0]*BOHR:.5f} Å    OO {q[1]*BOHR:.5f} Å",
            transform=ax.transAxes,ha="center")
    bx.semilogy(err,"o-",color=sea)
    bx.scatter(j,err[j],s=85,color=gold,zorder=4)
    bx.axhline(1e-10,color=ink,lw=1,ls=":")
    bx.set(title=f"Iteration {j} of {len(trace)-1}   ·   slider {percent}%",
           xlabel="Inner correction",ylabel="Internal residual norm",xticks=np.arange(len(trace)))
    return fig

explore(iterate,angle=widgets.IntSlider(min=75,max=175,value=130,step=5,description="Target °",
        continuous_update=False),percent=widgets.IntSlider(min=0,max=100,value=25,
        description="Progress %",continuous_update=False))
```

![Peroxide back-transformation geometry and a logarithmic residual plot with a selected iteration.](../../figures/11-back-transformation-1.png)

## 6 · Compare structures independently of the laboratory frame

The direct builder fixes the oxygens. The pseudoinverse distributes motion over the atoms. Two equivalent results can look different as raw arrays. First remove translations by centering on the unweighted centroid. For row coordinates $X,Y$ minimize $\lVert XR-Y\rVert_F^2$ over proper rotations. Expanding the square leaves maximization of $\mathrm{Tr}(R^TX^TY)$.

For $X^TY=U\Sigma V^T$, use the Kabsch solution

```math
R=U\,\mathrm{diag}(1,1,\det(UV^T))\,V^T.
```

The determinant correction rules out reflections. Keep the atom order fixed. We report the root mean square of the Euclidean distances per atom in Å.

```python
def align(x,y):
    xc,yc = x-x.mean(axis=0),y-y.mean(axis=0)
    U,_,Vt = np.linalg.svd(xc.T@yc)
    R = U@np.diag([1.,1.,np.linalg.det(U@Vt)])@Vt
    assert np.linalg.det(R) > .999999
    return xc@R+y.mean(axis=0)

def rms(x,y):
    return BOHR*np.linalg.norm(x-y)/np.sqrt(len(x))

print("Raw RMSD",rms(solved,goal),"Å")
print("Aligned RMSD",rms(align(solved,goal),goal),"Å")
print("One-step RMSD",rms(align(once,goal),goal),"Å")
assert rms(align(solved,goal),goal) < 1e-8
```

```text
Raw RMSD 0.4517482292328553 Å
Aligned RMSD 3.0100659891091664e-16 Å
One-step RMSD 0.07677290693017062 Å
```

## 7 · Quantify the electronic consequence

Use fresh RHF/6-31G(d) energies at the requested structure, the one-shot displacement and the converged back-transformation. A rigid rotation should be invisible to the energy. A bond stretched by the tangent approximation is a real change of the molecular problem. The two energy differences need not have the same sign for another starting conformation.

```python
def electronic(x,symbols="HOOH"):
    mol = gto.M(atom=list(zip(symbols,x)),unit="Bohr",basis="6-31g(d)",verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.max_cycle = 100
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF did not converge at the trial geometry")
    return mf

Egoal = electronic(goal).e_tot
for label,z in [("Linear",once),("Iterated",solved)]:
    delta = electronic(z).e_tot-Egoal
    print(f"{label:10} energy error {delta*1000:+.7f} mEh")
assert abs(delta) < 1e-8
fig,ax = plt.subplots(figsize=(8,3.3),layout="constrained")
for shift,z,label,color in [(-.17,once,"Linear",rust),(.17,solved,"Iterated",sea)]:
    values = BOHR*(internal(z)[0][:3]-target[:3])
    ax.bar(np.arange(3)+shift,values,.34,color=color,label=label)
ax.axhline(0,color=ink,lw=.8)
ax.set(title="A nominal pure twist can change bond lengths",ylabel="Signed error (Å)",
       xticks=[0,1,2],xticklabels=["Left OH","OO","Right OH"])
ax.legend(loc="upper center",ncol=2)
show(fig)
```

```text
Linear     energy error +41.6356513 mEh
Iterated   energy error -0.0000000 mEh
```

![Bond length errors of a linear step and a converged inverse map compared with the directly built structure.](../../figures/11-back-transformation-2.png)

## 8 · Worked challenge, separate a bad branch from an impossible target

First request −175° starting at +175°. The correct local change is +10°. Then use the seven coordinates formed by adding terminal H–H distance. Create both a consistent target from the direct builder and an inconsistent one by adding 0.2 bohr to that last distance alone. All six chain variables already determine the terminal distance by geometry. No rigid rotation or further inner iteration can fix the conflict.

```python
left,right = peroxide(175.),peroxide(-175.)
ql,qr = internal(left)[0],internal(right)[0]
z,trace,success = backtransform(left,qr)
print("Wrapped step",np.rad2deg(difference(qr,ql)[-1]),"degrees")
assert success and rms(align(z,right),right)<1e-8
extra = chain+[(0,3)]
valid = internal(goal,extra)[0]
invalid = valid.copy()
invalid[-1] += .2
for t,expected in [(valid,True),(invalid,False)]:
    z,trace,success = backtransform(start,t,extra)
    qz,Bz = internal(z,extra)
    r = difference(t,qz,extra)
    print(f"Success {success}   residual {np.linalg.norm(r):.3e}   "
          f"stationarity of residual fit {np.linalg.norm(Bz.T@r):.3e}")
    assert success==expected
```

```text
Wrapped step 10.000000000000004 degrees
Success True   residual 1.127e-12   stationarity of residual fit 1.728e-12
Success False   residual 8.664e-02   stationarity of residual fit 4.595e-13
```

A small residual gradient can coexist with a large residual. This is a stationary least-squares fit to inconsistent data. An outer optimizer should reject the proposed target, reduce its step or choose an independent coordinate set. A finite tangent-space projection by itself cannot enforce nonlinear compatibility.

## 9 · What depends on the choice of metric?

Minimize $d^TMd/2$ subject to $Bd=r$ for positive diagonal $M$. Write $w=M^{1/2}d$ and solve the ordinary minimum-length problem in $w$. Then

```math
d=M^{-1/2}(BM^{-1/2})^+r.
```

Compare the first correction with mass weighting. Both should reproduce the same linearized internal change. Oxygen motion is more expensive under the mass metric. This choice concerns the coordinate conversion and does not introduce molecular dynamics.

```python
mass = np.repeat([1.,16.,16.,1.],3)
D = np.diag(1/np.sqrt(mass))
weighted = D@inverse(B0@D)@step
np.testing.assert_allclose(B0@weighted,step,atol=1e-12)
for label,d in [("Euclidean",linear.ravel()),("Mass metric",weighted)]:
    print(label," Cartesian norm",round(np.linalg.norm(d),6),
          " weighted norm",round(np.linalg.norm(np.sqrt(mass)*d),6))
assert np.linalg.norm(np.sqrt(mass)*weighted) <= np.linalg.norm(np.sqrt(mass)*linear.ravel())+1e-10
```

```text
Euclidean  Cartesian norm 1.021492  weighted norm 2.65642
Mass metric  Cartesian norm 1.341642  weighted norm 1.391373
```

## Reading and source map

- [Kabsch, Acta Crystallographica A32, 922 (1976)](https://doi.org/10.1107/S0567739476001873) develops optimal rotation for paired vector sets.
- [geomeTRIC, How It Works](https://geometric.readthedocs.io/en/latest/how-it-works.html) explains nonlinear internal-to-Cartesian conversions. Follow `newCartesian` in [internal.py](https://github.com/leeping/geomeTRIC/blob/master/geometric/internal.py).
- [Geometry optimization speedup through a geodesic approach to internal coordinates](https://doi.org/10.1063/5.0060146) explores following a curved displacement on the coordinate manifold. Our iteration instead solves a prescribed endpoint problem.

---

[The Wilson B matrix and redundant coordinates](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/molecular-optimization/10-wilson-matrix.md) · [Model Hessians and coordinate scaling](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/molecular-optimization/12-model-hessians.md)