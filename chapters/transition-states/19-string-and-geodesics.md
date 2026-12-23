# 19 · String methods and geodesic interpolation

[← 18](../transition-states/18-nudged-elastic-band.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 20](../modern-methods/20-hessian-products.md)  |  Helpful first [10](../molecular-optimization/10-wilson-matrix.md) · [18](../transition-states/18-nudged-elastic-band.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/19-string-and-geodesics.ipynb) · [Notebook](../../notebooks/19-string-and-geodesics.ipynb)

**How far can geometry alone take us toward a reaction path?** We will generate HCN → HNC structures with no electronic calls, differentiate a discrete geodesic objective, and use those structures to start a simplified string calculation on the RHF/6-31G(d) surface. We then double the number of intervals and measure three different errors.

Chapter 18 used springs to control image density. Here we explicitly redistribute the points. The geometry section implements a small, regularized variant inspired by geodesic interpolation. Its feature map and solver are specified completely below. For a direct comparison with the published software see the source links at the end.

## 1 · Begin with a bad path

Use the same three shape variables as the band calculation. In bohr let $D$ be the CN distance. Place C and N at $\mp D/2$ along the horizontal axis and H at $(X,Y)$. Define $q=(2.5D,X,Y)$ and flatten $x=Jq$ in H, C, N order. The CN scaling sets the metric for the **electronic string** and reduces the step response of the stiff stretch. We will construct a different metric for initialization.

Take the independently optimized linear endpoints from Chapter 17. Interpolate their coordinates and measure distances before any energy calculation. The closest sampled contact depends strongly on the number of images. Even if the samples miss an exact collision, the continuous line still crosses both heavy nuclei.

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

scale = 2.5
J = np.zeros((9,3))
J[3,0],J[6,0] = -.5/scale,.5/scale
J[0,1] = J[1,2] = 1.

def xyz(q):
    return (J@q).reshape(3,3)

def chart(r,d,side):
    return np.array([scale*d,side*(r+d/2),0.])/BOHR

A = chart(1.05860825,1.13252255,-1)
B = chart(.98451803,1.15425861,1)
Ets = -92.791418974081  # independent stationary point from 16

@lru_cache(maxsize=8192)
def evaluate(key):
    mf = electronic(xyz(key))
    return mf.e_tot,J.T@mf.nuc_grad_method().kernel().ravel()

def band(X):
    e,g = zip(*(evaluate(tuple(q)) for q in X))
    return np.array(e),np.array(g)

def bow(n):
    t = np.linspace(0,1,n)
    X = A+(B-A)*t[:,None]
    X[:,1] = A[1]+(B[1]-A[1])*(1-np.cos(np.pi*t))/2
    X[1:-1,2] = 1.25*np.sin(np.pi*t[1:-1])/BOHR
    return X

def spacing(X):
    return np.linalg.norm(np.diff(X,axis=0),axis=1)

def distances(X):
    return np.array([[np.linalg.norm(h-c),np.linalg.norm(h-n),np.linalg.norm(c-n)]
                     for h,c,n in map(xyz,X)])*BOHR

line = np.linspace(A,B,9)
arch = bow(9)
for label,X in [("Linear",line),("Arch",arch)]:
    print(label,"shortest sampled HC, HN, CN / Å",distances(X).min(axis=0))
print("Electronic calls",evaluate.cache_info().misses)
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
Linear shortest sampled HC, HN, CN / Å [0.1404111 0.1906058 1.1325226]
Arch shortest sampled HC, HN, CN / Å [1.0511246 0.984518  1.1325226]
Electronic calls 0
```

## 2 · Pull back a distance metric

Suppose an HC length changes by 0.1 Å. Does the same change matter as much when the atoms are far apart? Use a decreasing function of pair distance so the short contact matters more. For each pair $p$ define

```math
r_p=\lVert x_i-x_j\rVert,\qquad
w_p=\exp[-\alpha(r_p/r_p^0-1)],\qquad
z(q)=(w_{HC},w_{HN},w_{CN},\epsilon q).
```

Use $\alpha=1.7$, reference lengths 1.06, 1.00 and 1.15 Å and $\epsilon=0.09$ per bohr. These are transparent modeling choices. For infinitesimal changes,

```math
\lVert dz\rVert^2=dq^T G(q)dq,\qquad
G=W^TW,\qquad W=\frac{\partial z}{\partial q}.
```

The last three rows add $\epsilon^2 I$ to the metric. At a linear structure all three pair distances are insensitive to a first-order transverse displacement. Those three rows keep the metric positive definite. They also discourage arbitrarily large excursions where exponential features barely change.

The derivative uses the three-row Cartesian block $J_i$ for atom $i$,

```math
\frac{\partial w_p}{\partial q}
=-\frac{\alpha w_p}{r_p^0}\frac{(x_i-x_j)^T}{r_p}(J_i-J_j).
```

To see the shape of this expression, the unit bond vector is a row with three entries and the block difference is three by three. Stacking all derivatives yields a six by three matrix. At a collision the unit bond vector is undefined. Start the search on the smooth arch so the transverse derivative can act.

## 3 · Turn a continuous geodesic problem into a least-squares problem

For a curve on the unit interval, Cauchy–Schwarz bounds its squared length by the integral of squared speed. Equality holds at constant feature speed. Seeking a shortest curve with that parametrization suggests minimizing

```math
\mathcal E=\tfrac12\int_0^1\dot q^TG(q)\dot q\,dt,\qquad
S=\tfrac12\sum_{i=0}^{n-2}\lVert z(q_{i+1})-z(q_i)\rVert^2 .
```

A uniform finite difference produces $S$ up to a constant factor of $n-1$. These are chord lengths in the embedding. A finite discretization and a local search can each introduce error. Compare objective values at a fixed number of images.

Stack the six-component segment differences in $r$. Its Jacobian $K$ has just two nonzero blocks in each block row, $-W_i$ and $W_{i+1}$. Remove the endpoint columns because those coordinates are fixed. For nine images the result has 48 rows and 21 columns. The gradient and interior stationarity condition are

```math
\nabla S=K^Tr,\qquad
W_i^T(2z_i-z_{i-1}-z_{i+1})=0.
```

The discrete feature acceleration is perpendicular to all available tangent directions. This is the geometric meaning of the optimized curve.

## 4 · Solve by Gauss–Newton and test the Jacobian

Linearize $r(q+p)\approx r+Kp$ and minimize the squared residual of that linear approximation. This drops the residual-weighted feature second derivatives in the exact Hessian. Solve by least squares to avoid forming normal equations. Require sufficient decrease in the actual geometric objective after halving the step if necessary.

```python
pairs = [(0,1),(0,2),(1,2)]
r0 = np.array([1.06,1.,1.15])/BOHR

def features(q,eps=.09):
    x,D = xyz(q),J.reshape(3,3,3)
    R = np.array([x[i]-x[j] for i,j in pairs])
    r = np.linalg.norm(R,axis=1)
    dr = np.array([u@(D[i]-D[j]) for u,(i,j) in zip(R/r[:,None],pairs)])
    w = np.exp(-1.7*(r/r0-1))
    return np.r_[w,eps*q],np.vstack([(-1.7*w/r0)[:,None]*dr,eps*np.eye(3)])

def residual(X):
    z,W = zip(*(features(q) for q in X))
    K = np.zeros((len(X)-1,6,len(X),3))
    for i in range(len(X)-1):
        K[i,:,i] = -W[i]
        K[i,:,i+1] = W[i+1]
    return np.diff(z,axis=0).ravel(),K[:,:,1:-1,:].reshape(6*(len(X)-1),-1)

def geodesic(X):
    X = X.copy()
    history = []
    for it in range(150):
        r,K = residual(X)
        g = K.T@r
        history.append((X.copy(),r@r/2,np.linalg.norm(g)))
        if np.linalg.norm(g)<1e-7:
            return history
        p = np.linalg.lstsq(K,-r,rcond=None)[0]
        for j in range(24):
            trial = X.copy()
            trial[1:-1] += (p/2**j).reshape(-1,3)
            rt,_ = residual(trial)
            if rt@rt/2 <= r@r/2+1e-4*(g@p)/2**j:
                X = trial
                break
        else:
            raise RuntimeError("Geometric line search failed")
    raise RuntimeError(history[-1][2])

r,K = residual(arch)
v = np.sin(np.arange(K.shape[1])+1.)
v /= np.linalg.norm(v)
def perturb(h):
    trial = arch.copy()
    trial[1:-1] += h*v.reshape(-1,3)
    return residual(trial)[0]

h = 1e-5
err = np.linalg.norm((perturb(h)-perturb(-h))/(2*h)-K@v)
print("Block Jacobian",K.shape,"directional error",err)
assert err<1e-8
G = geodesic(arch)
seed = G[-1][0]
print("Geometric objective",G[0][1],"→",G[-1][1],"gradient norm",G[-1][2])
print("Smallest distances / Å",distances(seed).min(axis=0))
assert G[-1][1]<G[0][1] and evaluate.cache_info().misses==0
```

```text
Block Jacobian (48, 21) directional error 7.138957071501034e-11
Geometric objective 0.1895228161206014 → 0.139893039813441 gradient norm 7.617550965482332e-08
Smallest distances / Å [1.0586083 0.984518  1.1272572]
```

## 5 · What has been optimized?

Compare the location of hydrogen relative to the CN midpoint and the separation of adjacent structures in feature space. A path with almost equal feature increments can have very different spacings in $q$. The geometric solver cannot know which structures are high in electronic energy. It also cannot choose between mirror-related sides of the plane from distances alone.

```python
fig,(ax,bx) = plt.subplots(1,2,figsize=(10.4,3.7),layout="constrained")
for X,name,col in [(line,"Linear",ink),(arch,"Arch",gold),(seed,"Geodesic",sea)]:
    ax.plot(X[:,1]*BOHR,X[:,2]*BOHR,"o-",ms=4,color=col,label=name)
    if name!="Linear":
        dz = np.diff([features(q)[0] for q in X],axis=0)
        bx.plot(np.linalg.norm(dz,axis=1),"o-",color=col,label=name)
ax.set(title="Hydrogen relative to CN midpoint",xlabel="X / Å",ylabel="Y / Å",ylim=(-.15,1.8))
ax.legend(ncol=3,fontsize=8)
bx.set(title="The distance used for initialization",xlabel="Interval",ylabel="Feature chord length")
bx.legend()
show(fig)
```

![Hydrogen positions for three geometric guesses and feature increments before and after optimization.](../../figures/19-string-and-geodesics-1.png)

## 6 · Replace geometric smoothing with electronic evolution

For a continuous string $\phi(t)$ denote its unit tangent by $\tau$. Only the normal velocity changes the shape. Tangential motion changes the labeling of points. In an evolution variable $\sigma$ one may write

```math
\frac{\partial\phi}{\partial\sigma}
=-(I-\tau\tau^T)\nabla E+\lambda\tau .
```

In the simplified string method move the interior nodes by the **full** negative gradient and then restore uniform arc labels. The tangential part is absorbed by reparametrization in the continuous limit. At finite spacing and finite step the operations introduce measurable errors.

Compute the trial nodes $z_i=q_i-\eta g_i$ with $g_i=J^Tg_x$ and keep endpoints unchanged. Here $z_i$ denotes a trial coordinate, separate from the earlier feature map. Accumulate $l_j=\sum_{i<j}\lVert z_{i+1}-z_i\rVert$. For desired label $b=k l_{n-1}/(n-1)$ find $l_j\le b\le l_{j+1}$ and interpolate

```math
q_k^{\rm new}=z_j+\frac{b-l_j}{l_{j+1}-l_j}(z_{j+1}-z_j).
```

The new labels are equally spaced along the **old polyline**. New chords across vertices can be shorter. The implementation uses linear interpolation independently in each component with the same labels.

## 7 · Distinguish three termination questions

1. Is the update small? Measure the maximum node displacement after redistribution.
2. Is the path close to a minimum energy path? Estimate the normal gradient using a centered tangent and inspect the spacing spread.
3. Did a node land on a saddle? Check the true gradient at the highest node and compare its energy against Chapter 16.

The displacement test alone answers only the first question. A very small time step could satisfy it almost immediately. Use a fixed $\eta=1.6$ in atomic units for both resolutions.

```python
def redistribute(X):
    arcs = np.r_[0.,np.cumsum(spacing(X))]
    assert np.all(np.diff(arcs)>1e-10)
    t = np.linspace(0,arcs[-1],len(X))
    return np.column_stack([np.interp(t,arcs,x) for x in X.T])

def normal_error(X,g):
    tau = X[2:]-X[:-2]
    tau /= np.linalg.norm(tau,axis=1)[:,None]
    gp = g[1:-1] - np.sum(g[1:-1]*tau,axis=1)[:,None]*tau
    return np.max(np.linalg.norm(gp,axis=1))

def string(X,alpha=1.6):
    history = []
    for it in range(90):
        e,g = band(X)
        Z = X.copy()
        Z[1:-1] -= alpha*g[1:-1]
        Y = redistribute(Z)
        move = np.linalg.norm(Y-X,axis=1).max()
        history.append((X.copy(),e,g,move,normal_error(X,g)))
        if move<3e-5:
            return history
        X = Y
    raise RuntimeError(move)

def solve(n):
    before = evaluate.cache_info().misses
    init = geodesic(bow(n))[-1][0]
    X0 = redistribute(init)
    assert distances(X0).min()>.85
    run = string(X0)
    X,e,g,move,err = run[-1]
    p = np.argmax(e)
    print(n,"nodes",len(run)-1,"updates",evaluate.cache_info().misses-before,"new gradients")
    print("max move",move,"normal residual",err,"spacing range",np.ptp(spacing(X)))
    print("highest node",p,"true gradient norm",np.linalg.norm(g[p]))
    print("sampled barrier kcal/mol",(e[p]-e[0])*kcal,"error from RFO",(e[p]-Ets)*kcal)
    assert np.allclose(X[[0,-1]],[A,B]) and np.max(abs(g[[0,-1]]))<2e-6
    assert err<run[0][-1] and move<3e-5
    return run

coarse = solve(9)
```

```text
9 nodes 21 updates 156 new gradients
max move 2.3816962756474604e-05 normal residual 0.007887239630945553 spacing range 0.0060967396926217
highest node 3 true gradient norm 0.02291275674460082
sampled barrier kcal/mol 48.445825352272735 error from RFO -3.712724777470691
```

## 8 · Double the number of intervals

Generate a fresh geometric path with 17 images. The molecular model and string step stay unchanged. The additional electronic gradients are the main computational cost. The peak reference is used only to diagnose sampling.

```python
fine = solve(17)
for run in [coarse,fine]:
    X,e,g,move,err = run[-1]
    print("Peak distances HC, HN, CN / Å",distances(X)[np.argmax(e)])
assert fine[-1][-1]<coarse[-1][-1]
```

```text
17 nodes 21 updates 330 new gradients
max move 2.9371125364248727e-05 normal residual 0.0033599696580824583 spacing range 0.0014383773488029217
highest node 7 true gradient norm 0.0007576301742832375
sampled barrier kcal/mol 52.15489791653487 error from RFO -0.0036522132085571243
Peak distances HC, HN, CN / Å [1.1121971 1.6204747 1.1617379]
Peak distances HC, HN, CN / Å [1.1562068 1.4481043 1.1691453]
```

### Read the two errors separately

Use a logarithmic scale for the iteration plot. When the string appears to stop moving, inspect the remaining perpendicular gradient. Interpolation across a curved segment and the centered tangent approximation both matter. A coarse converged polygon need not be tangent to the true gradient at each vertex.

```python
fig,(ax,bx) = plt.subplots(1,2,figsize=(10.5,3.8),layout="constrained")
for run,col in [(coarse,sea),(fine,rust)]:
    X,e,g,move,err = run[-1]
    name = f"{len(X)} images"
    ax.plot(np.linspace(0,1,len(X)),(e-e[0])*kcal,"o-",color=col,ms=4,label=name)
    bx.semilogy([row[-2] for row in run],color=col,label=f"{len(X)} move")
    bx.semilogy([row[-1] for row in run],"--",color=col,label=f"{len(X)} normal")
ax.axhline((Ets-e[0])*kcal,color=ink,lw=1,ls="--",label="RFO saddle")
ax.set(title="Does a node sample the peak?",xlabel="Fractional label",ylabel="E − HCN / (kcal/mol)")
ax.legend(fontsize=8)
bx.set(title="Small moves can hide normal force",xlabel="Update",ylabel="Magnitude / respective atomic units")
bx.legend(fontsize=8,ncol=2)
show(fig)
```

![Electronic energy peaks for two string resolutions and the separate fixed-point and normal-force diagnostics.](../../figures/19-string-and-geodesics-2.png)

## 9 · Inspect the geometric guess as it relaxes

Move the iteration slider while keeping a node label fixed. Watch the hydrogen position and energy change. A node is a sample label after redistribution. It has no persistent particle identity. The first energy curve uses the geometric path resampled in the string metric.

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

def panel(step,index):
    X,e,g,move,err = coarse[step]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    draw(ax,xyz(X[index]))
    hc,hn,_ = distances(X)[index]
    ax.set_title(f"HC {hc:.3f} Å    ·    HN {hn:.3f} Å")
    bx.plot((coarse[-1][1]-e[0])*kcal,"--",color=ink,label="Final")
    bx.plot((e-e[0])*kcal,"o-",color=sea,label="Current")
    bx.scatter(index,(e[index]-e[0])*kcal,s=85,color=rust,zorder=4)
    bx.set(title=f"Update {step}   ·   node {index}",xlabel="Node",ylabel="E − HCN / (kcal/mol)")
    bx.legend()
    return fig

explore(panel,step=widgets.IntSlider(min=0,max=len(coarse)-1,value=0,description="Update",continuous_update=False),
        index=widgets.IntSlider(min=0,max=8,value=3,description="Node",continuous_update=False))
```

![Selected structure from the nine-node string with the current and final energy profiles.](../../figures/19-string-and-geodesics-3.png)

## 10 · Worked investigation · why did refinement help so much?

Compare the closest sampled structure to the known saddle using all three bond lengths. The refined mesh happens to place a node near the crest. The gain in peak energy accuracy can be far larger than the gain in normal force accuracy.

```python
reference = np.array([1.154957,1.453645,1.168988])
for run in [coarse,fine]:
    X,e,g,move,err = run[-1]
    rms = np.sqrt(np.mean((distances(X)-reference)**2,axis=1))
    i = np.argmin(rms)
    print(len(X),"nodes, nearest label",i/(len(X)-1),"distance RMS / Å",rms[i],
          "energy difference / kcal mol^-1",(e[i]-Ets)*kcal)
```

```text
9 nodes, nearest label 0.375 distance RMS / Å 0.09952071751712908 energy difference / kcal mol^-1 -3.712724777470691
17 nodes, nearest label 0.4375 distance RMS / Å 0.0032805407878525976 energy difference / kcal mol^-1 -0.0036522132085571243
```

To turn the best node into a candidate transition structure, pass `xyz(X[i])` to `prfo` from 16, recompute the Hessian and repeat the branch test from 17. A small energy difference alone cannot certify the index. On an unfamiliar reaction, try several initial paths and check atom correspondence before interpreting the lowest barrier. An alternative channel can remain invisible to every refinement of the same initial curve.

## Reading and source map

- [Zhu, Thompson and Martínez (2019)](https://doi.org/10.1063/1.5090303) develop geodesic interpolation. Compare their [reference implementation](https://github.com/virtualzx-nad/geodesic-interpolate) with our regularized all-pair feature map, explicit block Jacobian and chord objective.
- [E, Ren and Vanden-Eijnden (2007)](https://doi.org/10.1063/1.2720838) describe the simplified string method. Compare its redistribution step with the parallel spring force in Chapter 18.
- [PySCF RHF gradients](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/grad/rhf.py) supply the electronic forces after initialization. [Ishida, Morokuma and Komornicki (1977)](https://doi.org/10.1063/1.434152) provide the reaction-path context.

---

[Nudged elastic bands and climbing images](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/transition-states/18-nudged-elastic-band.md)
[Continue to Chapter 20](../modern-methods/20-hessian-products.md)
