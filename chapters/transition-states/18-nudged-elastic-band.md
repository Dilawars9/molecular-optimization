# 18 · Nudged elastic bands and climbing images

[← 17](../transition-states/17-intrinsic-reaction-coordinate.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 19](../transition-states/19-string-and-geodesics.md)  |  Helpful first [15](../transition-states/15-mode-following.md) · [17](../transition-states/17-intrinsic-reaction-coordinate.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/18-nudged-elastic-band.ipynb) · [Notebook](../../notebooks/18-nudged-elastic-band.ipynb)

**Can two minima reveal the saddle without supplying its geometry?** Build a band of nine molecular structures between hydrogen cyanide and hydrogen isocyanide. First relax with nudged elastic band (NEB) forces. Then let one image climb. We can test both answers against the independent rational-function search in Chapter 16.

This is a double-ended calculation. The HCN and HNC bond lengths come from Chapter 17. We supply an initial sense of bending. No saddle coordinates, Hessians or IRC frames enter the band solver.

## 1 · Specify the space in which the band lives

Keep atom order H, C, N fixed. If both endpoints are linear on the horizontal axis, interpolating Cartesian positions sends H through the heavy atoms. A collinear band would also have exactly zero transverse force by symmetry. Give the interior H positions a smooth arc.

For this triatomic fix the CN midpoint, point CN along the horizontal axis and place H in the plane. Use coordinates $q=(\gamma D,X,Y)$ measured in bohr,

```math
x_H=(X,Y,0),\qquad x_C=(-D/2,0,0),\qquad x_N=(D/2,0,0).
```

The chart covers bent triatomic shapes up to rigid motion and reflection. Near a linear endpoint it selects one bending plane. Write $x=Jq$ in flattened form. The entries of $J$ for the two heavy atoms are $\mp 1/(2\gamma)$. By the chain rule,

```math
g_q=J^T g_x,\qquad \lVert dq\rVert^2=\gamma^2 dD^2+dX^2+dY^2 .
```

We choose $\gamma=2.5$ to scale down the stiff CN stretch in the numerical update. A unit gradient step in the scaled stretch produces a physical change proportional to $1/\gamma^2$. This defines the path metric too. Compare stationary structures with the mass-weighted IRC. Intermediate points need not coincide.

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

start = bow(9)
line = np.linspace(A,B,9)
for name,X in [("straight",line),("bowed",start)]:
    print(name,"minimum HC, HN, CN / Å",distances(X).min(axis=0))
assert distances(start).min()>.85
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
straight minimum HC, HN, CN / Å [0.1404111 0.1906058 1.1325226]
bowed minimum HC, HN, CN / Å [1.0511246 0.984518  1.1325226]
```

## 2 · Verify the electronic interface before nudging

A band of $n$ images is an $n$ by 3 array. PySCF supplies RHF/6-31G(d) energies and Cartesian gradients. Each image is a complete molecule. There are no electronic interactions between images. Endpoints are fixed and cached.

Test the chart derivative along a direction that changes all three coordinates. A factor-of-two error in splitting CN motion between C and N would be hard to see in a plot. This difference test catches it.

```python
e0,g0 = band(start)
p = np.array([1.,2.,-1.])/np.sqrt(6)
h = 1e-4
q = start[4]
fd = (evaluate(tuple(q+h*p))[0]-evaluate(tuple(q-h*p))[0])/(2*h)
print("Directional derivative",g0[4]@p,"central difference",fd)
assert abs(fd-g0[4]@p)<2e-6 and np.max(abs(g0[[0,-1]]))<2e-6
```

```text
Directional derivative -0.04653264118326029 central difference -0.04653264539911106
```

## 3 · Split the true force and the spring force

Let $\tau_i$ be a unit tangent from reactant to product and let $P_i=\tau_i\tau_i^T$. A minimum energy path has no force normal to the curve. Moving along the curve changes the sampling density. An ordinary spring energy on straight segments of lengths $L_i=\lVert q_{i+1}-q_i\rVert$ produces a force $k(q_{i+1}-2q_i+q_{i-1})$. At a bend its normal component pulls the path inward. Suppress that component and use the difference in successive lengths to redistribute images.

```math
F_i^{\rm NEB}=-(I-P_i)g_i+k(L_i-L_{i-1})\tau_i .
```

If the segment ahead is longer the spring moves the image forward. If all lengths are equal the spring vanishes. The true parallel force is absent, so a large energy slope along a converged band is permissible. We take $k=0.16$ hartree per squared bohr in this metric.

## 4 · Estimate a tangent without cutting across a sharp maximum

Define $v^+=q_{i+1}-q_i$, $v^-=q_i-q_{i-1}$ and $\Delta_\pm=E_{i\pm1}-E_i$. On a monotone segment choose the vector on the higher-energy side, keeping both vectors oriented along the path. At an extremum write $a=\max(|\Delta_+|,|\Delta_-|)$ and $b=\min(|\Delta_+|,|\Delta_-|)$. When the forward neighbor is higher use $a v^++b v^-$. Otherwise interchange the weights. Normalize last. A flat triple uses the sum. Coincident images or exact reversals require repairing the band.

For the climbing image remove the spring and reverse the parallel part of the true force,

```math
F_i^{\rm CI}=-(I-P_i)g_i+P_i g_i=-g_i+2(g_i^T\tau_i)\tau_i .
```

This is a reflection of the force. It preserves the gradient norm, so a converged climbing image must be stationary in the chart. The reflection alone does not establish saddle order.

```python
def tangent(X,e,i):
    f,b = X[i+1]-X[i],X[i]-X[i-1]
    dm,dp = e[i-1]-e[i],e[i+1]-e[i]
    if dp>0>dm:
        v = f
    elif dp<0<dm:
        v = b
    else:
        lo,hi = sorted([abs(dp),abs(dm)])
        if hi == 0:
            v = f+b
        else:
            v = hi*f+lo*b if dp>dm else lo*f+hi*b
    return v/np.linalg.norm(v)

def forces(X,e,g,climb=None,k=.16):
    L = spacing(X)
    F = np.zeros_like(X)
    for i in range(1,len(X)-1):
        t = tangent(X,e,i)
        parallel = g[i]@t
        F[i] = -g[i]+(parallel+k*(L[i]-L[i-1]))*t
        if i == climb:
            F[i] = -g[i]+2*parallel*t
    return F

i = 3
t = tangent(start,e0,i)
F = forces(start,e0,g0)
C = forces(start,e0,g0,i)
L = spacing(start)
print("parallel NEB force",F[i]@t,"parallel climbing force",C[i]@t)
assert np.isclose(F[i]@t,.16*(L[i]-L[i-1]))
assert np.allclose(C[i]@t,g0[i]@t) and np.isclose(np.linalg.norm(C[i]),np.linalg.norm(g0[i]))
assert np.allclose(F[i]-t*(F[i]@t),-g0[i]+t*(g0[i]@t))
```

```text
parallel NEB force 0.010123943863884564 parallel climbing force 0.02514893893912831
```

## 5 · Solve a coupled force equation from scratch

Nudging and the energy-dependent tangent give no guarantee that the full vector is the gradient of a scalar. Solve $r=-F=0$ on the 21 free components. Use a dense inverse Jacobian approximation $D$ initialized to twice the identity in atomic units. After taking an actual capped displacement $s$, measure $y=r_{\rm new}-r_{\rm old}$. Enforce $D_{\rm new}y=s$ by the smallest Frobenius-norm change to $D$.

For each row the required change has a fixed dot product with $y$. Its shortest solution is parallel to $y$. Stacking all rows gives Broyden's second update,

```math
D_{\rm new}=D+\frac{(s-Dy)y^T}{y^Ty},\qquad s_{\rm trial}=-D_{\rm new}r_{\rm new}.
```

Skip an unresolved denominator. Rescale the whole proposed move so no component exceeds 0.17 bohr. Restart the approximation when the force law changes. This local solver can fail if the tangent switches abruptly. Inspect the geometry and force histories before increasing the iteration limit.

```python
def relax(X,tol,climb=None):
    X = X.copy()
    D = 2*np.eye(X[1:-1].size)
    log = []
    for it in range(65):
        e,g = band(X)
        F = forces(X,e,g,climb)
        err = np.linalg.norm(F,axis=1).max()
        log.append((X.copy(),e,g,F,err))
        if err < tol:
            return log
        r = -F[1:-1].ravel()
        if it:
            y = r-old
            if y@y > 1e-18:
                D += np.outer(s-D@y,y)/(y@y)
        s = -D@r
        s /= max(1.,np.max(np.abs(s))/.17)
        X[1:-1] += s.reshape(-1,3)
        old = r
    raise RuntimeError(("Check band",err))

start = bow(9)
plain = relax(start,5e-4)
peak = 1+np.argmax(plain[-1][1][1:-1])
climbing = relax(plain[-1][0],2e-5,peak)

print("Fixed climbing index",peak," |  unique electronic gradients",evaluate.cache_info().misses)
for name,log in [("ordinary",plain),("climbing",climbing)]:
    X,e,g,F,err = log[-1]
    m = np.argmax(e)
    assert np.allclose(X[[0,-1]],[A,B])
    print(name,len(log)-1,"moves, max residual",err)
    print("highest image",m,"barrier kcal/mol",(e[m]-e[0])*kcal,
          "difference from RFO",(e[m]-Ets)*kcal)
    print("true gradient norm",np.linalg.norm(g[m]),"spacing",spacing(X).round(4))
assert np.argmax(e)==peak
```

```text
Fixed climbing index 3  |  unique electronic gradients 165
ordinary 8 moves, max residual 0.0002820480778685873
highest image 3 barrier kcal/mol 48.686190131067434 difference from RFO -3.4723599986759925
true gradient norm 0.022190688265178404 spacing [1.0376 1.0371 1.036  1.0344 1.0329 1.0312 1.0296 1.0288]
climbing 14 moves, max residual 1.9614340539150578e-05
highest image 3 barrier kcal/mol 52.1585505218792 difference from RFO 3.921357690109325e-07
true gradient norm 1.9614340539150578e-05 spacing [1.1932 1.1932 1.1932 0.9368 0.9368 0.9368 0.9367 0.9367]
```

## 6 · Why the highest ordinary image is too low

On the ordinary band the residual is already small. The true gradient still has a tangential component at its highest image. Near a saddle with tangential curvature $d<0$, missing the maximum by distance $\delta$ costs approximately $|d|\delta^2/2$ in energy. Climbing removes this particular sampling error. Notice how the spacing becomes nearly constant on **each side** of the climbing image. Its own spring equation has disappeared.

```python
fig,(ax,bx) = plt.subplots(1,2,figsize=(10.5,3.8),layout="constrained")
for name,run,col in [("NEB",plain,sea),("Climbing",climbing,rust)]:
    X,e,g,F,err = run[-1]
    arcs = np.r_[0,np.cumsum(spacing(X))]
    ax.plot(arcs/arcs[-1],(e-e[0])*kcal,"o-",color=col,label=name)
    bx.semilogy([row[-1] for row in run],"o-",color=col,ms=4,label=name)
ax.axhline((Ets-e[0])*kcal,color=ink,ls="--",lw=1,label="RFO saddle")
ax.set(title="Same endpoints, different peaks",xlabel="Fraction of band length",ylabel="E − HCN / (kcal/mol)")
ax.legend(fontsize=8)
bx.set(title="Two independent solver histories",xlabel="Update within stage",ylabel="Max force / (hartree per bohr)")
bx.legend()
show(fig)
```

![Ordinary and climbing image energy profiles and their force residual histories.](../../figures/18-nudged-elastic-band-1.png)

## 7 · Audit the candidate outside the chart

Unfreeze the Cartesian description for a fresh nine-component gradient and projected frequency calculation. Agreement with Chapter 16 is a cross-check. Neither the reference energy nor any eigenvector was used to position the climbing image. Test the full gradient because the scale factor reduces the numerical CN gradient. The independent IRC in 17 supplies the connectivity check.

```python
X,e,g,F,err = climbing[-1]
x = xyz(X[peak])
mf = electronic(x)
gc,H = derivatives(mf)
d,V = modes(x,H,np.array([1.007825,12.,14.003074]))
print("Full max |g|",np.max(abs(gc)),"signed cm^-1",spectrum(d).round(1))
print("HC HN CN in Å",distances(X)[peak])
assert np.max(abs(gc)) < 1e-4 and d[0]<0<d[1]
assert abs(mf.e_tot-Ets)*kcal<.001
assert np.allclose(distances(X)[peak],[1.154957,1.453645,1.168988],atol=.001)
```

```text
Full max |g| 4.554770349152193e-05 signed cm^-1 [-1227.   2239.3  2858.4]
HC HN CN in Å [1.1549318 1.4536625 1.1689676]
```

## 8 · Inspect a molecular image

Select image 3 and switch stages. Compare its changing C–H and N–H distances. Then move to image 4. The lines connect samples to guide the eye. They do not represent electronic calculations between images.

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

def panel(stage,index):
    X,e,g,F,err = {"Initial":plain[0],"NEB":plain[-1],"Climbing":climbing[-1]}[stage]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    draw(ax,xyz(X[index]))
    hc,hn,_ = distances(X)[index]
    ax.set_title(f"HC {hc:.3f} Å    ·    HN {hn:.3f} Å")
    profile = (e-e[0])*kcal
    bx.plot(profile,"o-",color=sea)
    bx.scatter(index,profile[index],color=rust,s=100,zorder=5)
    bx.set(title=f"{stage}   ·   image {index}",xlabel="Image number",ylabel="E − HCN / (kcal/mol)")
    return fig

explore(panel,stage=widgets.ToggleButtons(options=["Initial","NEB","Climbing"],value="Climbing"),
        index=widgets.IntSlider(min=0,max=8,value=int(peak),description="Image",continuous_update=False))
```

![Selectable HCN band image beside its energy profile for three stages.](../../figures/18-nudged-elastic-band-2.png)

## 9 · Worked investigation · how much force was hidden?

Decompose the true gradient at the highest sample. Ordinary NEB can converge even when the parallel term is orders of magnitude larger than the perpendicular one. With climbing, both must fall. Endpoints require their own checks because the code sets their band force to zero by construction.

```python
for run in [plain,climbing]:
    X,e,g,F,err = run[-1]
    i = np.argmax(e)
    tau = tangent(X,e,i)
    along = g[i]@tau
    across = np.linalg.norm(g[i]-along*tau)
    print("Parallel",along,"normal magnitude",across,"band force",np.linalg.norm(F[i]))
```

```text
Parallel 0.022190595298492877 normal magnitude 6.423379820901384e-05 band force 0.0002617404082364384
Parallel 4.434170697122865e-06 normal magnitude 1.9106556074147496e-05 band force 1.9614340539150578e-05
```

For a second investigation increase the number of images to 17 in the solver cell and adjust the slider maximum. Record the position of the highest ordinary image before choosing a climbing image. A different discretization may land closer to the saddle by chance. A single band also cannot rule out alternative reaction channels.

## Reading and source map

- [Henkelman and Jónsson (2000)](https://doi.org/10.1063/1.1323224) derive the improved tangent. [Henkelman, Uberuaga and Jónsson (2000)](https://doi.org/10.1063/1.1329672) introduce the climbing image.
- [Broyden (1965)](https://doi.org/10.1090/S0025-5718-1965-0198670-6) treats nonlinear systems. Compare the direct and inverse secant conditions with Chapter 07.
- Inspect [PySCF gradient assembly](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/grad/rhf.py) and [ASE's NEB implementation](https://gitlab.com/ase/ase/-/blob/master/ase/mep/neb.py). Compare the tangent, spring and image selection rules.

---

[Following the intrinsic reaction coordinate](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/transition-states/17-intrinsic-reaction-coordinate.md) · [String methods and geodesic interpolation](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/transition-states/19-string-and-geodesics.md)