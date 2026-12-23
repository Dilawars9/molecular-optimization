# 17 · Following the intrinsic reaction coordinate

[← 16](../transition-states/16-rational-function.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 18](../transition-states/18-nudged-elastic-band.md)  |  Helpful first [15](../transition-states/15-mode-following.md) · [16](../transition-states/16-rational-function.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/17-intrinsic-reaction-coordinate.ipynb) · [Notebook](../../notebooks/17-intrinsic-reaction-coordinate.ipynb)

**Where does hydrogen actually go when it leaves the HCN ⇌ HNC saddle?** An imaginary mode specifies a tangent at one point. Here we integrate the mass-weighted downhill field on both sides, repeat at finer resolution and compare with two independently optimized linear molecules.

This is a CPU experiment with many RHF/6-31G(d) gradients. Allow several minutes for each resolution. Each run uses its own electronic calculations. The only structure imported from Chapter 16 is printed explicitly below.

## 1 · Choose the metric before defining downhill

Let $x$ contain nine Cartesian components ordered H, C, N and let $M$ repeat each isotope mass three times in u. To find the fastest local decrease per unit mass-weighted distance minimize $g_x^T v$ subject to $v^TMv=1$. The Lagrange equation $g_x+\lambda Mv=0$ gives

```math
v=-\frac{M^{-1}g_x}{\sqrt{g_x^TM^{-1}g_x}},\qquad
y=M^{1/2}x,\qquad g_y=M^{-1/2}g_x .
```

With $s$ increasing away from the saddle on each branch,

```math
\frac{dy}{ds}=-\frac{g_y}{\lVert g_y\rVert},\qquad
\frac{dE}{ds}=g_y^T\frac{dy}{ds}=-\lVert g_y\rVert.
```

The normalization sets unit speed. The curve is an intrinsic reaction coordinate (IRC) in the continuous limit. A nuclear trajectory would need momenta and equations of motion. Arc length does not tell us the time of flight.

Center the initial molecule at its center of mass. Translational invariance gives zero summed Cartesian gradient, so the field preserves this center in exact arithmetic. Rotational invariance similarly makes the field perpendicular to infinitesimal rigid rotations in the mass metric. Do not realign each integration step by eye.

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

mass = np.array([1.007825,12.,14.003074])  # H, C, N in u
root = np.sqrt(np.repeat(mass,3))
def pack(x):
    return root*(x-np.average(x,axis=0,weights=mass)).ravel()

def unpack(y):
    return (y/root).reshape(3,3)

def lengths(y):
    h,c,n = unpack(y)*BOHR
    return np.array([np.linalg.norm(h-c),np.linalg.norm(h-n),np.linalg.norm(c-n)])

@lru_cache(maxsize=4096)
def point(key):
    mf = electronic(unpack(np.array(key)))
    return mf.e_tot,mf.nuc_grad_method().kernel().ravel()/root

def fg(y):
    return point(tuple(y))
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
```

## 2 · Launch from a singular point

At a saddle, dividing by the norm of the residual gradient would amplify electronic and rounding noise. Use the mass-weighted Hessian instead. If $K u=d u$ with $d<0$ and unit $u$,

```math
g_y(y_s+\delta u)=\delta d u+O(\delta^2),\qquad
E(y_s+\delta u)-E_s=\tfrac12 d\delta^2+O(\delta^3).
```

Thus the normalized downhill field points approximately along $+u$ on the positive side and $-u$ on the negative side. Both seeds must lower the energy. Fix the arbitrary phase by requiring an increase in HC length on the positive branch. We check the rounded saddle in bohr before using it.

```python
x0 = np.array([[.773802257,2.13490045,0.],[.091841318,.06162746,0.],
               [2.29019905,-.155623693,0.]])
mf = electronic(x0)
g,H = derivatives(mf)
d,V = modes(x0,H,mass)
assert np.max(abs(g))<1e-6 and d[0]<0<d[1]
y0,E0,u = pack(x0),mf.e_tot,V[:,0]
if lengths(y0+.01*u)[0] < lengths(y0)[0]:
    u = -u
print("TS lengths Å",lengths(y0),"cm^-1",spectrum(d).round(1))

for sign in [-1,1]:
    seed = y0+sign*.025*u
    print(sign,"ΔE (Eh)",fg(seed)[0]-E0,"quadratic",.5*d[0]*.025**2,
          "distances",lengths(seed))
    assert fg(seed)[0]<E0
```

```text
TS lengths Å [1.1549566 1.4536451 1.1689876] cm^-1 [-1226.9  2239.1  2858.2]
-1 ΔE (Eh) -1.7826412772592448e-05 quadratic -1.7801973201070957e-05 distances [1.152513  1.4630716 1.1686707]
```

```text
1 ΔE (Eh) -1.776776147721648e-05 quadratic -1.7801973201070957e-05 distances [1.157535  1.4442665 1.1693072]
```

## 3 · Build independent endpoint tests

A nearly straight H–C–N and a nearly straight C–N–H can have similar CN distances. Use all three pair distances. At a linear trial structure set C at the origin and N at $D$ on the horizontal axis. For HCN put H at $-r$. For HNC put H at $D+r$. In a fixed atom order the coordinate map is $x=J(r,D)^T$, with the notation here meaning the matrix $J$ acting on a column of lengths.

```math
g_{\rm red}=J^Tg_x,\quad H_{\rm red}=J^TH_xJ,\quad
H_{\rm red}\Delta q=-g_{\rm red}.
```

The second derivative of this linear map vanishes. The solve optimizes two bond lengths under imposed linearity. A full Cartesian gradient and a positive spectrum including both bends then test whether releasing linearity introduces an instability. Because one rotation vanishes there are four vibrational modes. These optimizations supply checks only. They exert no force on our IRC.

```python
def minimum(side):
    # 9 by 2 derivative of Cartesian coordinates w.r.t. terminal and CN lengths
    J = np.zeros((9,2))
    J[0] = [-1,0] if side=="HCN" else [1,1]
    J[6,1] = 1.
    r = np.array([1.06,1.15] if side=="HCN" else [1.,1.17])/BOHR
    for i in range(10):
        x = (J@r).reshape(3,3)
        mf = electronic(x)
        g,H = derivatives(mf)
        if np.max(abs(g)) < 2e-6:
            d,_ = modes(x,H,mass)
            assert len(d)==4 and min(d)>0
            print(side,"lengths Å",lengths(pack(x)),"cm^-1",spectrum(d).round(1))
            return pack(x),mf.e_tot
        r -= np.linalg.solve(J.T@H@J,J.T@g)
    raise RuntimeError("Endpoint Newton iteration failed")

a,Ea = minimum("HCN")
b,Eb = minimum("HNC")

print("Electronic energies / hartree",Ea,E0,Eb)
print("HCN → HNC, reverse, reaction / kcal mol^-1",np.array([E0-Ea,E0-Eb,Eb-Ea])*kcal)
assert E0>Eb>Ea
```

```text
HCN lengths Å [1.0586082 2.1911308 1.1325226] cm^-1 [ 887.8  887.8 2437.  3677.7]
```

```text
HNC lengths Å [2.1387766 0.984518  1.1542586] cm^-1 [ 533.   533.  2309.2 4091.3]
Electronic energies / hartree -92.87453891455294 -92.79141897408127 -92.85446845575089
HCN → HNC, reverse, reaction / kcal mol^-1 [52.1585501 39.5641471 12.594403 ]
```

## 4 · From the differential equation to an integrator

Write $F=-g_y/\lVert g_y\rVert$. A second-order Taylor step contains the derivative of the field,

```math
y(s+h)=y+h F(y)+\tfrac12 h^2 F'(y)F(y)+O(h^3).
```

Evaluate the field at a predicted midpoint. Expanding $F(y+h F(y)/2)$ supplies the missing derivative term. The explicit midpoint update is

```math
y_m=y+\tfrac h2F(y),\qquad y_{\rm trial}=y+h F(y_m).
```

It costs two field evaluations, plus checking the trial energy. The cache reuses an accepted trial's gradient at the next step. The formal order applies on smooth segments away from stationary points. Near an endpoint a fixed normalized step can jump across a minimum. Halve the trial length until the energy drops, and stop once the mass-weighted gradient norm is below 0.0002 hartree per bohr per square root of u. This criterion leaves an endpoint tolerance. We will measure the remaining structural error explicitly.

Reverse the negative branch and remove the duplicate saddle before accumulating chord lengths. A negative signed coordinate now denotes the HCN side, so the left half of the plotted energy rises as the signed abscissa increases.

```python
def field(y):
    e,g = fg(y)
    return -g/np.linalg.norm(g)

def branch(sign,h):
    y = y0+sign*h*u/2
    assert fg(y)[0] < E0
    history = [y0,y]
    for step in range(340):
        e,g = fg(y)
        if np.linalg.norm(g)<2e-4:
            return np.array(history)
        dt = h
        for _ in range(14):
            mid = y + dt*field(y)/2
            trial = y + dt*field(mid)
            if fg(trial)[0] < e:
                break
            dt /= 2
        else:
            raise RuntimeError("No descent. Inspect the last forces.")
        y = trial
        history.append(y)
    raise RuntimeError("Path too long")

def trace(h):
    left,right = branch(-1,h),branch(1,h)
    Y = np.vstack([left[::-1],right[1:]])
    s = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(Y,axis=0),axis=1))]
    return Y,s-s[len(left)-1]
```

## 5 · Run both branches at two resolutions

The first seed is half the requested maximum step. Reducing the integration step also reduces the seed error. Count gradient evaluations separately from accepted points. Failed trials and midpoint evaluations account for much of the difference. The cache keys are exact coordinate tuples. Avoid rounding them into artificial flat regions.

```python
def audit(h):
    before = point.cache_info().misses
    Y,s = trace(h)
    E = np.array([fg(y)[0] for y in Y])
    L = np.array([lengths(y) for y in Y])
    k = np.argmin(abs(s))
    assert np.all(np.diff(E[:k+1])>0) and np.all(np.diff(E[k:])<0)
    print("Step cap",h,"saved points",len(s),"new gradients",point.cache_info().misses-before)
    for i,ref,e in [(0,a,Ea),(-1,b,Eb)]:
        error = L[i]-lengths(ref)
        print("s",round(s[i],5),"distance errors Å",error,
              "excess kcal/mol",round((E[i]-e)*kcal,7))
        assert max(abs(error))<.004 and abs(E[i]-e)<1e-5
    return Y,s,E,L

coarse = audit(.10)
```

```text
Step cap 0.1 saved points 148 new gradients 877
s -3.24531 distance errors Å [ 0.0000049  0.000002  -0.0000007] excess kcal/mol 0.0002168
s 4.31719 distance errors Å [ 0.0000232  0.0000478 -0.0000026] excess kcal/mol 0.0007469
```

The next cell repeats the numerical investigation with a maximum step of 0.05. The two trajectories need not land at the same arc lengths even where no steps are rejected.

```python
Y,s,E,L = audit(.05)
print("Maximum center of mass drift / bohr",
      max(np.linalg.norm(np.average(unpack(y),axis=0,weights=mass)) for y in Y))
```

```text
Step cap 0.05 saved points 217 new gradients 978
s -3.22969 distance errors Å [ 0.0001086  0.0000908 -0.0000162] excess kcal/mol 0.000169
s 4.29609 distance errors Å [ 0.0000531  0.0000627 -0.0000062] excess kcal/mol 0.0001178
Maximum center of mass drift / bohr 6.258580172965826e-14
```

## 6 · A refinement check over the shared path

Map both trajectories to the same signed arc grid by linear interpolation. Compare **invariant distances**, which ignore the arbitrary orientation of each molecule. Exclude the final short segment near each minimum where the termination criteria differ. Two resolutions give a sensitivity estimate. Demonstrating a convergence order would require more refinements and control of seed and interpolation errors.

```python
_,sc,Ec,Lc = coarse
grid = np.linspace(max(s[0],sc[0])+.05,min(s[-1],sc[-1])-.05,251)
def resample(t,Z):
    return np.stack([np.interp(grid,t,z) for z in Z.T],axis=1)

error = abs(resample(sc,Lc)-resample(s,L))
print("Largest HC, HN, CN changes / Å",error.max(axis=0))
fig,(ax,bx) = plt.subplots(1,2,figsize=(10.4,3.8),layout="constrained")
for i,(label,col) in enumerate(zip(["HC","HN","CN"],[rust,sea,ink])):
    ax.plot(s,L[:,i],color=col,label=label)
    bx.plot(grid,error[:,i]*1000,color=col,label=label)
for axis in [ax,bx]:
    axis.axvline(0,color=ink,ls=":",lw=1)
    axis.set_xlabel("Signed s / (bohr √u)")
ax.set(title="Hydrogen changes partners",ylabel="Distance / Å")
ax.legend(ncol=3)
bx.set(title="Step cap 0.10 versus 0.05",ylabel="Absolute difference / mÅ")
show(fig)
```

```text
Largest HC, HN, CN changes / Å [0.0278695 0.031184  0.0039627]
```

![HC and HN lengths along the refined path beside distance differences under step halving.](../../figures/17-intrinsic-reaction-coordinate-1.png)

**What survives refinement?** In the saved traces the largest HN discrepancy is about 0.031 Å even though the final pair distances agree closely with the optimized molecules. The energy test rejects uphill steps but can still accept a sideways deviation. Near a linear endpoint the change in an outer distance is quadratic in a small bend, so pair distances can look converged while the angle still relaxes. Use a tighter step cap and compare bending angles before extracting detailed near-endpoint curvature.

## 7 · Inspect a structure anywhere on the path

Move from the saddle toward either end. The geometry panel reorients each frame for viewing. The calculation retained the original mass-weighted coordinates. The horizontal axis uses accumulated length, so the marker can slow near the ends as rejected trials shorten the step.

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

def panel(index):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    draw(ax,unpack(Y[index]))
    ax.set_title(f"HC {L[index,0]:.3f} Å    ·    HN {L[index,1]:.3f} Å")
    bx.plot(s,(E-Ea)*kcal,color=sea)
    bx.scatter(s[index],(E[index]-Ea)*kcal,s=85,color=rust,zorder=4)
    bx.set(title=f"Point {index}   ·   s = {s[index]:+.3f}",xlabel="Signed s / (bohr √u)",
           ylabel="E − HCN / (kcal/mol)")
    bx.text(.03,.12,"HCN",transform=bx.transAxes)
    bx.text(.88,.36,"HNC",transform=bx.transAxes)
    return fig

explore(panel,index=widgets.IntSlider(min=0,max=len(s)-1,value=int(np.argmin(abs(s))),
                                      description="Point",continuous_update=False))
```

![HCN migration structure and the matching energy along both IRC branches.](../../figures/17-intrinsic-reaction-coordinate-2.png)

## 8 · Worked investigation · is the barrier where the bonds are equal?

Find the zero of the difference in pair lengths by interpolating between successive samples. At the saddle the energy derivative vanishes. At equal distances a geometric function vanishes. There is no symmetry exchanging C and N to enforce coincidence.

```python
delta = L[:,0]-L[:,1]
i = np.flatnonzero(delta[:-1]*delta[1:]<=0)[0]
weight = -delta[i]/(delta[i+1]-delta[i])
crossing = s[i]+weight*(s[i+1]-s[i])
print("Equal lengths at s ≈",crossing)
print("At the saddle HC minus HN / Å",delta[np.argmax(E)])
print("Energy below saddle at equal lengths / kcal mol^-1",(E0-np.interp(crossing,s,E))*kcal)
assert crossing>0 and abs(s[np.argmax(E)])<1e-9
```

```text
Equal lengths at s ≈ 0.5898706594197829
At the saddle HC minus HN / Å -0.2986885030549251
Energy below saddle at equal lengths / kcal mol^-1 5.25066109149297
```

## 9 · Interpret the barriers

The forward and reverse electronic barriers differ by the product minus reactant energy. Both refer to independently optimized minima and the recertified saddle. Path sampling tests **connectivity**. Even a coarsely sampled curve containing the exact saddle will print an accurate maximum for this model. The distance comparison above probes a different source of error.

As a further experiment replace the hydrogen mass by 2.014102 u and rerun from the mass definition. The electronic energies at fixed geometries and the equilibrium bond lengths should persist. The metric, normal modes, seed direction and arc lengths can change. The model omits nuclear dynamics, zero-point corrections and electron correlation beyond RHF.

## Reading and source map

- [Fukui, The path of chemical reactions (1981)](https://doi.org/10.1021/ar00072a001) explains the IRC. [Ishida, Morokuma and Komornicki (1977)](https://doi.org/10.1063/1.434152) give an early ab initio HNC to HCN example.
- [Gonzalez and Schlegel (1989)](https://doi.org/10.1063/1.456010) develop a constrained reaction-path algorithm. Compare its treatment of curvature with this explicit midpoint integrator.
- Follow [PySCF nuclear gradients](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/grad/rhf.py) into the mass transformation in `point`. [NIST isotope data](https://physics.nist.gov/PhysRefData/Compositions/index.html) give the mass conventions.

---

[Partitioned rational function optimization](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/transition-states/16-rational-function.md) · [Nudged elastic bands and climbing images](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/transition-states/18-nudged-elastic-band.md)