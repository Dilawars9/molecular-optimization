# 21 · Gaussian processes with energies and gradients

[← 20](../modern-methods/20-hessian-products.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 22](../modern-methods/22-learned-preconditioning.md)  |  Helpful first [03](../foundations/03-derivatives.md) · [08](../classical-optimization/08-trust-regions.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/21-gaussian-processes.ipynb) · [Notebook](../../notebooks/21-gaussian-processes.ipynb)

**Can an optimizer learn the shape of the energy surface during a single run?** Fit a Gaussian process (GP) to electronic energies and gradients. We will inspect the data matrix, differentiate both kernel arguments, make a molecular prediction and decide whether to trust it. No ML package is needed.

## 1 · Restore the common water experiment

Use RHF/6-31G and the same starting point as Chapter 07. Fix oxygen at the origin and place the two hydrogens symmetrically in the horizontal and vertical directions. With Cartesian coordinates $x=Pq$, the two columns of $P$ are orthonormal. Consequently $g_q=P^Tg_x$ and $\lVert dx\rVert=\lVert dq\rVert$. This chart describes equal OH distances and one bend. It excludes asymmetric stretching. Energies include nuclear repulsion.

An expensive observation at $q_i$ supplies three numbers. We store the gradient of energy. Negate forces if your engine returns forces.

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

e0,g0 = fg(q0)
print("q / bohr",q0,"geometry",physical(q0))
print("energy / Eh",e0,"gradient / (Eh per bohr)",g0)
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
q / bohr [2.1531088 2.079233 ] geometry (np.float64(1.1199999999999999), np.float64(92.0))
energy / Eh -75.94060570314683 gradient / (Eh per bohr) [0.0790101 0.1141755]
```

## 2 · Build a prior with units

Let $E(q)=m(q)+f(q)$ with a Gaussian random field $f$. Put the center of the quadratic mean at the first observation,

```math
m(q)=E_0+\tfrac12 b\lVert q-q_0\rVert^2,\quad
\nabla m=b(q-q_0),\qquad
k(x,y)=\sigma^2\exp[-(x-y)^T(x-y)/(2\ell^2)].
```

Use $b=0.30$ hartree per squared bohr, $\sigma=0.18$ hartree and $\ell=0.85$ bohr. The mean supplies a gentle restoring force far from observations. These choices encode a scale for this molecule. They have not been inferred from a representative chemical dataset. In particular the energy uncertainty is conditional on a fixed mean and hyperparameters.

## 3 · Differentiate both arguments

Write $a=(x-y)/\ell^2$. The exponential gives $\partial_{x_i} k=-a_i k$ and $\partial_{y_j} k=a_j k$. A second differentiation acts on both factors,

```math
\partial_{x_i}\partial_{y_j}k
= -\frac{\partial a_i}{\partial y_j}k-a_i\partial_{y_j}k
=(\delta_{ij}/\ell^2-a_i a_j)k.
```

Order rows as energy then gradient at $x$, columns as energy then gradient at $y$. The observation block is

```math
B(x,y)=k(x,y)\begin{bmatrix}
1 & a^T\\
-a & I/\ell^2-aa^T
\end{bmatrix}.
```

The off-diagonal blocks have opposite signs. At identical geometries energy and gradient are uncorrelated under this stationary prior, while each gradient component has variance $\sigma^2/\ell^2$. Swapping arguments transposes the block. A sign bug can preserve smooth energy plots while reversing steps.

## 4 · Condition the joint Gaussian

Stack the deviations of observations from the prior in $r$. With $n$ points there are $3n$ entries. Assemble $K_{ij}=B(q_i,q_j)$, $C=K+\Sigma$ and $B_q$ by concatenating test-to-training blocks horizontally. Subtract the linear predictor $B_q C^{-1}r$ from the random test vector. Its covariance with $r$ is zero. Joint Gaussianity then makes that residual independent of the observations, giving

```math
\mu(q)=\begin{bmatrix}m(q)\\\nabla m(q)\end{bmatrix}+B_q C^{-1}r,
\qquad
V(q)=B(q,q)-B_q C^{-1}B_q^T.
```

Factor $C=LL^T$ once. Solve twice for the weights and solve $Lz=B_q[0,:]^T$ for the energy variance reduction $z^Tz$. No explicit inverse is needed. We add a standard deviation of $2\times10^{-6}$ separately in each channel's numerical atomic units. The same number represents different physical units for energy and gradient. Increase it if fitting deliberately noisy derivatives.

```python
def block(x,y,ell=.85,sigma=.18):
    a = (x-y)/ell**2
    k = sigma**2*np.exp(-.5*(x-y)@a)
    B = np.empty((len(x)+1,len(y)+1))
    B[0,0],B[0,1:],B[1:,0] = 1.,a,-a
    B[1:,1:] = np.eye(len(x))/ell**2-np.outer(a,a)
    return k*B

def posterior(data,ell=.85,noise=2e-6):
    X = [rec[0] for rec in data]
    center,e0,_ = data[0]
    def prior(q):
        d = q-center
        return np.r_[e0+.15*(d@d),.3*d]
    K = np.block([[block(x,y,ell) for y in X] for x in X])
    obs = np.concatenate([np.r_[e,g]-prior(q) for q,e,g in data])
    L = np.linalg.cholesky(K+noise**2*np.eye(len(K)))
    alpha = np.linalg.solve(L.T,np.linalg.solve(L,obs))
    def predict(q):
        B = np.hstack([block(q,x,ell) for x in X])
        mean = prior(q)+B@alpha
        z = np.linalg.solve(L,B[0])
        sd = np.sqrt(max(0.,block(q,q,ell)[0,0]-z@z))
        return mean[0],mean[1:],sd
    return predict

x,y = q0,q0+np.array([.12,-.08])
h = 1e-5
assert np.allclose(block(x,y),block(y,x).T)
for j,u in enumerate(np.eye(2)):
    check = (block(x,y+h*u)[:,0]-block(x,y-h*u)[:,0])/(2*h)
    assert np.allclose(check,block(x,y)[:,j+1],atol=1e-9)
print("Off-site covariance\n",block(x,y))
model = posterior([(q0,e0,g0)])
print("One-site reconstruction",model(q0))
assert np.linalg.norm(model(q0)[1]-g0)<1e-7
```

```text
Off-site covariance
 [[ 0.031937  -0.0053044  0.0035363]
 [ 0.0053044  0.0433224  0.0005873]
 [-0.0035363  0.0005873  0.0438118]]
One-site reconstruction (np.float64(-75.94060570314683), array([0.0790101, 0.1141755]), np.float64(2.00000042968502e-06))
```

## 5 · Separate approximate steps from electronic decisions

At each accepted point minimize the current GP mean approximately. Take up to 35 inexpensive gradient steps of unit numerical length factor and project proposals back into a ball centered on the accepted point. Projection rescales only vectors longer than the radius. After this inner loop request one electronic solution.

```math
\rho=\frac{E(q)-E(z)}{\mu_E(q)-\mu_E(z)} .
```

Accept when $\rho>0.1$. Shrink the radius below 0.25 agreement and grow it above 0.75. When the surrogate predicts negligible progress, try a capped steepest-descent step with first-order predicted reduction. Retain rejected electronic observations for training. They reveal where the predictor was wrong. Stop using the true gradient and enforce a budget including the initial call. The implementation returns the best accepted point even on budget exhaustion, so callers must inspect the residual.

```python
def gp_search(oracle,start,budget=24,ell=.85,target=1e-5):
    q = start.copy()
    e,g = oracle(q)
    data,trace = [(q,e,g)],[]
    radius = .28
    while len(data)<budget and np.linalg.norm(g)>target:
        model = posterior(data,ell)
        z = q.copy()
        for _ in range(35):
            m,d,_ = model(z)
            u = z-d
            u = q+(u-q)/max(1.,np.linalg.norm(u-q)/radius)
            if np.linalg.norm(u-z)<1e-8:
                break
            z = u
        pred = model(q)[0]-model(z)[0]
        if pred<1e-13:
            z = q-g*min(1.,radius/np.linalg.norm(g))
            pred = g@(q-z)
        ez,gz = oracle(z)
        data.append((z,ez,gz))
        ratio = (e-ez)/pred
        trace.append((q,z,radius,ratio,model(z)[2],np.linalg.norm(g)))
        if ratio<.25:
            radius *= .5
        elif ratio>.75:
            radius = min(.45,1.5*radius)
        if ratio>.1:
            q,e,g = z,ez,gz
    return (q,e,g),data,trace

(q,e,g),data,trace = gp_search(fg,q0)
for k,(center,z,radius,ratio,sd,norm) in enumerate(trace,1):
    print(f"{k}  radius {radius:.3f}  ratio {ratio:7.3f}  predicted σ {sd:.2e}  accepted {ratio>.1}")
print("Electronic calls",len(data),"final",physical(q),"gradient norm",np.linalg.norm(g))
assert np.linalg.norm(g)<tol and abs(physical(q)[0]-.94963)<.0001
```

```text
1  radius 0.280  ratio   1.233  predicted σ 1.33e-02  accepted True
2  radius 0.420  ratio   1.156  predicted σ 1.97e-03  accepted True
3  radius 0.450  ratio   0.586  predicted σ 4.80e-03  accepted True
4  radius 0.450  ratio   1.077  predicted σ 2.58e-05  accepted True
5  radius 0.450  ratio   1.093  predicted σ 1.56e-06  accepted True
6  radius 0.450  ratio   1.005  predicted σ 1.18e-06  accepted True
Electronic calls 7 final (np.float64(0.949631704712867), np.float64(111.5435018007275)) gradient norm 4.401928489713959e-06
```

## 6 · Validate between observations

Draw a one-dimensional cut from the initial point through the solution. New PySCF calculations on the cut are diagnostic only. A point can be near the path in a two-dimensional plot yet lie far from the sampled geometries in kernel distance. Increase the number of observations, then switch the length scale while keeping the same training sequence. The shaded band is two conditional standard deviations. Its coverage on this particular line is an empirical question.

```python
t = np.linspace(-.15,1.35,61)
cut = q0+t[:,None]*(q-q0)
points = np.arange(0,len(t),5)
truth = [fg(cut[i]) for i in points]
u = (q-q0)/np.linalg.norm(q-q0)
def panel(count,scale):
    pred = posterior(data[:count],float(scale))
    m,d,s = map(np.array,zip(*(pred(z) for z in cut)))
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.5,3.7),layout="constrained")
    ax.fill_between(t,1000*(m-e-2*s),1000*(m-e+2*s),color=sea,alpha=.17)
    ax.plot(t,1000*(m-e),color=sea,label="GP mean")
    ax.scatter(t[points],[(en-e)*1000 for en,gr in truth],color=rust,s=20,label="RHF")
    bx.plot(t,d@u,color=sea)
    bx.scatter(t[points],[gr@u for en,gr in truth],color=rust,s=20)
    ax.set(title=f"{count} observations  ·  ℓ = {scale}",ylabel="Relative energy / mEh")
    ax.legend()
    bx.set(title="Slope along the cut",ylabel="Gradient / (Eh per bohr)")
    for a in (ax,bx):
        a.set_xlabel("Fraction of initial-to-final displacement")
    return fig

explore(panel,count=widgets.IntSlider(min=1,max=len(data),value=3,description="Points",continuous_update=False),
        scale=widgets.ToggleButtons(options=["0.35","0.85","1.50"],value="0.85"))
```

![Interactive GP energy uncertainty and directional derivatives along a water relaxation cut.](../../figures/21-gaussian-processes-1.png)

## 7 · Worked investigation · what happens to rejected observations?

Restart at a geometry nearer equilibrium. Look for an electronic energy increase on a proposed step. Its coordinates should occur in the training list even though the next iteration is centered on the old accepted point. Distinguish a reduction in statistical uncertainty from a reduction in physical energy.

```python
last,archive,steps = gp_search(fg,geometry(1.02,113.))
accepted = np.array([True]+[s[3]>.1 for s in steps])
values = np.array([row[1]-last[1] for row in archive])*1000
print("Retained observations",len(archive),"rejections",sum(~accepted))
for i in np.flatnonzero(~accepted):
    if i<len(steps):
        assert np.allclose(steps[i][0],steps[i-1][0])
assert np.all(np.diff(values[accepted])<0)
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
ax.plot(np.flatnonzero(accepted),values[accepted],"o-",color=sea,label="Accepted")
ax.scatter(np.flatnonzero(~accepted),values[~accepted],marker="x",s=75,color=rust,label="Rejected")
ax.set(title="Electronic archive",xlabel="Evaluation index",ylabel="Relative energy / mEh")
ax.set_yscale("symlog",linthresh=1e-5)
ax.legend()
bx.bar(np.arange(1,len(archive)),[s[3] for s in steps],color=[sea if a else rust for a in accepted[1:]])
bx.axhline(.1,color=ink,lw=1)
bx.set(title="Was the prediction useful?",xlabel="Evaluation index",ylabel="Reduction ratio")
show(fig)
```

```text
Retained observations 6 rejections 1
```

![Proposed water energies separate rejected steps from the monotonically decreasing accepted history.](../../figures/21-gaussian-processes-2.png)

## 8 · Cost and sources

With $d$ coordinates, dense conditioning grows cubically in $n(d+1)$. Keep a local subset or update the factorization if this cost overtakes the electronic calculation. The cut and restart are excluded from the first run's cost. Chapter 23 makes the call accounting explicit.

- [Denzel and Kästner (2018)](https://doi.org/10.1063/1.5017103) study GP geometry optimization. Compare their surrogate strategy with this fixed-scale projected inner loop.
- [Schmitz and Christiansen (2018)](https://doi.org/10.1063/1.5009347) consider numerical differentiation. Relate its noise to the diagonal observation term here.
- [PySCF gradient implementation](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/grad/rhf.py) supplies the labels. The GP prior, mixed derivatives, conditioning and acceptance policy are all visible above.

---

[Hessian products and Krylov solvers](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/modern-methods/20-hessian-products.md) · [Learning a potential to precondition optimization](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/modern-methods/22-learned-preconditioning.md)