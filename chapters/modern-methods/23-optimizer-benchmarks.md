# 23 · Benchmarking optimizers and diagnosing failures

[← 22](../modern-methods/22-learned-preconditioning.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 24](../excited-states/24-excited-gradients.md)  |  Helpful first [21](../modern-methods/21-gaussian-processes.md) · [22](../modern-methods/22-learned-preconditioning.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/23-optimizer-benchmarks.ipynb) · [Notebook](../../notebooks/23-optimizer-benchmarks.ipynb)

**Which optimizer should we trust, and what counts as evidence?** Rebuild three drivers and issue 18 independent optimizations under the same electronic contract. We will replay budgets, include failed starts in performance profiles and isolate what changes when training is charged to the method.

## 1 · Fix the experimental unit

One case consists of a symmetric water molecule specified by the common OH length and the HOH angle. We use six deterministic starts, including the example used throughout Chapters 04–08, compressed bonds and stretched bonds outside the training range. Each method gets every start. This is a paired comparison within one electronic model. Six initializations of water cannot establish transfer to six chemical species.

Use RHF/6-31G, oxygen fixed, two orthonormal displacement coordinates $q$, Euclidean residual $\lVert P^T g_x\rVert$ and a cap of 24 paired energy-and-gradient evaluations. Count the initial point, accepted moves, rejected moves and repeated points. One invocation always requests both energy and gradient. This differs from a production Armijo implementation that requests trial energies first.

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

def fgh(q):
    mf = water(q)
    gx = mf.nuc_grad_method().kernel().ravel()
    tensor = mf.Hessian().kernel()
    H = tensor.transpose(0,2,1,3).reshape(9,9)
    B = P.T@H@P
    assert abs(B-B.T).max() < 1e-6
    return mf.e_tot, P.T@gx, (B+B.T)/2

print("Electronic chart",P.shape,"starting geometry",physical(q0))
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
Electronic chart (9, 2) starting geometry (np.float64(1.1199999999999999), np.float64(92.0))
```

## 2 · Reconstruct the online learner

For each point we measure $(E,g_1,g_2)$. Given displacement $d=x-y$, the Gaussian covariance between gradient channels is $k(I/\ell^2-dd^T/\ell^4)$. That follows by differentiating $k$ once at each endpoint. Factor the observation matrix by Cholesky and solve for the posterior mean. The surrogate can use many inner steps per electronic call. The only information shared across cases is the fixed set of hyperparameters.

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
```

## 3 · Reconstruct the offline learner and comparator

Symmetrize the OH powers and keep the HH distance. The features $\phi$ give energies linear in the weights. Their Cartesian Jacobian gives gradients using the same coefficients. Ridge regression with 24 independent asymmetric distortions supplies an initial Hessian model. We reuse the fit across starts. Finite differences of the predicted gradients have zero electronic cost. Clip eigenvalues before inversion. Standard BFGS starts with the identity. Both BFGS drivers use the same step cap, line search and curvature update.

```python
from itertools import product
def features(x,degree=4):
    pairs = [(0,1),(0,2),(1,2)]
    R = np.array([x[i]-x[j] for i,j in pairs])
    r = np.linalg.norm(R,axis=1)
    B = np.zeros((3,3,3))
    for k,(i,j) in enumerate(pairs):
        B[k,i],B[k,j] = R[k]/r[k],-R[k]/r[k]
    z = (r-np.array([1.8,1.8,3.]))/.6
    values,rows = [],[]
    for a,b,c in product(range(degree+1),repeat=3):
        if a>b or a+b+c>degree:
            continue
        value,row = 0.,np.zeros(3)
        for powers in [(a,b,c),(b,a,c)]:
            p = np.array(powers)
            value += .5*np.prod(z**p)
            for k in range(3):
                if p[k]:
                    lower = p.copy()
                    lower[k] -= 1
                    row[k] += .5*p[k]*np.prod(z**lower)
        values.append(value)
        rows.append(row)
    return np.array(values),np.array(rows)@B.reshape(3,9)/.6

def fit_pes(samples,weight=.25,ridge=1e-7):
    offset = samples[0][1]
    design,targets = [],[]
    for x,e,g in samples:
        phi,J = features(x)
        design.append(np.vstack([phi,weight*J.T]))
        targets.append(np.r_[e-offset,weight*g])
    A,y = np.vstack(design),np.concatenate(targets)
    n = A.shape[1]
    beta = np.linalg.lstsq(np.vstack([A,np.sqrt(ridge)*np.eye(n)]),
                           np.r_[y,np.zeros(n)],rcond=None)[0]
    def potential(x):
        phi,J = features(x)
        return offset+phi@beta,J.T@beta
    return potential

def training_set(n=24):
    rng = np.random.default_rng(73)
    rows = []
    for r,s,angle in rng.uniform([.83,.83,89.],[1.13,1.13,128.],(n,3)):
        a = np.deg2rad(angle/2)
        x = np.array([[0.,0,0],[r*np.sin(a),0,r*np.cos(a)],
                      [-s*np.sin(a),0,s*np.cos(a)]])/BOHR
        mf = solve("OHH",x)
        rows.append((x,mf.e_tot,mf.nuc_grad_method().kernel().ravel()))
    return rows

training = training_set()
pes = fit_pes(training)

def learned_metric(potential,q,h=1e-4):
    def grad(z):
        return P.T@potential((P@z).reshape(3,3))[1]
    H = np.column_stack([(grad(q+h*v)-grad(q-h*v))/(2*h) for v in np.eye(len(q))])
    d,U = np.linalg.eigh((H+H.T)/2)
    return (U/np.clip(d,.06,2.))@U.T,d

def bfgs(oracle,start,metric,budget=24,target=1e-5):
    q,D = start.copy(),metric.copy()
    e,g = oracle(q)
    log = [(q,e,g,True)]
    while len(log)<budget and np.linalg.norm(g)>target:
        p = -D@g
        p /= max(1.,np.linalg.norm(p)/.35)
        while len(log)<budget:
            z = q+p
            ez,gz = oracle(z)
            ok = ez<=e+1e-4*g@p
            log.append((z,ez,gz,ok))
            if ok:
                y = gz-g
                if y@p>1e-12:
                    L = np.eye(len(q))-np.outer(p,y)/(p@y)
                    D = L@D@L.T+np.outer(p,p)/(p@y)
                q,e,g = z,ez,gz
                break
            p *= .5
    return (q,e,g),log
```

## 4 · Define success before ranking

For case $i$ and method $j$ define the first successful call as the smallest $k$ for which all conditions hold,

```math
k\le B,\quad \mathrm{accepted}_k,\quad
\lVert g_k\rVert<10^{-5},\quad
|r_k-0.94963|<0.0005,\quad
|\theta_k-111.545|<0.05.
```

Lengths are in Å and angles in degrees. The reference geometry comes from the independent optimization in Chapter 02. The final two tests distinguish a low residual from arrival at the intended solution. In a multiwell problem the definition of success may instead allow several specified basins. Declare this before seeing the results.

Store all proposals with their accepted flags. A rejected point consumes part of the budget yet cannot count as a returned solution. An empty success set maps to infinity. An electronic exception stops this teaching run so a missing result cannot silently look like an optimization failure.

```python
starts = [(1.12,92.),(.84,102.),(.92,126.),(1.02,113.),(1.15,128.),(.82,84.)]
methods = ["BFGS","Learned","GP"]

def benchmark(potential,budget=24):
    rows = []
    for case,start in enumerate(starts):
        for method in methods:
            calls = []
            def counted(q):
                e,g = fg(q)
                calls.append((q.copy(),e,np.linalg.norm(g)))
                return e,g
            q = geometry(*start)
            if method=="GP":
                result,data,steps = gp_search(counted,q,budget)
                keep = [True]+[step[3]>.1 for step in steps]
            else:
                metric = np.eye(2) if method=="BFGS" else learned_metric(potential,q)[0]
                result,log = bfgs(counted,q,metric,budget)
                keep = [row[-1] for row in log]
            assert len(calls)==len(keep)<=budget
            q,e,g = result
            r,a = physical(q)
            rows.append(dict(case=case,method=method,calls=len(calls),rejected=keep.count(False),
                             gradient=np.linalg.norm(g),energy=e,r=r,angle=a,
                             history=calls,accepted=keep))
    return rows

def costs(rows,budget,threshold=1e-5):
    C = np.full((len(starts),len(methods)),np.inf)
    for rec in rows:
        key = rec["case"],methods.index(rec["method"])
        for i,((q,e,norm),ok) in enumerate(zip(rec["history"][:budget],rec["accepted"])):
            r,a = physical(q)
            if ok and norm<threshold and abs(r-.94963)<.0005 and abs(a-111.545)<.05:
                C[key] = i+1
                break
    return C

def profile(C,tau):
    best = np.min(C,axis=1)
    ratios = np.full_like(C,np.inf,dtype=float)
    good = np.isfinite(best)
    ratios[good] = C[good]/best[good,None]
    return np.array([(ratios<=t).mean(axis=0) for t in tau])

rows = benchmark(pes)
C = costs(rows,24)
print("Case   start (Å, degrees)     BFGS  Learned  GP")
for k,s in enumerate(starts):
    print(k,s,C[k])
print("Paired evaluation totals",C.sum(axis=0))
print("Rejected by method",[sum(rec["rejected"] for rec in rows if rec["method"]==m) for m in methods])
assert np.isfinite(C).all()
```

```text
Case   start (Å, degrees)     BFGS  Learned  GP
0 (1.12, 92.0) [9. 7. 7.]
1 (0.84, 102.0) [10.  7.  6.]
2 (0.92, 126.0) [9. 5. 6.]
3 (1.02, 113.0) [10.  6.  6.]
4 (1.15, 128.0) [10.  7.  7.]
5 (0.82, 84.0) [10.  9.  7.]
Paired evaluation totals [58. 41. 39.]
Rejected by method [0, 0, 1]
```

## 5 · Audit independently of the stopping rule

Use the final geometry with the largest returned residual. Re-evaluate its analytic Hessian and compare its energy with the best returned value. This validation is charged separately from the search. The chart Hessian has only two dimensions, so we also test the full Cartesian gradient and all three vibrational curvatures.

```python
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

from scipy import constants as const
worst = max(rows,key=lambda rec:rec["gradient"])
z = next(t[0] for t,ok in reversed(list(zip(worst["history"],worst["accepted"]))) if ok)
mf = water(z)
gx = mf.nuc_grad_method().kernel().ravel()
H = mf.Hessian().kernel().transpose(0,2,1,3).reshape(9,9)
d,V = modes((P@z).reshape(3,3),H,np.array([15.994915,1.007825,1.007825]))
print("Audited case",worst["case"],worst["method"],"full max gradient",max(abs(gx)))
print("Signed wavenumbers",spectrum(d),"energy spread",np.ptp([rec["energy"] for rec in rows]))
assert len(d)==3 and min(d)>0 and max(abs(gx))<3e-5
```

```text
Audited case 4 BFGS full max gradient 7.272942037506169e-06
Signed wavenumbers [1737.0477309 3988.4841065 4145.3948584] energy spread 1.5450041246367618e-10
```

## 6 · Derive and test a performance profile

Let $c_{ij}$ be the cost of success. Divide by the best successful cost for that case. The empirical cumulative distribution of ratios is

```math
r_{ij}=\frac{c_{ij}}{\min_m c_{im}},\qquad
p_j(\tau)=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[r_{ij}\le\tau],\quad\tau\ge1.
```

A tie credits every tied method. We extend the definition to all-failed rows by setting every ratio there to infinity. This retains them in the denominator. The left edge counts wins including ties. The far right approaches the success fraction. Assigning every failure the budget would falsely award ties when nobody succeeds.

```python
check = np.array([[4.,4.,8.],[np.inf,np.inf,np.inf],[5.,10.,np.inf]])
assert np.allclose(profile(check,[1.,2.]),[[2/3,1/3,0],[2/3,2/3,1/3]])
print("Three-case audit",profile(check,[1.,2.]))
```

```text
Three-case audit [[0.6666667 0.3333333 0.       ]
 [0.6666667 0.6666667 0.3333333]]
```

## 7 · Change the budget without rerunning the chemistry

These algorithms make no decisions based on remaining budget except termination. The prefix of a long trace is therefore the short run. Such replay would be invalid if the policy scheduled its radius or acquisition strategy as a function of the remaining calls. Sweep the budget below the first success and above the last. Only online electronic evaluations enter the plot.

```python
def panel(budget):
    W = costs(rows,budget)
    tau = np.linspace(1,2.6,321)
    frac = profile(W,tau)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.5,3.8),layout="constrained")
    for j,(name,col) in enumerate(zip(methods,[ink,sea,rust])):
        valid = np.isfinite(W[:,j])
        pos = np.arange(len(starts))+.19*(j-1)
        ax.scatter(pos[valid],W[valid,j],color=col)
        ax.scatter(pos[~valid],np.full(sum(~valid),budget+1),color=col,marker="x")
        bx.step(tau,frac[:,j],where="post",color=col,label=name)
    ax.set(title=f"Budget {budget}  ·  × means unsolved",xlabel="Case",ylabel="First success / calls",ylim=(0,budget+2))
    bx.set(title="Performance profiles",xlabel="Multiple of fastest cost",ylabel="Fraction of all starts",ylim=(-.05,1.06))
    bx.legend(loc="lower right")
    return fig

explore(panel,budget=widgets.IntSlider(min=4,max=14,value=8,description="Calls",continuous_update=False))
```

![Budget slider shows first successful water evaluations and performance profiles with unsuccessful cases marked.](../../figures/23-optimizer-benchmarks-1.png)

## 8 · Worked failure analysis

At eight calls, inspect case zero. If the residual is steadily shrinking when the budget stops, classify this as budget exhaustion. If repeated rejected steps occur, inspect directional derivatives and predicted reductions. The example below marks rejections and prints the termination evidence. An SCF failure, a wrong minimum and an exhausted budget require different changes to the algorithm.

```python
fig,(ax,bx) = plt.subplots(1,2,figsize=(10.5,3.7),layout="constrained")
for j,(m,col) in enumerate(zip(methods,[ink,sea,rust])):
    rec = rows[j]
    err = np.array([row[2] for row in rec["history"]])
    step = np.arange(1,len(err)+1)
    bad = ~np.array(rec["accepted"])
    ax.semilogy(step,err,"o-",ms=4,color=col,label=m)
    ax.scatter(step[bad],err[bad],marker="x",color=rust,s=80)
    print(m,"case 0 at budget 8",costs(rows,8)[0,j],"final norm",err[-1])
    upfront = len(training) if m=="Learned" else 0
    bx.plot(np.arange(7),upfront+np.r_[0,C[:,j].cumsum()],"o-",color=col)
ax.axvline(8,color=gold,ls="--")
ax.axhline(tol,color=ink,lw=1)
ax.set(title="One starting structure",xlabel="Electronic call",ylabel="Gradient norm / (Eh per bohr)")
ax.legend()
bx.set(title="Training charged once",xlabel="Cases completed",ylabel="Cumulative electronic calls")
show(fig)
print("With training",C.sum(axis=0)+[0,len(training),0])
```

```text
BFGS case 0 at budget 8 inf final norm 1.2148281298854294e-06
Learned case 0 at budget 8 7.0 final norm 1.334758011866238e-07
GP case 0 at budget 8 7.0 final norm 4.401928489713959e-06
```

![Actual residuals of all proposals and the cumulative electronic cost when including training.](../../figures/23-optimizer-benchmarks-2.png)

```text
With training [58. 65. 39.]
```

## 9 · Can the cost ranking generalize?

Let $T$ be training calls and $\bar c_b-\bar c_l$ the mean per-case saving over baseline. For a repeated workload with the same distribution, the fitted model wins on call count only if $N(\bar c_b-\bar c_l)>T$. If the difference is nonpositive, more repetitions cannot recover the upfront cost. Call counts ignore basis size, storage, orbital response and Python overhead. Timing requires a separate controlled experiment.

For a stronger study, split by molecular scaffold before fitting, freeze thresholds, report failed electronic calculations separately and repeat across levels of theory. Reusing the same molecule systematically controls some variables while leaving transfer unmeasured. The repository benchmark script exports the per-case table so you can rerun the analysis.

## Reading and source map

- [Dolan and Moré (2002)](https://doi.org/10.1007/s101070100263) introduce performance profiles. Note the explicit all-failed convention used here.
- [Geometry Optimization, a comparison of open-source optimizers (2023)](https://doi.org/10.1021/acs.jctc.3c00188) gives a broader molecular benchmark.
- [PySCF RHF gradients](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/grad/rhf.py) and [Hessians](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/hessian/rhf.py) supply the common reference. The learning models follow the derivations in 21 and 22.

---

[Learning a potential to precondition optimization](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/modern-methods/22-learned-preconditioning.md) · [Excited-state gradients and state tracking](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/excited-states/24-excited-gradients.md)