# 22 · Learning a potential to precondition optimization

[← 21](../modern-methods/21-gaussian-processes.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 23](../modern-methods/23-optimizer-benchmarks.md)  |  Helpful first [07](../classical-optimization/07-quasi-newton.md) · [10](../molecular-optimization/10-wilson-matrix.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/22-learned-preconditioning.ipynb) · [Notebook](../../notebooks/22-learned-preconditioning.ipynb)

**Can a learned model help even when we do not trust its minimum?** Build a small, conservative water potential from 24 electronic structure calculations. Use its curvature to choose the first inverse Hessian in BFGS. All accepted structures must still satisfy the electronic objective.

Chapter 21 learned a new surface during each trajectory. Here the cost is paid once and the learned parameters can be used on multiple starting geometries. Chapter 23 will count that cost.

## 1 · Choose the labels and their domain

The reference is RHF/6-31G. Train on distorted molecules with independent OH lengths and a variable angle. For optimizer comparisons use the two-dimensional symmetric chart from Chapter 07. Oxygen is fixed, $x=Pq$, $P^TP=I$, and the chart gradient is $P^Tg_x$. We retain all nine Cartesian gradient channels during fitting, including those related by rigid motion.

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
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
```

## 2 · Encode the physical symmetries

For a molecule with atom order O, H, H use $r=(r_{01},r_{02},r_{12})$. Translation adds the same vector to both ends of each separation and cancels. An orthogonal transformation preserves its norm. Exchanging the hydrogens swaps the first two entries. A polynomial of labeled distances need not respect this last symmetry.

Center and scale the distances in bohr, $z=(r-r^0)/s$, with $r^0=(1.8,1.8,3.0)$ and $s=0.6$. For nonnegative integer powers with $a\le b$ and $a+b+c\le4$ define

```math
\phi_{abc}=\tfrac12(z_1^a z_2^b+z_1^b z_2^a)z_3^c,\qquad
\hat E=E_{\rm ref}+\sum_j\beta_j\phi_j .
```

Every exchange orbit occurs once. For example $(0,1,0)$ gives the mean centered stretch. The combination of quadratic terms can also represent the square of the antisymmetric stretch. The linear antisymmetric stretch is forbidden in a permutation-invariant energy.

## 3 · Derive forces from one scalar

Let $B_{p,:}=\partial r_p/\partial x$ for a flattened nine-vector. A pair $i,j$ contributes two nonzero blocks, the unit separation vector and its negative. Differentiate each monomial by lowering a positive power. Dividing by a coordinate instead can give zero over zero at a reference length.

```math
J_{j,:}=\frac{1}{s}\sum_p\frac{\partial\phi_j}{\partial z_p} B_{p,:},
\qquad g_x=J^T\beta,\qquad F_x=-J^T\beta .
```

This ties every force component to the energy. Translational and rotational invariance imply zero net force and torque. Test these consequences even when the absolute energy prediction is poor.

## 4 · Include gradients in a linear fit

Stack one feature row and nine scaled derivative rows per molecule. Minimize

```math
\sum_i\left[(\phi_i^T\beta-\Delta E_i)^2+
w^2\lVert J_i^T\beta-g_i\rVert^2\right]+\lambda\lVert\beta\rVert^2.
```

The weight $w$ has units of bohr. It sets how much an error in slope counts against an energy error. We subtract the energy of the first sample and include a constant term. The ridge penalty is implemented by appending $\sqrt{\lambda}I$ and zero targets. Least squares avoids squaring the condition number in an explicit normal equation. The code uses the gradient, so the sign is positive in the design rows.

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

print("Training structures",len(training),"feature count",len(features(training[0][0])[0]))
print("Rows before regularization",10*len(training))
```

```text
Training structures 24 feature count 22
Rows before regularization 240
```

## 5 · Test symmetry, derivatives and transfer separately

Use a held-out asymmetric distortion by displacing only one hydrogen. Exchange its label and compare the reordered gradients. Check a finite difference of the learned energy without any additional SCF calls. A finite difference tests the implementation. Comparison with a new electronic calculation tests model accuracy.

```python
test = (P@geometry(1.01,104.)).reshape(3,3)
test[1] += [.04,.02,-.01]
e,g = pes(test)
perm = [0,2,1]
ep,gp = pes(test[perm])
assert abs(e-ep)<1e-10 and np.allclose(gp.reshape(3,3),g.reshape(3,3)[perm])
assert np.linalg.norm(g.reshape(3,3).sum(axis=0))<1e-10
assert np.linalg.norm(np.cross(test,g.reshape(3,3)).sum(axis=0))<1e-10
v = np.arange(9,dtype=float)**2
v /= np.linalg.norm(v)
dx = 1e-5*v.reshape(3,3)
slope = (pes(test+dx)[0]-pes(test-dx)[0])/2e-5
assert abs(slope-g@v)<1e-7
ref = solve("OHH",test)
print("Held-out energy error / mEh",1000*(e-ref.e_tot))
print("Gradient error norm",np.linalg.norm(g-ref.nuc_grad_method().kernel().ravel()))
```

```text
Held-out energy error / mEh 0.048329943695080146
Gradient error norm 0.0005526925642992709
```

## 6 · Probe the extrapolation region

Hold the angle at 105 degrees and stretch both bonds. The training range bounds individual bond lengths. A point inside those bounds may still be poorly represented. Toggle the derivative weight. Compare energies and the derivative along the unit stretch direction $q/\lVert q\rVert$. The targets used for the plots are excluded from training.

```python
radii = np.linspace(.76,1.36,31)
grid = [geometry(r,105.) for r in radii]
truth = [fg(q) for q in grid]
axis = grid[0]/np.linalg.norm(grid[0])
def panel(weight):
    fit = fit_pes(training,float(weight))
    values = [fit((P@q).reshape(3,3)) for q in grid]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    zero = min(row[0] for row in truth)
    for a in (ax,bx):
        a.axvspan(.83,1.13,color=sea,alpha=.09)
        a.set_xlabel("OH length / Å")
    ax.plot(radii,[(e-zero)*1000 for e,g in truth],"o",ms=4,color=ink,label="RHF")
    ax.plot(radii,[(e-zero)*1000 for e,g in values],color=rust,label="Fit")
    bx.plot(radii,[g@axis for e,g in truth],"o",ms=4,color=ink)
    bx.plot(radii,[g@P@axis for e,g in values],color=rust)
    ax.set(title=f"Derivative weight {weight} bohr",ylabel="Relative energy / mEh")
    ax.legend()
    bx.set(title="Conservative derivative",ylabel="Slope / (Eh per bohr)")
    return fig

explore(panel,weight=widgets.ToggleButtons(options=["0","0.25","1"],value="0.25"))
```

![Compare learned water energies and stretch derivatives for three derivative weights inside and beyond the training interval.](../../figures/22-learned-preconditioning-1.png)

## 7 · Transfer curvature into BFGS

For each chart axis form a centered difference of the projected model gradient. A separate finite difference of every Cartesian pair would require more model calls. Because $P$ is constant the target is $P^T\hat H_x P$. Symmetrize the result and diagonalize it. Define

```math
D_0=U\,\mathrm{diag}\left(\frac{1}{\min(2,\max(0.06,d_i))}\right)U^T.
```

The clipping bounds, in hartree per squared bohr, prevent a negative or extremely soft prediction from reversing a descent direction. With any nonzero electronic gradient $g$, the first-order prediction $-g^TD_0g$ is negative.

After accepting an electronic displacement $s$, let $y=g_{\rm new}-g$. For positive $s^Ty$ update the inverse model as

```math
D_+=(I-sy^T/(s^Ty))D(I-ys^T/(s^Ty))+ss^T/(s^Ty).
```

Multiplying by $y$ annihilates the first term and gives $s$. Rejected steps consume calls but do not update curvature. We cap the step norm and halve until sufficient decrease. Each trial obtains both energy and gradient to make the cost convention explicit.

```python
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

D,d = learned_metric(pes,q0)
print("Learned eigenvalues",d,"electronic",np.linalg.eigvalsh(fgh(q0)[2]))
runs = [bfgs(fg,q0,M) for M in (np.eye(2),D)]
for (q,e,g),log in runs:
    print("Calls",len(log),"rejected",sum(not row[-1] for row in log),
          "final geometry",physical(q),"residual",np.linalg.norm(g))
    assert np.linalg.norm(g)<tol
assert abs(runs[0][0][1]-runs[1][0][1])<1e-8
```

```text
Learned eigenvalues [0.1159521 0.2309501] electronic [0.1020242 0.2030854]
```

```text
Calls 9 rejected 0 final geometry (np.float64(0.949630647544658), np.float64(111.54583735049388)) residual 1.2148281298854294e-06
Calls 7 rejected 0 final geometry (np.float64(0.9496306761652198), np.float64(111.54531514751532)) residual 1.334758011866238e-07
```

## 8 · Worked investigation · when do two calls saved matter?

Trace accepted electronic gradients against the evaluation index. Gaps in the markers count rejected trials. Plot the paths in familiar molecular units. These axes are nonlinear transformations of the actual optimization coordinates.

```python
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
for (result,log),name,col in zip(runs,["Identity","Learned"],[ink,sea]):
    good = [(i+1,q,np.linalg.norm(g)) for i,(q,e,g,ok) in enumerate(log) if ok]
    ax.plot(*np.array([physical(q) for i,q,n in good]).T,"o-",color=col,label=name)
    bx.semilogy([i for i,q,n in good],[n for i,q,n in good],"o-",color=col)
ax.set(title="Accepted geometries",xlabel="OH / Å",ylabel="HOH / degrees")
ax.legend()
bx.axhline(tol,color=rust,ls="--")
bx.set(title="Electronic convergence",xlabel="Electronic calls",ylabel="Projected gradient norm / (Eh per bohr)")
show(fig)
saving = len(runs[0][1])-len(runs[1][1])
if saving>0:
    print("Equal cumulative calls at",len(training)/saving,"identical savings per run")
```

![Identity and learned initial metrics approach the same water minimum with different electronic costs.](../../figures/22-learned-preconditioning-2.png)

```text
Equal cumulative calls at 12.0 identical savings per run
```

The simple break-even estimate assumes every future starting geometry saves the same number of calls. Chapter 23 replaces this assumption with a distribution of starts. A pretrained model already available to a user has a different marginal cost. The polynomial here is local to water, has no dissociation limit and offers no guarantee for unfamiliar chemistry.

## Reading and source map

- [Permutationally invariant polynomial basis for molecular energy surface fitting](https://doi.org/10.1021/ct9004917) develops monomial symmetrization. Here there is only one nontrivial exchange.
- [Yang, Jiménez-Negrón and Kitchin (2021)](https://doi.org/10.1063/5.0049665) study ML acceleration of geometry optimization. Compare how often the reference model is consulted.
- [PySCF electronic gradient source](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/grad/rhf.py) supplies training labels. [Wu et al. (2026)](https://doi.org/10.1021/acs.jctc.6c00554) examine learned eigenvectors for saddles, where clipping away all negative curvature would erase useful information.

---

[Gaussian processes with energies and gradients](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/modern-methods/21-gaussian-processes.md) · [Benchmarking optimizers and diagnosing failures](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/modern-methods/23-optimizer-benchmarks.md)