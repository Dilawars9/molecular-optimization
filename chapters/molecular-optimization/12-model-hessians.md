# 12 · Model Hessians and coordinate scaling

[← 11](../molecular-optimization/11-back-transformation.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 13](../molecular-optimization/13-constrained-scans.md)  |  Helpful first [06](../classical-optimization/06-newton.md) · [10](../molecular-optimization/10-wilson-matrix.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/12-model-hessians.ipynb) · [Notebook](../../notebooks/12-model-hessians.ipynb)

**What should an optimizer believe about the curvature before it has taken a single step?** Build a diagonal model from atom types and distances. Then use a genuine electronic Hessian to measure what the model captures, what it misses and why changing from radians to degrees can derail an implementation.

All calculations use hydrogen peroxide at RHF/6-31G(d). Our model uses Lindh distance weights on the specified six primitive coordinates. Its deliberately small coordinate list differs from a general redundant-coordinate implementation that generates many atom combinations. Run all cells on a CPU.

## 1 · A local energy model with physical units

For a displacement $s$ in internal coordinates define

```math
m(s)=E_0+g_q^Ts+\tfrac12s^TKs,\qquad
K=\mathrm{diag}(k_1,\ldots,k_6).
```

The diagonal assumption makes the initialization cheap. Minimizing this quadratic gives $s_i=-g_i/k_i$. An OH stretch and a torsion can have comparable numerical derivatives yet very different characteristic displacements. Bond entries here have units of hartree per bohr squared. Angular entries have units of hartree per radian squared. A mixed derivative would carry one of each denominator.

The diagonal values are evaluated at the current geometry and **frozen** for the trial model. Differentiating the weights as though they defined a global molecular potential would produce another model.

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

def electronic(x,symbols="HOOH"):
    mol = gto.M(atom=list(zip(symbols,x)),unit="Bohr",basis="6-31g(d)",verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.max_cycle = 100
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF did not converge at the trial geometry")
    return mf
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
```

## 2 · Compute the Wilson matrix for a specified chain

The coordinate order is left OH, OO, right OH, HOO, OOH and HOOH. Chapter 10 derives the derivatives below. We need the Jacobian $B=dq/dx$ and its minimum-norm inverse $C=B^+$. Virtual work gives $g_q=C^Tg_x$ in our independent internal coordinates. A complete set for a nonlinear four-atom molecule has six rows.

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

x = peroxide(85.,(1.03,1.54,.95),(95.,106.))
q,B = internal(x)
C = inverse(B)
mf = electronic(x)
gx = mf.nuc_grad_method().kernel().ravel()
gq = C.T@gx
print("Primitives",q,"\nInternal gradient",gq)
np.testing.assert_allclose(B@C,np.eye(6),atol=1e-12)
np.testing.assert_allclose(B.T@gq,gx,atol=3e-6)
```

```text
Primitives [1.9464179 2.9101782 1.7952398 1.6580628 1.850049  1.4835299]
Internal gradient [ 0.0686173  0.0746949 -0.0020286 -0.0166362  0.0253557 -0.0064065]
```

## 3 · Construct the distance weights

For element periods $a,b$, let $r^0_{ab}$ and $\alpha_{ab}$ be a reference distance and decay coefficient in atomic units. The dimensionless factor is

```math
\rho_{ij}=\exp\{\alpha_{ab}[(r^0_{ab})^2-r_{ij}^2]\}.
```

At the reference distance the factor is one. Its logarithmic derivative is $-2\alpha_{ab}r_{ij}$. An extension decreases the force constant, while compression raises it. A bend depends on two adjacent distances and a torsion on three. For a listed sequence of bonded atoms use

```math
k_{ij}=0.45\rho_{ij},\qquad
k_{ijk}=0.15\rho_{ij}\rho_{jk},\qquad
k_{ijkl}=0.005\rho_{ij}\rho_{jk}\rho_{kl}.
```

We transcribe the first two period blocks from Table I of Bakken and Helgaker. H is in period one, O in period two. The OO parameters are 2.87 bohr and 0.28 inverse bohr squared. Distances expressed in Å without converting the parameters would change the exponent drastically.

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

labels = ["OH left","OO","OH right","HOO","OOH","Torsion"]
k = springs(x)
for label,weight,slope in zip(labels,k,gq):
    print(f"{label:10}  k {weight:.6f}   derivative {slope:+.6f}   trial {-slope/weight:+.6f}")
assert np.all(k>0)
at_ref = peroxide(lengths=BOHR*np.array([2.10,2.87,2.10]))
np.testing.assert_allclose(springs(at_ref),[.45,.45,.45,.15,.15,.005],atol=1e-12)
```

```text
OH left     k 0.575167   derivative +0.068617   trial -0.119300
OO          k 0.421669   derivative +0.074695   trial -0.177141
OH right    k 0.719128   derivative -0.002029   trial +0.002821
HOO         k 0.179652   derivative -0.016636   trial +0.092602
OOH         k 0.224618   derivative +0.025356   trial -0.112884
Torsion     k 0.009570   derivative -0.006407   trial +0.669452
```

## 4 · Change one bond and predict the coupled stiffness changes

Let $d$ be the central OO length. Each primitive containing that edge inherits the same logarithmic derivative. The two OH stretching weights are independent of $d$. Verify this prediction by finite differences without solving another electronic problem.

**Experiment.** Sweep the OO length. Watch how a single bond affects four parameters, including the torsion. A positive model stiffness can become extremely small far outside the near-equilibrium range. Unrestricted division by such a weight would create an enormous step.

```python
def at_d(d):
    return springs(peroxide(lengths=(.97,d*BOHR,.97)))

d,h = 1.46/BOHR,1e-5
sensitivity = (np.log(at_d(d+h))-np.log(at_d(d-h)))/(2*h)
print("d log(k) / d OO",sensitivity)
np.testing.assert_allclose(sensitivity,-2*.28*d*np.array([0,1,0,1,1,1]),atol=1e-8)

def weights_view(distance):
    span = np.linspace(1.15,2.1,100)
    curves = np.array([at_d(r/BOHR) for r in span])
    now = at_d(distance/BOHR)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.5,3.8),layout="constrained")
    for j,col in zip([0,1,3,5],[ink,rust,sea,gold]):
        ax.semilogy(span,curves[:,j],label=labels[j],color=col)
        ax.scatter(distance,now[j],color=col,s=36,zorder=4)
    ax.axvline(distance,color=ink,lw=.8,ls=":")
    ax.set(title=f"OO = {distance:.2f} Å",xlabel="Central distance (Å)",ylabel="Numerical stiffness (a.u.)")
    ax.legend(fontsize=8,ncol=2)
    bx.barh(labels,now/at_d(d),color=[ink,rust,ink,sea,sea,gold])
    bx.axvline(1,color=ink,ls=":",lw=1)
    bx.set(title="Change relative to 1.46 Å",xlabel="Ratio to reference")
    return fig

explore(weights_view,distance=widgets.FloatSlider(min=1.15,max=2.1,value=1.65,step=.01,
                                      description="OO / Å",continuous_update=False))
```

```text
d log(k) / d OO [ 0.        -1.5450401  0.        -1.5450401 -1.5450401 -1.5450401]
```

![Peroxide diagonal stiffnesses and the four coupled responses to changing the central oxygen bond.](../../figures/12-model-hessians-1.png)

## 5 · Transform an actual Hessian away from equilibrium

For a scalar energy expressed through $q(x)$, differentiate $g_x=B^Tg_q$ one more time. In component form,

```math
(H_x)_{ab}=\sum_{ij}B_{ia}(H_q)_{ij}B_{jb}
+\sum_i(g_q)_i\frac{\partial B_{ia}}{\partial x_b}.
```

Define the geometric term $A=\sum_i(g_q)_i\nabla_x^2q_i$. For a full-row-rank chart, $BC=I$. Therefore

```math
H_q=C^T(H_x-A)C .
```

The correction can matter even when we use an accurate electronic Hessian. Here we approximate derivatives of B by finite differences of the analytic rows while keeping the central $g_q$ fixed. Recomputing the gradient inside this differentiation would double count part of the chain rule.

```python
def curvature(z,mean_field):
    _,B = internal(z)
    C = inverse(B)
    g = C.T@mean_field.nuc_grad_method().kernel().ravel()
    Hx = mean_field.Hessian().kernel().transpose(0,2,1,3).reshape(z.size,z.size)
    Hx = (Hx+Hx.T)/2
    cols = []
    eps = 2e-5
    for v in np.eye(z.size).reshape((-1,)+z.shape):
        db = (internal(z+eps*v)[1]-internal(z-eps*v)[1])/(2*eps)
        cols.append(db.T@g)
    A = np.column_stack(cols)
    assert abs(A-A.T).max()<1e-7
    H = C.T@(Hx-(A+A.T)/2)@C
    return H,C.T@Hx@C,A

H,naive,A = curvature(x,mf)
print("Corrected diagonal",np.diag(H))
print("Uncorrected diagonal",np.diag(naive))
print("Largest correction",abs(H-naive).max())
print("Largest off-diagonal coupling",abs(H-np.diag(np.diag(H))).max())
```

```text
Corrected diagonal [0.3413933 0.1914715 0.5994384 0.231498  0.2092856 0.0109776]
Uncorrected diagonal [0.3483937 0.1934009 0.5991781 0.3206121 0.2255096 0.0374991]
Largest correction 0.08911411806086417
Largest off-diagonal coupling 0.06964872198769484
```

## 6 · Test the result in an independent coordinate chart

Our direct geometry builder is an exact local right inverse for these six measurements. Perturb each internal coordinate there, solve the electronic problem again, and compute $g_q$ from the gradient and the Jacobian at each displaced geometry. Central differences of those gradients give an independent Hessian estimate. The Cartesian representatives chosen by the builder and the pseudoinverse can differ by a rotation or translation. The internal energy derivatives should agree.

```python
def build(q):
    return peroxide(np.rad2deg(q[-1]),BOHR*q[:3],np.rad2deg(q[3:5]))

def get_gradient(q):
    z = build(q)
    g = electronic(z).nuc_grad_method().kernel().ravel()
    return inverse(internal(z)[1]).T@g

eps = 5e-4
Hfd = np.column_stack([(get_gradient(q+eps*v)-get_gradient(q-eps*v))/(2*eps)
                       for v in np.eye(6)])
print(f"Max error with correction {abs(H-Hfd).max():.3e}")
print(f"Max error without it     {abs(naive-Hfd).max():.3e}")
assert abs(H-Hfd).max() < 3e-4
assert abs(H-Hfd).max() < .05*abs(naive-Hfd).max()
```

```text
Max error with correction 3.017e-07
Max error without it     8.911e-02
```

## 7 · Is the model a useful preconditioner?

At a regular minimum the internal Hessian should be positive definite. Use a rounded peroxide geometry from a converged RHF optimization, reconstructed and checked below. Chapter 14 obtains it from a distorted start. In scaled coordinates $z=K^{1/2}s$ the quadratic has curvature

```math
H_z=K^{-1/2}H_qK^{-1/2}.
```

If the model were exact, the scaled spectrum would consist of ones. Compare the ratios of extreme eigenvalues and inspect the couplings the diagonal model misses. A better condition number for this case is a property of this chart, scaling and electronic surface.

```python
qe = np.array([1.7942266,2.639746,1.7942266,1.7806221,1.7806221,2.007184])
xe = build(qe)
me = electronic(xe)
assert abs(me.nuc_grad_method().kernel()).max()<1e-5
He,_,Ae = curvature(xe,me)
ke = springs(xe)
scaled = He/np.sqrt(np.outer(ke,ke))
e1,e2 = np.linalg.eigvalsh(He),np.linalg.eigvalsh(scaled)
assert min(e1)>0 and min(e2)>0
print("Diagonal model at minimum",ke)
print("Actual diagonal",He.diagonal())
print(f"Condition before {e1[-1]/e1[0]:.2f}   after {e2[-1]/e2[0]:.2f}")
print(f"Geometric correction at minimum {abs(Ae).max():.3e}")
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,4),layout="constrained")
limit = abs(scaled).max()
im = ax.imshow(scaled,cmap="RdBu_r",vmin=-limit,vmax=limit)
ax.grid(False)
ax.set_xticks(range(6),labels,rotation=40,ha="right")
ax.set_yticks(range(6),labels)
ax.set_title("Scaled curvature matrix")
fig.colorbar(im,ax=ax,shrink=.78)
for values,label,col in [(e1,"Original",rust),(e2,"Scaled",sea)]:
    bx.semilogy(np.arange(1,7),values/values.min(),"o-",color=col,label=label)
bx.set(title="Spectral spread",xlabel="Ordered eigenvalue",ylabel="Ratio to smallest eigenvalue")
bx.legend()
show(fig)
```

```text
Diagonal model at minimum [0.7201612 0.6419222 0.7201612 0.3424352 0.3424352 0.0182673]
Actual diagonal [0.5958477 0.4403863 0.5958477 0.2725883 0.2725883 0.0099681]
Condition before 65.63   after 2.71
Geometric correction at minimum 5.956e-09
```

![Scaled equilibrium Hessian couplings and logarithmic spectra before and after diagonal preconditioning.](../../figures/12-model-hessians-2.png)

## 8 · Worked challenge, use degrees without changing the physics

Define new coordinates $u=Dq$ with entries of $D$ equal to 1 for lengths and $180/\pi$ for angles. Require equality of the first- and second-order energy changes for every small displacement. That gives

```math
g_u=D^{-T}g_q,\qquad K_u=D^{-T}K_qD^{-1}.
```

Both transformations are needed for the model step in $u$ to be $D$ times the step in $q$. Deliberately transform the gradient alone and compare the returned torsion with the correct answer.

```python
units = np.r_[np.ones(3),np.full(3,180/np.pi)]
s = -gq/k
gu,ku = gq/units,k/units**2
converted = (-gu/ku)/units
mistake = (-gu/k)/units
print(f"Correct torsion change {np.rad2deg(s[-1]):+.5f}°")
print(f"Gradient-only conversion {np.rad2deg(mistake[-1]):+.5f}°")
np.testing.assert_allclose(converted,s,rtol=1e-12)
np.testing.assert_allclose(s[-1]/mistake[-1],(180/np.pi)**2,rtol=1e-10)
```

```text
Correct torsion change +38.35676°
Gradient-only conversion +0.01168°
```

## 9 · Decide how to use the model

A positive diagonal supplies a descent direction because $g^T(-K^{-1}g)$ is negative for nonzero gradients. Its sign says nothing about the accuracy of the full step or the stability of a stationary point. Cap each type of motion using a common factor and evaluate the energy at the resulting structure. Chapters 13 and 14 combine this initialization with gradient-difference updates and a line search.

```python
caps = np.array([.15]*3+[.25]*3)
p = s/max(1.,max(abs(s)/caps))
predicted = -(gq@p+.5*(k*p)@p)
observed = mf.e_tot-electronic(build(q+p)).e_tot
print(f"Predicted decrease {1000*predicted:.5f}   observed {1000*observed:.5f} mEh")
assert gq@p < 0 and predicted > 0
```

```text
Predicted decrease 9.14625   observed 9.85365 mEh
```

## Reading and source map

- [Lindh et al., Chemical Physics Letters 241, 423–428 (1995)](https://doi.org/10.1016/0009-2614(95)00646-L) introduces the geometry-dependent model.
- [Bakken and Helgaker (2002), section III and Table I](https://trygvehelgaker.no/Publications/JChemPhys_117_09160_2002.pdf#page=6) gives the numerical period parameters and compares approximate Hessians.
- [PySCF analytic RHF Hessian](https://pyscf.org/_modules/pyscf/hessian/rhf.html) computes the Cartesian derivative used for validation. Compare the initial models in [geomeTRIC internal.py](https://github.com/leeping/geomeTRIC/blob/master/geometric/internal.py) by searching for `guess_hessian`.

---

[From an internal step to Cartesian atoms](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/molecular-optimization/11-back-transformation.md) · [Constraints and relaxed torsion scans](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/molecular-optimization/13-constrained-scans.md)