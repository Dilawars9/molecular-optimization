# 10 · The Wilson B matrix and redundant coordinates

[← 09](../molecular-optimization/09-molecular-coordinates.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 11](../molecular-optimization/11-back-transformation.md)  |  Helpful first [03](../foundations/03-derivatives.md) · [09](../molecular-optimization/09-molecular-coordinates.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/10-wilson-matrix.ipynb) · [Notebook](../../notebooks/10-wilson-matrix.ipynb)

**If a molecule has six shape variables, what does a seventh gradient component mean?** We will build the Wilson B matrix for hydrogen peroxide, derive every primitive row and add a redundant H–H distance. Then we will transform a real electronic gradient and show which internal forces can be changed without affecting any Cartesian force.

The prerequisite is matrix multiplication. We introduce the singular value decomposition through its action on displacements. Run all cells on a CPU. Coordinates are in bohr and radians. We use the ordinary Euclidean metric on their numerical values unless otherwise stated.

## 1 · Fix the direction of the map

Stack atom coordinates by atom then by axis into a column $x$. Let $q(x)$ list $m$ internal coordinates. The Wilson matrix is the Jacobian of this **measurement**,

```math
B_{i,3A+\alpha}=\frac{\partial q_i}{\partial x_{A\alpha}},\qquad
dq=B\,dx,\qquad B\in\mathbb R^{m\times3N}.
```

With zero-based labels, row 2 refers to the third internal coordinate and column 5 to the z coordinate of the second atom. In earlier chapters the letter B also denoted a Hessian. Here a Hessian is always written as H. The displacement map here runs from Cartesian to internal space.

Our examples use a chain of H, O, O, H. The first three primitives are distances, the next two are bends and the final one is a signed torsion. Coordinates are constructed in the frame of Chapter 09 and then measured using frame-independent dot and cross products.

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

x = peroxide(104.,(.94,1.49,.99),(98.,103.))
print("Test coordinates in bohr\n",x)
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
Test coordinates in bohr
 [[-0.2472191  1.7590553  0.       ]
 [ 0.         0.         0.       ]
 [ 2.8156919  0.         0.       ]
 [ 3.2365369 -0.4409945  1.7687323]]
```

## 2 · Bond length and angle rows

For a distance use $a=x_i-x_j$, $r=\lVert a\rVert$ and $u=a/r$. Differentiate $r^2=a^Ta$ to get $dr=u^T(dx_i-dx_j)$. The only nonzero blocks are $u^T$ and $-u^T$. The derivative of the **unit** vector removes its parallel component,

```math
du=\frac{I-uu^T}{r}\,da .
```

For bend $i,j,k$ form $v=(x_k-x_j)/s$, where $s$ is the second arm length. Write $c=u^Tv=\cos\theta$. Differentiating both sides gives $-\sin\theta\,d\theta=v^Tdu+u^Tdv$. Substitute the normalization derivative.

```math
\nabla_i\theta=\frac{cu-v}{r\sin\theta},\quad
\nabla_k\theta=\frac{cv-u}{s\sin\theta},\quad
\nabla_j\theta=-\nabla_i\theta-\nabla_k\theta.
```

The last identity follows from translation invariance. A linear bend lacks a unique bending plane. Dividing by an artificial tiny sine cannot recover its two transverse directions. We raise an error for this coordinate singularity.

## 3 · Torsion row, including both middle atoms

For atoms $i,j,k,l$ define

```math
a=x_i-x_j,\quad b=x_l-x_k,\quad
e=(x_k-x_j)/d,\quad P=I-ee^T,\quad U=Pa/R,\quad V=Pb/S,
```

where $R,S$ are the norms of the projected arms. The positive torsion rotates $U$ into $V$ around $e$. A unit vector $U$ in the perpendicular plane has infinitesimal azimuth change $(e\times U)^TdU$ relative to a frame with no instantaneous twist. Both arms share the same frame, so a frame rotation cancels in their azimuth difference.

```math
d\phi=(e\times V)^TdV-(e\times U)^TdU .
```

The transverse vectors kill normalization terms parallel to $U,V$ and terms parallel to $e$. For the first arm expand $d(Pa)=P\,da-de(e^Ta)-e(de^Ta)$. The result for the two arms can be grouped as

```math
g_i=-\frac{e\times U}{R},\quad
g_l=\frac{e\times V}{S},\quad
d\phi=g_i^T da+g_l^T db-[(e^Ta)g_i+(e^Tb)g_l]^T de .
```

Since $de=P(dx_k-dx_j)/d$ and both outer gradients are transverse, define $w=-[(e^Ta)g_i+(e^Tb)g_l]/d$. Collect the coefficients of each atomic motion.

```math
\nabla_i\phi=g_i,\quad \nabla_j\phi=-g_i-w,\quad
\nabla_k\phi=-g_l+w,\quad \nabla_l\phi=g_l .
```

The axis term is easy to omit. Testing only the two outer hydrogen derivatives will not catch that mistake.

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

q,B = internal(x)
print("q",q,"\nB shape",B.shape)
print("Torsion derivatives, one row per atom\n",B[-1].reshape(4,3))
```

```text
q [1.7763426 2.8156919 1.8708289 1.7104227 1.7976891 1.8151424]
B shape (6, 12)
Torsion derivatives, one row per atom
 [[-0.        -0.        -0.568487 ]
 [ 0.        -0.0795579  0.5985644]
 [-0.         0.6118452  0.1026367]
 [ 0.        -0.5322873 -0.1327141]]
```

## 4 · Check every column, including the periodic seam

Perturb one Cartesian component at a time, measure the two sets of primitives, and wrap the difference of torsions before dividing by twice the step. At a planar trans geometry an ordinary subtraction can report nearly a full turn. The derivative here is a derivative in a local unwrapped chart.

```python
def numerical(z,defs,h=1e-5):
    out = []
    for step in np.eye(z.size).reshape((-1,)+z.shape):
        right = internal(z+h*step,defs)[0]
        left = internal(z-h*step,defs)[0]
        out.append(difference(right,left,defs)/(2*h))
    return np.column_stack(out)

for z in [x,peroxide(180.),peroxide(0.)]:
    A = internal(z)[1]
    errors = np.max(abs(A-numerical(z,chain)),axis=1)
    print("Max errors by row"," ".join(f"{v:.1e}" for v in errors))
    assert errors.max() < 2e-8 and np.linalg.matrix_rank(A)==6
```

```text
Max errors by row 5.3e-12 6.6e-12 5.2e-12 7.3e-12 6.1e-12 1.3e-11
Max errors by row 1.2e-11 6.6e-12 1.2e-11 6.3e-12 7.7e-12 1.3e-11
Max errors by row 1.2e-11 6.6e-12 1.2e-11 6.3e-12 7.7e-12 1.2e-11
```

## 5 · Check that rigid motions vanish

Each translation has the same three-vector in every atom block. An infinitesimal rotation about axis $e$ displaces atom $A$ by $e\times(x_A-x_{\rm center})$. Multiplying either motion by B must produce zero. This test also probes whether the middle-atom torsion terms have the correct signs.

**Experiment.** Select a primitive. Inspect its twelve signed partial derivatives, grouped by atom and axis, and compare a Cartesian finite difference with the corresponding analytic entry. The highlighted bars report how a positive Cartesian displacement changes one internal measurement.

```python
rigid = np.column_stack([np.tile(e,4) for e in np.eye(3)]+[
    np.cross(e,x-x.mean(axis=0)).ravel() for e in np.eye(3)])
print("Rigid rank",np.linalg.matrix_rank(rigid)," max |B R|",abs(B@rigid).max())
np.testing.assert_allclose(B@rigid,0,atol=1e-12)

numeric = numerical(x,chain)
labels = ["OH left","OO","OH right","HOO","OOH","HOOH"]
def inspect_row(row,column):
    j = labels.index(row)
    fig,ax = plt.subplots(figsize=(9,3.5),layout="constrained")
    colors = [sea if v>0 else rust for v in B[j]]
    colors[column] = gold
    ax.bar(np.arange(12),B[j],color=colors)
    ax.axhline(0,color=ink,lw=1)
    for k in [2.5,5.5,8.5]:
        ax.axvline(k,color="#a4b8c0",ls=":",lw=1)
    ax.set_xticks(range(12),[a+" "+b for a in ["H₀","O₁","O₂","H₃"] for b in "xyz"])
    ax.set(title=f"{row}   ·   column {column}    analytic {B[j,column]:+.6f}    FD {numeric[j,column]:+.6f}",
           ylabel="Bohr / bohr" if j<3 else "Radian / bohr")
    return fig

explore(inspect_row,row=widgets.ToggleButtons(options=labels,value="HOOH"),
        column=widgets.IntSlider(min=0,max=11,value=4,description="Column",continuous_update=False))
```

```text
Rigid rank 6  max |B R| 2.100352671861104e-16
```

![Selected Wilson row grouped into Cartesian derivatives for the four atoms with a highlighted column.](../../figures/10-wilson-matrix-1.png)

## 6 · Introduce redundancy and construct the pseudoinverse

Append terminal H–H distance. Seven rows now describe a six-dimensional space of attainable first-order changes. Write the thin singular value decomposition $B=U\Sigma V^T$. The right singular vectors give orthonormal Cartesian directions. Each maps to the corresponding left singular vector times its singular value. Keep the $r$ directions above a relative threshold.

```math
B^+=V_r\Sigma_r^{-1}U_r^T,\quad
P_q=BB^+=U_rU_r^T,\quad
P_x=B^+B=V_rV_r^T .
```

For a requested increment $b$, $B^+b$ is the smallest-norm Cartesian displacement among those minimizing $\lVert B\,dx-b\rVert$. It has no component in the Cartesian null space. A component of $b$ outside the column space of B cannot be realized to first order. The unweighted matrix $G=BB^T$ has nonzero eigenvalues $\sigma_i^2$. In vibrational analysis a mass-weighted Wilson G matrix instead uses $BM^{-1}B^T$.

We invert singular values directly to avoid squaring the condition number in normal equations. The threshold applies to the stated numerical scaling. Changing angular units changes that spectrum.

```python
def inverse(B,rtol=1e-10):
    U,s,Vt = np.linalg.svd(B,full_matrices=False)
    keep = s > s[0]*rtol
    return (Vt[keep].T/s[keep])@U[:,keep].T

redundant = chain+[(0,3)]
qr,Br = internal(x,redundant)
C = inverse(Br)
Pq,Px = Br@C,C@Br
print("Singular values",np.linalg.svd(Br,compute_uv=False))
print("Projector traces",np.trace(Pq),np.trace(Px))
for P in [Pq,Px]:
    np.testing.assert_allclose(P,P.T,atol=1e-12)
    np.testing.assert_allclose(P@P,P,atol=1e-12)
np.testing.assert_allclose(Br@C@Br,Br,atol=1e-12)
assert np.linalg.matrix_rank(Br)==6
```

```text
Singular values [1.7380234 1.5610584 1.4311479 1.2547944 1.1641963 0.8881436 0.       ]
Projector traces 5.999999999999999 5.999999999999999
```

## 7 · Transform gradients by virtual work

A displacement and an energy gradient transform differently. Require $g_x^Tdx=g_q^TBdx$ for every Cartesian displacement. This gives

```math
g_x=B^Tg_q,\qquad g_q=(B^+)^Tg_x
```

for the minimum-norm representative when $g_x$ belongs to the vibrational subspace. With noisy data the reconstructed vector is $P_xg_x$. An internal vector $n$ with $B^Tn=0$ is invisible to all physical displacements. Test two different representatives on an actual RHF/6-31G(d) gradient.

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

gx = electronic(x).nuc_grad_method().kernel().ravel()
gq = C.T@gx
n = np.linalg.svd(Br,full_matrices=False)[0][:,-1]
alternate = gq+.05*n
dx = np.linspace(-.02,.03,12)
print("Minimum norm",gq,"\nAnother representative",alternate)
print("Three virtual works",gx@dx,gq@(Br@dx),alternate@(Br@dx))
np.testing.assert_allclose(Br.T@n,0,atol=1e-12)
np.testing.assert_allclose(Br.T@alternate,gx,atol=2e-6)
assert np.linalg.norm(alternate) > np.linalg.norm(gq)
```

```text
Minimum norm [-0.0188305  0.0471896  0.0311489 -0.0206756 -0.0013016 -0.0106478
  0.0114352]
Another representative [-0.0310771  0.0311715  0.0174724 -0.0463516 -0.02615   -0.0249534
  0.0320519]
Three virtual works 0.0014929188618452798 0.0014929189873143691 0.0014929189873143698
```

## 8 · Worked challenge, change only the H–H distance

Request a longer H–H separation with all six independent internals unchanged. The linearized constraint is inconsistent. The least-squares solution spreads the discrepancy across the seven components. The error must be orthogonal to every attainable increment, hence $B^T(b-BB^+b)=0$.

Plot the requested and projected components in the original bohr and radian convention. This comparison of mixed numerical units defines a metric. It does not imply that an angular change and a bond extension are physically equivalent.

```python
request = np.eye(7)[-1]*.1
projected = Pq@request
unreachable = request-projected
print("Residual norm",np.linalg.norm(unreachable))
np.testing.assert_allclose(Br.T@unreachable,0,atol=1e-12)
assert np.linalg.norm(unreachable) > .01
fig,ax = plt.subplots(figsize=(9,3.5),layout="constrained")
i = np.arange(7)
ax.bar(i-.18,request,.36,color=ink,label="Requested")
ax.bar(i+.18,projected,.36,color=sea,label="First-order projection")
ax.set_xticks(i,labels+["HH"])
ax.set(title="One extra distance creates a compatibility condition",ylabel="Change in bohr or radian")
ax.legend()
show(fig)
```

```text
Residual norm 0.041233319731923096
```

![Requested isolated H–H extension and its projection onto the six attainable internal directions.](../../figures/10-wilson-matrix-2.png)

A linearized projection answers a local question. After a finite displacement the tangent space changes. Chapter 11 recalculates B to recover actual Cartesian coordinates and detects an incompatible target.

## Reading and source map

- [Pulay and Fogarasi, Journal of Chemical Physics 96, 2856 (1992)](https://doi.org/10.1063/1.462844) develops optimization in redundant internal coordinates.
- [Bakken and Helgaker (2002)](https://doi.org/10.1063/1.1515483) discusses redundancy and transformation of derivatives. Compare their construction with our seven-by-twelve test.
- [geomeTRIC implementation](https://github.com/leeping/geomeTRIC/blob/master/geometric/internal.py) · Look for `Distance`, `Angle`, `Dihedral` and `wilsonB`. Check axis conventions before comparing signs.

---

[Cartesian and internal coordinates](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/molecular-optimization/09-molecular-coordinates.md) · [From an internal step to Cartesian atoms](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/molecular-optimization/11-back-transformation.md)