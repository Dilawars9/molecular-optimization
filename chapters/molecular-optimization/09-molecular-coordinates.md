# 09 · Cartesian and internal coordinates

[← 08](../classical-optimization/08-trust-regions.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 10](../molecular-optimization/10-wilson-matrix.md)  |  Helpful first [01](../foundations/01-energy-landscapes.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/09-molecular-coordinates.ipynb) · [Notebook](../../notebooks/09-molecular-coordinates.ipynb)

**What does it mean to rotate a single bond while keeping everything else fixed?** We will construct hydrogen peroxide from six numbers, recover those numbers from Cartesian coordinates, rotate the molecule as a whole, and finally rotate one OH group about the O–O axis. Only the last operation should change the electronic energy.

Run all cells on a CPU. The geometry routines are written here. PySCF supplies RHF/6-31G(d) energies and a gradient. Angles inside the mathematics are radians. For readability our geometry builder accepts degrees and Å and returns Cartesian coordinates in bohr.

## 1 · Count the independent variables

Write the four rows of $X$ in atom order H₀, O₁, O₂, H₃. There are twelve Cartesian entries. Three translations move every nucleus together. For a nonlinear molecule three independent infinitesimal rotations also leave distances unchanged. Removing these six freedoms leaves six shape coordinates. More generally a nonlinear isolated molecule with $N$ atoms has $3N-6$ internal degrees of freedom. A linear molecule loses only two rotational directions.

Let $R$ be a proper orthogonal matrix and $t$ a translation. The difference of any transformed pair is $R(x_i-x_j)$, so its squared length is unchanged.

```math
\lVert Rx_i+t-(Rx_j+t)\rVert^2=(x_i-x_j)^TR^TR(x_i-x_j).
```

A distance cannot distinguish a structure from its mirror image. Our signed dihedral also needs an orientation convention. A proper rotation has determinant +1 and preserves the scalar triple product. Reflection reverses it.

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
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
```

## 2 · Define a right-handed molecular frame

Use $r,d,s$ for the first OH, OO and second OH distances. Let $\alpha$ and $\beta$ be the two HOO angles. Position O₁ at the origin and O₂ on positive x. Choose the first H in the xy plane with positive y. A positive torsion $\phi$ rotates the second OH arm from y toward z around the O₁→O₂ axis.

```math
\begin{aligned}
x_1&=(0,0,0),\qquad x_2=(d,0,0),\\
x_0&=(r\cos\alpha,r\sin\alpha,0),\\
x_3&=(d-s\cos\beta,s\sin\beta\cos\phi,s\sin\beta\sin\phi).
\end{aligned}
```

The minus sign in the final x component follows from measuring the second angle from the **reverse** OO direction. At zero torsion the H atoms lie on the same side. At 180° they lie on opposite sides. The starting dimensions below are convenient test inputs. We will relax them later.

```python
def peroxide(phi=110., lengths=(.97,1.46,.97), bends=(100.,100.)):
    r,d,s = np.array(lengths)/BOHR
    a,b,t = np.deg2rad([*bends,phi])
    return np.array([[r*np.cos(a),r*np.sin(a),0.],
                     [0.,0.,0.],[d,0.,0.],
                     [d-s*np.cos(b),s*np.sin(b)*np.cos(t),s*np.sin(b)*np.sin(t)]])

x = peroxide()
print("Rows H O O H in Å\n",x*BOHR)
print("Terminal H separation (Å)",np.linalg.norm(x[3]-x[0])*BOHR)
```

```text
Rows H O O H in Å
 [[-0.1684387  0.9552635  0.       ]
 [ 0.         0.         0.       ]
 [ 1.46       0.         0.       ]
 [ 1.6284387 -0.3267194  0.8976541]]
Terminal H separation (Å) 2.382862059327463
```

## 3 · Recover distances, bends and a signed torsion

For two nonzero arms $a,b$, compute their angle using both sine and cosine information. The common length factor cancels in the two-argument arctangent.

```math
\theta=\mathrm{atan2}(\lVert a\times b\rVert,a^Tb).
```

For the torsion let $e$ be the unit vector from O₁ to O₂. Project the outer arms $a=x_0-x_1$ and $b=x_3-x_2$ perpendicular to it. Normalize the projections to get $U,V$. Then

```math
P=I-ee^T,\qquad U=Pa/\lVert Pa\rVert,\qquad V=Pb/\lVert Pb\rVert,
```

```math
\cos\phi=U^TV,\qquad \sin\phi=e^T(U\times V),\qquad
\phi=\mathrm{atan2}(\sin\phi,\cos\phi).
```

The sign follows the right-hand rule. Replacing atan2 by arccos would fold the negative branch onto the positive one. A vanishing projection makes the torsion undefined. Reject that geometry rather than silently returning zero.

```python
def direction(v):
    norm = np.linalg.norm(v)
    if norm < 1e-10:
        raise ValueError("A required direction is undefined")
    return v/norm

def bend(a,b):
    a,b = direction(a),direction(b)
    return np.arctan2(np.linalg.norm(np.cross(a,b)),a@b)

def measure(x):
    a,c,b = x[0]-x[1],x[2]-x[1],x[3]-x[2]
    e = direction(c)
    U = direction(a-e*(a@e))
    V = direction(b-e*(b@e))
    phi = np.arctan2(e@np.cross(U,V),U@V)
    return np.array([np.linalg.norm(a),np.linalg.norm(c),np.linalg.norm(b),
                     bend(a,c),bend(b,-c),phi])

def readable(q):
    return np.r_[q[:3]*BOHR,np.rad2deg(q[3:])]

for t in [-170,-35,0,110,179]:
    values = readable(measure(peroxide(t,(.95,1.49,1.),(96.,104.))))
    print(values)
    np.testing.assert_allclose(values,[.95,1.49,1.,96.,104.,t],atol=1e-10,rtol=0)
```

```text
[   0.95    1.49    1.     96.    104.   -170.  ]
[  0.95   1.49   1.    96.   104.   -35.  ]
[  0.95   1.49   1.    96.   104.     0.  ]
[  0.95   1.49   1.    96.   104.   110.  ]
[  0.95   1.49   1.    96.   104.   179.  ]
```

## 4 · Prove the frame is arbitrary with an electronic calculation

Generate an orthogonal matrix by QR factorization and correct its handedness. Our code stores vectors as rows, so it multiplies by the transpose on the right. A translation in bohr and a proper rotation must leave the measured coordinates and total energy invariant. The gradient transforms as a vector at each center. Use an asymmetric geometry to make accidental atom swaps easier to catch.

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

x = peroxide(82.,(.96,1.47,.99),(97.,103.))
R,_ = np.linalg.qr(np.random.default_rng(17).normal(size=(3,3)))
R[:,0] *= np.sign(np.linalg.det(R))
moved = x@R.T+np.array([1.1,-.5,2.])
m0,m1 = electronic(x),electronic(moved)
g0,g1 = m0.nuc_grad_method().kernel(),m1.nuc_grad_method().kernel()
print(f"Energy change {m1.e_tot-m0.e_tot:+.3e} Eh")
print(f"Largest rotated gradient discrepancy {abs(g1-g0@R.T).max():.3e} Eh/bohr")
np.testing.assert_allclose(measure(moved),measure(x),atol=1e-12)
assert abs(m1.e_tot-m0.e_tot) < 1e-8 and abs(g1-g0@R.T).max() < 3e-6
```

```text
Energy change -2.558e-13 Eh
Largest rotated gradient discrepancy 1.065e-14 Eh/bohr
```

## 5 · Separate periodicity from a real discontinuity

The same dihedral has infinitely many numerical representatives separated by $2\pi$. To calculate a local change between angles use the principal signed difference

```math
\delta\phi=\mathrm{atan2}[\sin(\phi_b-\phi_a),\cos(\phi_b-\phi_a)].
```

From +179° to −179° the shortest step is +2°. Exactly at half a turn the two directions tie. For an extended trajectory this local rule requires sampling finely enough to avoid missing a rotation larger than half a turn between samples.

```python
def wrap(angle):
    return np.arctan2(np.sin(angle),np.cos(angle))

sweep = np.arange(150.,212.,2.)
principal = np.array([measure(peroxide(t))[-1] for t in sweep])
continuous = principal[0]+np.r_[0,np.cumsum(wrap(np.diff(principal)))]
print("Naive and wrapped steps in degrees",-179-179,np.rad2deg(wrap(np.deg2rad(-358))))
np.testing.assert_allclose(np.rad2deg(continuous),sweep,atol=1e-10)
fig,ax = plt.subplots(figsize=(8.2,3.3),layout="constrained")
ax.plot(sweep,np.rad2deg(continuous),color=sea,label="Accumulated local changes")
ax.plot(sweep,np.rad2deg(principal),"o",color=rust,ms=4,label="Principal value")
ax.axvline(180,color=ink,ls=":",lw=1)
ax.set(title="One smooth rotation across the branch cut",xlabel="Imposed angle (degrees)",
       ylabel="Recovered angle (degrees)")
ax.legend(loc="center left",fontsize=8)
show(fig)
```

```text
Naive and wrapped steps in degrees -358 1.9999999999999918
```

![Principal torsions and a continuous reconstruction across 180 degrees.](../../figures/09-molecular-coordinates-1.png)

## 6 · Scan a real torsion

Return to the symmetric input lengths and angles of section 2. At each torsion let the **electrons** relax self-consistently while holding all five remaining shape parameters fixed. This is a rigid scan. The energy of the relaxed molecular geometry at that same torsion can be lower. Chapter 13 will measure the difference.

**Experiment.** Move between equal positive and negative angles. View the molecule along the OO axis with the y coordinate horizontal and z vertical. The oxygens overlap at the origin in this projection. The radial lines locate the two H projections. The energy panel uses precomputed values only. The vertical zero is the lowest sampled energy, with no zero-point correction.

```python
angles = np.arange(-180,181,10)
E = np.array([electronic(peroxide(t)).e_tot for t in angles])
rel = 1000*(E-E.min())
print("Sampled minimum at |φ| =",abs(angles[E.argmin()]),"degrees")
print("Cis and trans offsets (mEh)",rel[angles==0][0],rel[-1])
np.testing.assert_allclose(E,E[::-1],rtol=0,atol=1e-8)

def rotate(index):
    angle = angles[index]
    pos = peroxide(angle)*BOHR
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.9),layout="constrained")
    ax.add_patch(plt.Circle((0,0),np.linalg.norm(pos[0,1:]),fill=False,color="#b5c9d6",ls="--"))
    for j,color,label in [(0,ink,"H₀"),(3,sea,"H₃")]:
        y,z = pos[j,1:]
        ax.plot([0,y],[0,z],color=color,lw=3)
        ax.scatter(y,z,color=color,s=100)
        if angle!=0 or j==0:
            ax.text(1.21*y,1.21*z,"H₀, H₃" if angle==0 else label,ha="center",va="center")
    ax.scatter(0,0,color=rust,s=240,zorder=4)
    ax.set(aspect="equal",xlim=(-1.4,1.4),ylim=(-1.4,1.4),title=f"Along O–O   ·   {angle}°")
    ax.axis("off")
    bx.plot(angles,rel,".-",color=ink)
    bx.scatter(angle,rel[index],color=gold,s=90,zorder=4)
    bx.set(title=f"Rigid scan   ·   {rel[index]:.3f} mEh",xlabel="H–O–O–H (degrees)",
           ylabel="Above grid minimum (mEh)",xticks=[-180,-90,0,90,180])
    return fig

explore(rotate,index=widgets.IntSlider(min=0,max=len(angles)-1,value=26,
               description="Scan point",continuous_update=False))
```

```text
Sampled minimum at |φ| = 120 degrees
Cis and trans offsets (mEh) 16.385076450717406 1.1101665398314253
```

![End-on view of peroxide with the selected angle marked on a rigid RHF torsional energy scan.](../../figures/09-molecular-coordinates-2.png)

## 7 · Derive a generalized force from the geometry builder

During this particular rigid scan only the last H moves. The derivative of its position is a cross product with the unit axis. For a change in **radians**,

```math
\frac{dx_3}{d\phi}=e\times(x_3-x_2),\qquad
\frac{dE}{d\phi}=g_3^T[e\times(x_3-x_2)].
```

The torque about the axis is the negative of this derivative. A calculation per degree introduces a factor $\pi/180$. Use a centered energy difference on the same asymmetric geometry from section 4. A common error is to compare this slope with the symmetric scan above.

```python
def path(t):
    return electronic(peroxide(np.rad2deg(t),(.96,1.47,.99),(97.,103.))).e_tot

t,h = np.deg2rad(82.),1e-4
axis = direction(x[2]-x[1])
analytic = g0[3]@np.cross(axis,x[3]-x[2])
numerical = (path(t+h)-path(t-h))/(2*h)
print(f"Analytic {analytic:+.8f}   numerical {numerical:+.8f} Eh/radian")
print(f"Torque {-analytic:+.8f} Eh/radian")
assert abs(analytic-numerical) < 2e-6
```

```text
Analytic -0.00776278   numerical -0.00776278 Eh/radian
Torque +0.00776278 Eh/radian
```

## 8 · Worked challenge, can all six distances recover the torsion?

For four labeled atoms there are six pair distances. Reflect the last z coordinate through the plane of the other three atoms. The pair distances remain unchanged. A signed torsion, however, distinguishes these mirror-related geometries.

At a planar geometry every pair difference lies in the plane. Its dot product with a first-order out-of-plane displacement is zero. The distance-only Jacobian therefore misses an infinitesimal bending direction even if the number of coordinates looks sufficient.

```python
def distances(x):
    i,j = np.triu_indices(4,1)
    return np.linalg.norm(x[i]-x[j],axis=1)

mirror = x*np.array([1.,1.,-1.])
np.testing.assert_allclose(distances(x),distances(mirror),atol=1e-12)
print("Two signed torsions",np.rad2deg([measure(x)[-1],measure(mirror)[-1]]))
planar = peroxide(0.)
modes = np.eye(12).reshape(12,4,3)
def distance_rank(z):
    D = np.column_stack([(distances(z+h*v)-distances(z-h*v))/(2*h) for v in modes])
    return np.linalg.matrix_rank(D,tol=1e-7)
print("Ranks at skew and planar structures",distance_rank(x),distance_rank(planar))
assert (distance_rank(x),distance_rank(planar))==(6,5)
```

```text
Two signed torsions [ 82. -82.]
Ranks at skew and planar structures 6 5
```

The rank loss is local. The mirror ambiguity is global. Chapter 10 separates these two issues when constructing the Wilson matrix.

## Reading and source map

- [Bakken and Helgaker, Journal of Chemical Physics 117, 9160 (2002)](https://doi.org/10.1063/1.1515483) discusses primitive coordinates, linear dependencies and molecular geometry optimization.
- [Senent et al., hydrogen peroxide roto-torsional levels](https://doi.org/10.1016/S1386-1425(99)00267-X) puts the torsional coordinate in a spectroscopic setting. The present rigid RHF curve is a separate teaching calculation.
- [geomeTRIC coordinate conventions](https://geometric.readthedocs.io/en/latest/how-it-works.html) and [PySCF gradient source](https://pyscf.org/_modules/pyscf/grad/rhf.html) connect geometry definitions to the electronic derivative.

---

[Trust regions and the hard case](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/classical-optimization/08-trust-regions.md) · [The Wilson B matrix and redundant coordinates](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/molecular-optimization/10-wilson-matrix.md)