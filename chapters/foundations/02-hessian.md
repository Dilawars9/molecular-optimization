# 02 · What the Hessian tells us

[← 01](../foundations/01-energy-landscapes.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 03](../foundations/03-derivatives.md)  |  Helpful first [01](../foundations/01-energy-landscapes.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/02-hessian.ipynb) · [Notebook](../../notebooks/02-hessian.ipynb)

**A geometry optimization reports a tiny gradient. Is the structure stable?** We will find two structures with nearly vanishing gradients, bent water and planar ammonia. One can lower its energy by moving along a single special direction. We will compute that direction and test both signs by solving the electronic problem again.

This chapter is self-contained. In Colab choose **Runtime → Run all** with a CPU. Knowledge of vector dot products helps. We derive the eigenvalue tests, remove rigid motions explicitly, change isotopes and use the same curvature data to explain slow minimization.

## 1 · Turn a multivariable function into a line

Stack atomic coordinates in the order $x=(x_1,y_1,z_1,x_2,\ldots)^T$. With electronic relaxation understood, define

```math
g_i=\frac{\partial E}{\partial x_i},\qquad
H_{ij}=\frac{\partial g_i}{\partial x_j},\qquad
f(t)=E(x+t p).
```

Differentiate once to obtain $f'(t)=g(x+tp)^T p$. Differentiate each component of $g$ again. At zero this gives

```math
f''(0)=\sum_{ij}p_iH_{ij}p_j=p^THp,\qquad
E(x+p)=E(x)+g^Tp+\tfrac12p^THp+O(\|p\|^3).
```

The remainder estimate assumes bounded third derivatives nearby. At a stationary point the linear term vanishes. For continuous second derivatives, mixed derivatives commute and $H$ is real symmetric. Its orthonormal eigenvectors $v_i$ obey $Hv_i=\lambda_i v_i$. Expand $p=\sum_i c_i v_i$ and use orthogonality to eliminate the cross terms.

```math
p^THp=\sum_i \lambda_i c_i^2,\qquad
\lambda_{\min}\leq\frac{p^THp}{p^Tp}\leq\lambda_{\max}.
```

The quotient is a weighted average. On the allowed internal subspace, all positive curvatures imply a strict local minimum. Mixed signs identify a saddle. Its index counts negative eigenvalues. A zero internal curvature needs more information, as $t^4$ and $-t^4$ show. We must first separate the exact symmetries of an isolated molecule.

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
from scipy.optimize import minimize_scalar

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

## 2 · Obtain a stationary water geometry

Use RHF/6-31G and **bohr** for every Cartesian computation here. Parameterize the two equal OH lengths and the full bond angle by $q=(r,\theta)$ in bohr and radians. Symmetry eliminates the asymmetric stretch gradient along this family. We check stationarity independently in all nine coordinates.

With $s=\sin(\theta/2)$ and $c=\cos(\theta/2)$, the hydrogen rows are $(\pm rs,0,rc)$. The Jacobian columns are their derivatives with respect to $r$ and $\theta$. Differentiating $g_q=B^Tg_x$ once more gives

```math
(H_q)_{ij}=(B^T H_x B)_{ij}
+\sum_k (g_x)_k\frac{\partial^2 x_k}{\partial q_i\partial q_j}.
```

The extra term comes from the changing Jacobian. It vanishes at a fully stationary geometry. A Hessian computed only in these two coordinates could miss an instability perpendicular to this family. We use BFGS as a numerical tool to get the structure, then compute the actual Cartesian Hessian independently.

```python
from scipy.optimize import minimize
from scipy import constants as const
from pyscf.hessian import thermo

def solve(symbols, x):
    mol = gto.M(atom=list(zip(symbols,x)), unit="Bohr", basis="6-31g", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    assert mf.converged
    return mf

def water(q):
    r, t = q
    s, c = np.sin(t/2), np.cos(t/2)
    dr = np.array([[0,0,0],[s,0,c],[-s,0,c]])
    dt = r/2*np.array([[0,0,0],[c,0,-s],[-c,0,-s]])
    return r*dr, np.stack([dr.ravel(),dt.ravel()],axis=1)

def objective(q):
    x, B = water(q)
    w = solve("OHH",x)
    return w.e_tot, B.T @ w.nuc_grad_method().kernel().ravel()

opt = minimize(objective, [1.04/BOHR,np.deg2rad(99.)], jac=True,
               method="BFGS", options={"gtol":1e-7})
x, B = water(opt.x)
w = solve("OHH",x)
g = w.nuc_grad_method().kernel()
print(opt.message, "  evaluations", opt.nfev)
print(f"OH {opt.x[0]*BOHR:.7f} Å   angle {np.rad2deg(opt.x[1]):.5f}°")
print(f"Energy {w.e_tot:.10f} Eh    max |gradient| {abs(g).max():.2e} Eh/bohr")
assert abs(g).max() < 5e-7
```

```text
Optimization terminated successfully.   evaluations 8
OH 0.9496306 Å   angle 111.54537°
Energy -75.9853591764 Eh    max |gradient| 3.11e-09 Eh/bohr
```

## 3 · Decode the four axes of the PySCF Hessian

PySCF stores $T_{AB\alpha\beta}$ with two atom indices followed by two Cartesian axes. Row $3A+\alpha$ and column $3B+\beta$ must contain the same element. Transpose to $(A,\alpha,B,\beta)$ before flattening. A raw reshape can produce a square matrix with incorrect physics. We measure the symmetry defect before averaging the two triangles. The RHF Hessian includes changes in the orbitals through coupled-perturbed Hartree–Fock response.

Check one column independently by displacing the first hydrogen in $x$ and differencing **all nine** components of the analytic gradient. This also verifies the atom order and units.

```python
def matrix(T):
    n = 3*T.shape[0]
    raw = T.transpose(0,2,1,3).reshape(n,n)
    skew = np.max(abs(raw-raw.T))
    print("tensor", T.shape, " matrix", raw.shape, f" max asymmetry {skew:.2e}")
    assert skew < 1e-6
    return (raw+raw.T)/2

T = w.Hessian().kernel()
H = matrix(T)
e = np.eye(9)[3].reshape(3,3)
def grad_at(delta):
    return solve("OHH",x+delta*e).nuc_grad_method().kernel().ravel()

h = 2e-4
column = (grad_at(h)-grad_at(-h))/(2*h)
print("O,H1 coupling block (Eh/bohr²)\n", H[:3,3:6])
print(f"Column error {max(abs(column-H[:,3])):.2e} Eh/bohr²")
print("Raw eigenvalues", np.linalg.eigvalsh(H))
np.testing.assert_allclose(column,H[:,3],atol=3e-6,rtol=0)
```

```text
tensor (3, 3, 3, 3)  matrix (9, 9)  max asymmetry 4.16e-10
O,H1 coupling block (Eh/bohr²)
 [[-0.4125165 -0.        -0.2806335]
 [-0.        -0.        -0.       ]
 [-0.2053839 -0.        -0.2195161]]
Column error 1.05e-07 Eh/bohr²
Raw eigenvalues [-0.        -0.         0.         0.         0.         0.
  0.1991581  0.9340172  1.4284636]
```

## 4 · Which directions should disappear?

Translating every nucleus by the same vector leaves the energy invariant. Differentiating the invariant gradient along this motion gives $Ht=0$. Rotation needs more care. For a rotation generator $\Omega$ applied blockwise, covariance of the gradient gives

```math
g(e^{t\Omega}x)=e^{t\Omega}g(x)
\quad\Longrightarrow\quad H\Omega x=\Omega g(x).
```

Only at stationarity does the right side necessarily vanish. Removing the six numerically smallest eigenvalues can discard a real instability or a very soft vibration. Instead construct the rigid subspace geometrically.

For mass matrix $M=\mathrm{diag}(m_1,m_1,m_1,\ldots)$ define the mass-weighted displacement $y=M^{1/2}\Delta x$. Substituting $\Delta x=M^{-1/2}y$ in the quadratic energy and kinetic energy yields

```math
V^{(2)}=\tfrac12 y^T K y,\quad
K=M^{-1/2}HM^{-1/2},\qquad
T_{\rm kin}=\tfrac12\dot y^T\dot y .
```

Use consistent physical units when evaluating frequencies. Center the geometry at the center of mass. For each Cartesian unit vector $e_j$, stack these three-component blocks for every atom to obtain six columns.

```math
t_{Aj}=\sqrt{m_A}\,e_j,\quad
r_{Aj}=\sqrt{m_A}\left[e_j\times (x_A-x_{\rm cm})\right].
```

For a linear molecule rotation about its axis gives zero displacement. The rigid rank falls to five. A full singular value decomposition of this column matrix gives rigid directions $U$ and the orthogonal complement $Q$. The projector is $QQ^T=I-UU^T$. A reduced basis avoids reintroducing zeros in the diagonalization.

```python
def spaces(xyz, mass):
    center = np.average(xyz,axis=0,weights=mass)
    root = np.sqrt(mass)[:,None]
    trans = [(root*axis).ravel() for axis in np.eye(3)]
    rot = [(root*np.cross(axis,xyz-center)).ravel() for axis in np.eye(3)]
    A = np.column_stack(trans+rot)
    left, sigma, _ = np.linalg.svd(A,full_matrices=True)
    rank = np.count_nonzero(sigma > sigma[0]*1e-10)
    return left[:,:rank], left[:,rank:]

mH, mD, mO = 1.007825, 2.014102, 15.994915  # approximate isotope masses in u
m = np.array([mO,mH,mH])
U, Q = spaces(x,m)
linear = np.array([[0.,0.,0.],[0.,0.,2.],[0.,0.,-2.]])
print("Bent water rigid and vibrational ranks",U.shape[1],Q.shape[1])
print("Linear test structure", [a.shape[1] for a in spaces(linear,m)])
assert Q.shape == (9,3) and spaces(linear,m)[1].shape[1] == 4
np.testing.assert_allclose(U.T@Q,0,atol=1e-12)
np.testing.assert_allclose(Q@Q.T + U@U.T,np.eye(9),atol=1e-12)
```

```text
Bent water rigid and vibrational ranks 6 3
Linear test structure [5, 4]
```

## 5 · From eigenvalues to wavenumbers

Write $y=Qz$. Newton's equation becomes $\ddot z=-Q^TKQz$. Insert $z=v\cos(\omega t)$ to get $Q^TKQv=\omega^2v$ in consistent units. For a negative eigenvalue the time dependence is exponential, conventionally reported as an imaginary frequency.

Each numerical eigenvalue below has units of hartree per bohr squared per unified atomic mass unit. For the positive modes convert to inverse centimeters using the hartree in joules, the bohr radius in meters, the atomic mass constant in kilograms and $c$ in meters per second.

```math
\tilde\nu_i=\frac{1}{2\pi c\,100}
\sqrt{\frac{\lambda_i E_h}{a_0^2 m_u}} .
```

The factor of $2\pi$ converts angular to ordinary frequency. For plotting we attach a minus sign to the magnitude of imaginary modes. The Cartesian mode columns $L=M^{-1/2}QV$ satisfy $L^TML=I$. Their overall signs are arbitrary.

```python
Eh = const.physical_constants["Hartree energy"][0]
a0 = const.physical_constants["Bohr radius"][0]
factor = np.sqrt(Eh/(a0**2*const.u))/(2*np.pi*const.c*100)

def modes(xyz, mass, hess):
    U, Q = spaces(xyz,mass)
    inv = np.repeat(mass**(-.5),3)
    K = inv[:,None]*hess*inv[None,:]
    lam, V = np.linalg.eigh(Q.T@K@Q)
    L = inv[:,None]*(Q@V)
    wn = factor*np.sign(lam)*np.sqrt(abs(lam))
    np.testing.assert_allclose(L.T@(np.repeat(mass,3)[:,None]*L),
                               np.eye(len(lam)),atol=1e-12)
    return lam, L, wn

lam, L, wn = modes(x,m,H)
def compare(mass):
    ref = thermo.harmonic_analysis(w.mol,T,mass=mass)["freq_wavenumber"]
    got = modes(x,mass,H)[2]
    print("ours",got.round(2)," PySCF",ref.real.round(2),"cm⁻¹")
    np.testing.assert_allclose(got,ref,atol=.03,rtol=0)
    return got

assert np.all(lam > 0)
light = compare(m)
heavy = compare(np.array([mO,mD,mD]))
print("D₂O / H₂O", (heavy/light).round(4), "  fixed O estimate", round(np.sqrt(mH/mD),4))
print("Force constants in the mode basis\n",L.T@H@L)
```

```text
ours [1737.01 3988.5  4145.43]  PySCF [1737.01 3988.5  4145.43] cm⁻¹
ours [1276.18 2864.21 3046.29]  PySCF [1276.18 2864.21 3046.29] cm⁻¹
D₂O / H₂O [0.7347 0.7181 0.7349]   fixed O estimate 0.7074
Force constants in the mode basis
 [[0.1141815 0.        0.       ]
 [0.        0.6020203 0.       ]
 [0.        0.        0.6503263]]
```

The electronic Hessian is unchanged under this isotope substitution within the clamped-nuclei model. The inertia and mass-weighted coordinates change. A fixed oxygen with a vibrating isolated hydrogen would suggest a ratio near $1/\sqrt{2}$. Oxygen moves and the motions are coupled, so each mode has its own shift. These are unscaled harmonic predictions at a small basis RHF level. Anharmonic fundamentals and experimental spectra are different observables.

## 6 · Move the atoms and identify the mode

**Experiment.** Select a mode and sweep the signed amplitude through zero. The gray bonds mark equilibrium. The largest atomic displacement is set in Å for visibility. Read both OH distances and the angle to distinguish a bend, a symmetric stretch and an asymmetric stretch. A change in the sign convention of an eigensolver reverses the slider direction only.

```python
def mode_view(mode, amplitude):
    j = mode-1
    u = L[:,j].reshape(3,3)
    origin = x*BOHR
    moved = origin + amplitude*u/np.linalg.norm(u,axis=1).max()
    bonds = moved[1:]-moved[0]
    r = np.linalg.norm(bonds,axis=1)
    angle = np.rad2deg(np.arccos(np.clip(bonds[0]@bonds[1]/r.prod(),-1,1)))
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for pts, color, style in [(origin,"#adbcca","--"),(moved,ink,"-")]:
        ax.plot(*pts[[1,0,2]][:,[0,2]].T,color=color,ls=style,lw=3)
        ax.scatter(pts[:,0],pts[:,2],s=220,c=color,zorder=3)
    for row, atom, color in zip(moved,"OHH",[rust,sea,sea]):
        ax.scatter(row[0],row[2],s=480,c=color,zorder=4)
        ax.text(row[0],row[2],atom,color="white",ha="center",va="center",zorder=5)
    ax.set(xlim=(-1.22,1.22),ylim=(-.48,1.16),aspect="equal",
           xlabel=f"OH {r[0]:.3f} and {r[1]:.3f} Å     angle {angle:.1f}°",
           title=f"Mode {mode}   ·   {wn[j]:.1f} cm⁻¹")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["left","bottom"]].set_visible(False)
    ids = np.arange(1,4)
    bx.axvspan(mode-.43,mode+.43,color="#e9eff3")
    bx.bar(ids-.17,light,.34,color=sea,label="H₂O")
    bx.bar(ids+.17,heavy,.34,color=gold,label="D₂O")
    bx.set(xticks=ids,xlabel="Mode in ascending order",ylabel="Wavenumber (cm⁻¹)",
           title="Same potential, different masses")
    bx.legend(loc="upper left")
    return fig

explore(mode_view, mode=widgets.ToggleButtons(options=[1,2,3],description="Mode"),
        amplitude=widgets.FloatSlider(min=-.22,max=.22,step=.01,value=.16,
                                      description="Shift / Å",continuous_update=False))
```

![Equilibrium and displaced water with OH distances and angle, beside H2O and D2O frequencies.](../../figures/02-hessian-1.png)

## 7 · Why a stiff direction can slow an optimizer

Consider only the quadratic model in mass-weighted normal coordinates $z$. Define $\Lambda$ as the diagonal matrix of positive eigenvalues. A fixed gradient step gives

```math
q(z)=\tfrac12 z^T\Lambda z,\quad
z_{k+1}=z_k-\alpha\Lambda z_k,\quad
z_{i,k}=(1-\alpha\lambda_i)^k z_{i,0}.
```

Every component shrinks only when $0\lt\alpha\lt2/\lambda_{\max}$. To minimize the worst contraction, equate the absolute factors of the softest and stiffest modes with opposite signs. Solving gives

```math
\alpha_*=\frac{2}{\lambda_{\min}+\lambda_{\max}},\quad
\rho_*=\frac{\kappa-1}{\kappa+1},\qquad
\kappa=\frac{\lambda_{\max}}{\lambda_{\min}} .
```

Use our actual water eigenvalues. One overly large step length amplifies the stiffest component. An inverse-curvature scaling would remove the anisotropy in this exact quadratic. This condition number depends on the choice of coordinates and metric.

```python
condition = lam[-1]/lam[0]
best = 2/(lam[-1]+lam[0])
print(f"Condition {condition:.3f}   best worst-case factor {(condition-1)/(condition+1):.4f}")
fig, ax = plt.subplots(figsize=(8,3.4),layout="constrained")
steps = np.arange(25)
for alpha, label, color in [(1/lam[-1],"1 / stiffest",gold),
                            (best,"Balanced",sea),(2.12/lam[-1],"Beyond stability",rust)]:
    Z = (1-alpha*lam)**steps[:,None]  # start with equal unit amplitudes
    energy = .5*(Z**2)@lam
    ax.semilogy(steps,energy/energy[0],color=color,label=label)
ax.set(title="Local water model   ·   fixed gradient steps",
       xlabel="Iteration",ylabel="Energy / initial energy")
ax.legend()
show(fig)
```

```text
Condition 5.696   best worst-case factor 0.7013
```

![Quadratic-model energy on a log scale for three step lengths using the three water eigenvalues.](../../figures/02-hessian-2.png)

## 8 · Find a stationary point that fails the minimum test

Arrange three identical hydrogens at 120° intervals in the plane of N. In this symmetry the only allowed totally symmetric internal gradient changes the common radius. Optimize it and check the full gradient to ensure the plane really is stationary. Reuse the same mass projection and count negative curvatures with a numerical tolerance. This tolerance is appropriate to the well-separated eigenvalues here. A floppy system would need a convergence study.

```python
def planar(radius):
    phi = np.arange(3)*2*np.pi/3
    return np.vstack([np.zeros(3), radius*np.column_stack(
        [np.cos(phi),np.sin(phi),np.zeros(3)])])

search = minimize_scalar(lambda r: solve("NHHH", planar(r)).e_tot,
                         bounds=(1.6,2.2),method="bounded",options={"xatol":1e-8})
assert search.success and 1.61 < search.x < 2.19
xp = planar(search.x)
p = solve("NHHH",xp)
gp = abs(p.nuc_grad_method().kernel()).max()
Hp = matrix(p.Hessian().kernel())
mp = np.array([14.003074,mH,mH,mH])
lp, Lp, wp = modes(xp,mp,Hp)
print(f"Planar NH {search.x*BOHR:.6f} Å    max |g| {gp:.2e} Eh/bohr")
print("Projected eigenvalues",lp)
print("Signed wavenumbers (cm⁻¹)",wp.round(2))
print("Unstable mode, rows N H H H\n",Lp[:,0].reshape(4,3))
assert gp < 1e-6 and (lp < -1e-6).sum()==1 and min(lp[1:]) > 1e-6
```

```text
tensor (4, 4, 3, 3)  matrix (12, 12)  max asymmetry 1.13e-11
Planar NH 0.986404 Å    max |g| 3.34e-08 Eh/bohr
Projected eigenvalues [-0.0068124  0.1183258  0.1183258  0.555488   0.624586   0.624586 ]
Signed wavenumbers (cm⁻¹) [-424.28 1768.25 1768.25 3831.26 4062.57 4062.57]
Unstable mode, rows N H H H
 [[-0.        -0.        -0.1126103]
 [ 0.         0.         0.5215491]
 [ 0.         0.         0.5215491]
 [ 0.        -0.         0.5215491]]
```

## 9 · Follow the unstable mode and test the prediction

Normalize the first Cartesian mode to Euclidean unit length $d$. A scalar $s$ in bohr then measures the norm of the entire Cartesian change. Its curvature is $d^THd$. It differs numerically from the mass-weighted eigenvalue because of this renormalization. Compare the quadratic prediction with recomputed energies at both signs.

```python
d = Lp[:,0]/np.linalg.norm(Lp[:,0])
s = np.linspace(-.65,.65,27)
change = np.array([solve("NHHH",xp+t*d.reshape(4,3)).e_tot-p.e_tot for t in s])
quadratic = .5*(d@Hp@d)*s**2
mid = len(s)//2
print("Adjacent energy changes (mEh)",1000*change[[mid-1,mid+1]])
assert max(change[mid-1],change[mid+1]) < 0
fig, ax = plt.subplots(figsize=(8,3.7),layout="constrained")
ax.plot(s*BOHR,change*1e3,"o-",ms=4,color=sea,label="Recomputed RHF")
ax.plot(s*BOHR,quadratic*1e3,"--",color=rust,label="Local quadratic")
ax.scatter(0,0,color=ink,zorder=4,s=54)
ax.set(title="Ammonia   ·   the planar structure is unstable",
       xlabel="Signed displacement along umbrella mode (Å)",ylabel="Relative to planar NH₃ (mEh)")
ax.legend()
show(fig)
```

```text
Adjacent energy changes (mEh) [-0.0101793 -0.0101793]
```

![Symmetric energy descent on both sides of planar ammonia along its unstable umbrella motion.](../../figures/02-hessian-3.png)

Energy decreases in both directions near the origin. The other five internal directions have positive curvature. Planar ammonia is an index-one saddle on this surface. This straight displacement holds the other mode amplitudes fixed. Determining a relaxed inversion barrier would require optimizing both pyramidal structures. Establishing the connected minima of an arbitrary saddle calls for a reaction-path calculation.

## 10 · Worked challenge, catch a plausible indexing mistake

Suppose a colleague flattens the four axes directly and then symmetrizes the result. Could an eigenvalue routine report believable numbers? Symmetrization forces real eigenvalues even for the wrong arrangement. Compare the physically measured column to the two candidates.

```python
wrong = T.reshape(9,9)
wrong = (wrong+wrong.T)/2
print(f"Correct max column error {max(abs(H[:,3]-column)):.3e}")
print(f"Wrong max column error   {max(abs(wrong[:,3]-column)):.3e}")
assert max(abs(wrong[:,3]-column)) > .01
```

```text
Correct max column error 1.050e-07
Wrong max column error   4.436e-01
```

**Diagnosis.** A symmetry check alone cannot establish the meaning of a matrix. The displaced-gradient experiment ties a physical movement of one nucleus to a specific column. Chapter 03 asks how to choose its step size and how to verify the gradient itself.

## Reading and source map

- [PySCF RHF Hessian](https://pyscf.org/_modules/pyscf/hessian/rhf.html) · Start at `hess_elec` and follow `solve_mo1` to see where orbital response enters the second derivative.
- [PySCF vibrational analysis](https://pyscf.org/_modules/pyscf/hessian/thermo.html) · Inspect `harmonic_analysis` and `_get_TR`. Compare the implementation's projector with our full SVD complement.
- [NIST fundamental physical constants](https://physics.nist.gov/cuu/Constants/) and [isotopic masses](https://physics.nist.gov/PhysRefData/Compositions/index.html) · Our conversion uses SciPy constants and explicitly rounded masses.
- [Nocedal and Wright, Numerical Optimization](https://doi.org/10.1007/978-0-387-40065-5), chapters 2–3, develops curvature tests and convergence of descent methods.

---

[Reading a molecular energy landscape](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/foundations/01-energy-landscapes.md) · [Computing and checking derivatives](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/foundations/03-derivatives.md)