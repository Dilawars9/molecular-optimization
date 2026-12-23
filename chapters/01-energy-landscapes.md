# 01 · Reading a molecular energy landscape

[Learning guide](https://github.com/Dilawars9/molecular-optimization#learning-guide) · [Full chapter](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/01-energy-landscapes.md) · [Notebook](https://github.com/Dilawars9/molecular-optimization/blob/main/notebooks/01-energy-landscapes.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/01-energy-landscapes.ipynb)

**At an H–H distance of 1.0 Å, should the atoms come closer or move apart?** Answer it three ways. Read a calculated energy curve, differentiate a fitted potential, then evaluate a nuclear gradient. Finally, move to water, where a shorter bond and a smaller angle describe different directions.

You will need matrix multiplication, a first derivative and basic Python. We build the rest here. In Colab choose **Runtime → Run all** on a CPU. The two-dimensional grid involves 143 separate electronic calculations. All geometries are generated here. No downloaded molecular data are needed.

## 1 · Decide what is being optimized

For fixed nuclear positions $X$ and nuclear charges $Z_A$, the nonrelativistic clamped-nuclei energy in atomic units is

```math
E(X)=\min_{\langle\Psi|\Psi\rangle=1}
\langle\Psi|\hat H_{\rm el}(X)|\Psi\rangle
+\sum_{A \lt B}\frac{Z_A Z_B}{R_{AB}},
```

```math
\hat H_{\rm el}=-\frac12\sum_i\nabla_i^2
-\sum_{iA}\frac{Z_A}{|\mathbf r_i-\mathbf R_A|}
+\sum_{i \lt j}\frac{1}{r_{ij}}.
```

Here the minimum is within the chosen electronic sector. We neglect nuclear kinetic energy and choose a finite orbital basis. In restricted Hartree–Fock (RHF) the trial function is a single closed-shell determinant. Full configuration interaction (FCI) allows all determinants of the specified electron counts in that basis. Both give an **inner** electronic problem for each geometry. The **outer** problem changes $X$ and asks what happens to that converged energy. Branch changes and failed electronic convergence can invalidate a smooth local picture.

In a real atomic orbital (AO) basis with overlap $S$, canonical orbitals satisfy $C^TSC=I$. With two electrons per occupied orbital, summing the occupied spatial densities gives $D=2C_o C_o^T$. For chemists' two-electron integrals, define

```math
J_{\mu\nu}=\sum_{\lambda\sigma}D_{\lambda\sigma}(\mu\nu|\lambda\sigma),
\qquad
K_{\mu\nu}=\sum_{\lambda\sigma}D_{\lambda\sigma}(\mu\lambda|\nu\sigma).
```

The mean field is $G=J-K/2$. Each interacting pair occurs twice when summing the mean field over electrons. Correct this counting and add nuclear repulsion to get

```math
E_{\rm RHF}=\mathrm{Tr}(Dh)+\tfrac12\mathrm{Tr}(DG)+E_{\rm nuc}.
```

We will reconstruct this number first. $h$ is the one-electron kinetic plus electron–nuclear attraction matrix. Distances passed to our hydrogen helper are in Å. PySCF reports energy in hartree and Cartesian gradients in hartree per bohr.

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

## 2 · Rebuild one point on the surface

Place the first atom at the origin and the second at $(0,0,R)$. Keep the orbital basis fixed in type throughout a scan. Its centers still follow the atoms. The electron count is $\mathrm{Tr}(DS)$ because AOs overlap. For this geometry the nuclear repulsion is exactly one divided by the separation in bohr.

```python
from pyscf import fci
from functools import lru_cache

def rhf(atoms, basis="cc-pvdz"):
    mol = gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"SCF failed at {atoms}")
    return mf

def hydrogen(R):
    return rhf([("H", (0,0,0)), ("H", (0,0,R))])

mf = hydrogen(1.0)
Cocc = mf.mo_coeff[:, mf.mo_occ > 0]
D = 2 * Cocc @ Cocc.T
J, K = mf.get_jk(dm=D)
terms = np.array([np.trace(D @ mf.get_hcore()), 0.5*np.trace(D @ (J-K/2)),
                  mf.mol.energy_nuc()])
print("Cocc, D", Cocc.shape, D.shape)
print("one-electron, electron pair, nuclei (Eh)", terms)
print("sum and PySCF (Eh)", terms.sum(), mf.e_tot)
np.testing.assert_allclose(np.trace(D @ mf.get_ovlp()), 2, atol=1e-10)
np.testing.assert_allclose(terms.sum(), mf.e_tot, atol=1e-10, rtol=0)
```

```text
Cocc, D (10, 1) (10, 10)
one-electron, electron pair, nuclei (Eh) [-2.2085745  0.5792436  0.5291772]
sum and PySCF (Eh) -1.100153764878411 -1.100153764878411
```

## 3 · Change the electronic ansatz and keep the geometry

Construct both curves point by point. The FCI driver built from the SCF object includes the nuclear term in its returned total. Adding that term twice would tilt the curve. Since the RHF determinant lies in the FCI space, the lowest FCI energy cannot exceed RHF at the same geometry, within solver accuracy.

Our dissociation reference is two independently calculated doublet H atoms. PySCF uses `spin = N_alpha - N_beta`. For one electron there is no pair interaction. Compare to this reference before fitting a well depth. A finite separation still has residual interaction and basis sharing.

```python
atom = gto.M(atom="H 0 0 0", spin=1, basis="cc-pvdz", verbose=0)
H = scf.UHF(atom).run()
assert H.converged
limit = 2 * H.e_tot

@lru_cache(None)
def energies(R):
    ref = hydrogen(float(R))
    ci = fci.FCI(ref)
    ci.conv_tol = 1e-12
    total, vector = ci.kernel()
    assert ci.converged
    return np.array([ref.e_tot, total])

grid = np.unique(np.r_[np.linspace(.47, 1.35, 37), np.linspace(1.4, 4, 27)])
er, ec = np.array([energies(r) for r in grid]).T
assert np.all(ec <= er + 1e-9)
print("2 E(H) =", round(limit, 9), "Eh")
print(" R / Å        RHF / Eh        FCI / Eh      gap / mEh")
for r in [.6, .75, 1., 2., 4.]:
    a, b = energies(r)
    print(f"{r:6.2f}  {a:14.8f}  {b:14.8f}  {1e3*(a-b):12.4f}")
```

```text
2 E(H) = -0.998556807 Eh
 R / Å        RHF / Eh        FCI / Eh      gap / mEh
  0.60     -1.10689248     -1.13917329       32.2808
  0.75     -1.12874313     -1.16359356       34.8504
  1.00     -1.10015376     -1.14007348       39.9197
  2.00     -0.92190859     -1.01759411       95.6855
  4.00     -0.78219821     -0.99860619      216.4080
```

At large separation the doubly occupied bonding orbital contains unwanted ionic terms. If $a,b$ are well-separated normalized atomic functions, the spatial product of two bonding orbitals approaches

```math
\tfrac12[a(1)a(2)+a(1)b(2)+b(1)a(2)+b(1)b(2)].
```

The first and last terms put both electrons on one center. Subtracting the corresponding antibonding product cancels those terms. FCI can mix these configurations. An optimizer can solve the restricted problem very accurately and still describe dissociation poorly.

Find each minimum with a bounded one-dimensional search. The grid locates the well, while the search evaluates new geometries inside it. We will explain step selection in later chapters.

```python
def well(column):
    opt = minimize_scalar(lambda r: energies(r)[column], bounds=(.58, .95),
                          method="bounded", options={"xatol": 1e-8})
    assert opt.success and .59 < opt.x < .94
    return opt.x, opt.fun

rr, Emin_r = well(0)
re, Emin = well(1)
De = limit - Emin
print(f"RHF minimum {rr:.6f} Å    FCI minimum {re:.6f} Å    FCI De {De:.6f} Eh")
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.55), layout="constrained",
                             width_ratios=[1.55, 1])
ax.axhline(0, color=ink, ls=":", lw=1.2, label="Two H atoms")
for e, name, color in [(er,"RHF",rust),(ec,"FCI",sea)]:
    ax.plot(grid, 1000*(e-limit), color=color, label=name)
ax.scatter(re, -1000*De, color=ink, zorder=4)
ax.set(title="Breaking the H–H bond", ylabel="Energy relative to 2 H (mEh)")
ax.legend()
bx.fill_between(grid, 0, 1000*(er-ec), color="#f7ddc4")
bx.plot(grid, 1000*(er-ec), color=rust)
bx.set(title="Cost of the restriction", ylabel="RHF − FCI (mEh)")
for p in (ax,bx):
    p.set_xlabel("H–H separation (Å)")
show(fig)
```

```text
RHF minimum 0.747954 Å    FCI minimum 0.760893 Å    FCI De 0.165116 Eh
```

![Restricted Hartree–Fock and FCI dissociation curves and the energy gap as hydrogen stretches.](../figures/01-energy-landscapes-1.png)

## 4 · Derivative, force and the choice of coordinate

For a smooth path $X(R)$, insert its first-order increment into the energy differential. Dividing by the increment in $R$ gives the chain rule

```math
dE=\sum_{A\alpha}g_{A\alpha}\,dX_{A\alpha},
\qquad
\frac{dE}{dR}=\sum_{A\alpha}g_{A\alpha}
\frac{dX_{A\alpha}}{dR},\qquad \mathbf F_A=-\mathbf g_A .
```

Here only H₂'s second nucleus moves and only along $z$. If $b$ is the number of Å per bohr, $X_{2z}=R/b$ in bohr, so divide its gradient by $b$. Moving both atoms by opposite half steps gives the same slope by translational invariance. A positive slope means that increasing the separation costs energy. Check the sign with fresh RHF energies at neighboring geometries.

```python
g = mf.nuc_grad_method().kernel()
slope = g[1,2] / BOHR
delta = 1e-4
fd = (energies(1+delta)[0]-energies(1-delta)[0])/(2*delta)
print("RHF gradient (Eh/bohr)\n", g)
print(f"slope {slope:+.8f}  symmetric path {(g[1,2]-g[0,2])/(2*BOHR):+.8f}")
print(f"central difference {fd:+.8f}   generalized force {-slope:+.8f} Eh/Å")
assert slope > 0 and abs(fd-slope) < 2e-6
np.testing.assert_allclose(g.sum(axis=0), 0, atol=1e-8)
```

```text
RHF gradient (Eh/bohr)
 [[ 0.        -0.        -0.0950814]
 [-0.         0.         0.0950814]]
slope +0.17967778  symmetric path +0.17967778
central difference +0.17967778   generalized force -0.17967778 Eh/Å
```

## 5 · Match a Morse potential to the calculated well

We now use **FCI** for the reference. The well depth $D_e$ excludes nuclear zero-point motion. Write $u=\exp[-a(R-R_e)]$. The Morse potential approaches $E_{\min}+D_e$ at large separation. Since $u'=-au$, differentiation gives

```math
V=E_{\min}+D_e(1-u)^2,\quad V'=2aD_e(u-u^2),
\quad V''=2a^2D_e(2u^2-u).
```

Consequently $k=V''(R_e)=2a^2D_e$. Match the FCI curvature with a symmetric second difference. This fixes $a$ without fitting distant points. The secant slopes on either side of the minimum differ by approximately $kh$. Subtracting and dividing by $h$ gives the expression below. Halving $h$ checks sensitivity.

```python
def curvature(h):
    return (energies(re+h)[1] - 2*Emin + energies(re-h)[1])/h**2

k1, k = curvature(.004), curvature(.002)
a = np.sqrt(k/(2*De))
def morse(r):
    u = np.exp(-a*(r-re))
    return Emin + De*(1-u)**2, 2*a*De*(u-u*u), 2*a*a*De*(2*u*u-u)

print(f"k = {k1:.7f}, {k:.7f} Eh/Å²    a = {a:.6f} Å⁻¹")
print("Morse slope at 1 Å (Eh/Å)", round(morse(1.)[1], 7))
print("FCI slope at 1 Å (Eh/Å)", round((energies(1.001)[1]-energies(.999)[1])/.002, 7))
print("Maximum absolute model error over the scan (mEh)", round(1e3*max(abs(morse(grid)[0]-ec)), 3))
assert k > 0 and abs(k-k1)/k < .001
```

```text
k = 1.3080348, 1.3079845 Eh/Å²    a = 1.990176 Å⁻¹
Morse slope at 1 Å (Eh/Å) 0.1546274
```

```text
FCI slope at 1 Å (Eh/Å) 0.1555162
Maximum absolute model error over the scan (mEh) 12.983
```

## 6 · How far can a local quadratic be trusted?

Expand about $R_0$. Integrating the derivative twice leaves an exact integral remainder, assuming three continuous derivatives.

```math
V(R_0+s)=V_0+g_0s+\tfrac12 k_0s^2+
\frac12\int_0^s(s-t)^2 V'''(R_0+t)\,dt .
```

The tangent error is generally quadratic and the quadratic error is generally cubic. At the Morse minimum $V'''=-6a^3D_e$, so the first omitted term is $-a^3D_e s^3$. Stretching and compressing by the same amount have unequal costs. Halving a small step should reduce the absolute quadratic error by a factor approaching eight.

**Experiment.** Move the expansion center from the minimum to 1.3 Å. Watch the curvature switch sign at $R_e+\ln(2)/a$. The stationary step of the quadratic is $-g_0/k_0$. If the curvature is negative, that step heads to a maximum of the local model. The dots remain actual FCI points while the derivatives belong to the smooth Morse model.

```python
print(f"Inflection at {re + np.log(2)/a:.5f} Å")
last = None
for s in [.08,.04,.02,.01,.005]:
    err = abs(morse(re+s)[0]-Emin-.5*k*s*s)
    print(f"s = {s:.3f} Å   |error| = {err:.4e} Eh   ratio = {last/err if last else 0:.3f}")
    last = err

def local_model(center):
    r = np.linspace(.5, 1.75, 400)
    v, slope0, curv0 = morse(center)
    line = v + slope0*(r-center)
    quad = line + .5*curv0*(r-center)**2
    fig, (ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    ax.scatter(grid, 1000*(ec-Emin), color=ink, s=16, label="FCI")
    for y,col,name,ls in [(morse(r)[0],sea,"Morse","-"),(line,gold,"Tangent","--"),
                          (quad,rust,"Quadratic","-.")]:
        ax.plot(r,1000*(y-Emin),color=col,label=name,ls=ls)
    ax.scatter(center,1000*(v-Emin),s=70,color=rust,zorder=5)
    ax.set(xlim=(.5,1.75),ylim=(-20,190),ylabel="Above minimum (mEh)",
           xlabel="H–H separation (Å)",title=f"Center {center:.3f} Å")
    ax.legend(fontsize=8,ncol=2,loc="upper left")
    step = np.linspace(-.19,.19,100)
    error = morse(center+step)[0]-v-slope0*step-.5*curv0*step**2
    bx.axhline(0,color=ink,lw=1)
    bx.plot(step,1e3*error,color=rust)
    bx.set(title=f"Slope {slope0:+.3f}   ·   curvature {curv0:+.3f}",
           xlabel="Step from center (Å)",ylabel="Morse − quadratic (mEh)")
    return fig

explore(local_model, center=widgets.FloatSlider(value=1.,min=.6,max=1.5,step=.005,
                description="Center / Å",readout_format=".3f",continuous_update=False))
```

```text
Inflection at 1.10918 Å
s = 0.080 Å   |error| = 6.0851e-04 Eh   ratio = 0.000
s = 0.040 Å   |error| = 7.9560e-05 Eh   ratio = 7.648
s = 0.020 Å   |error| = 1.0175e-05 Eh   ratio = 7.819
s = 0.010 Å   |error| = 1.2866e-06 Eh   ratio = 7.908
s = 0.005 Å   |error| = 1.6175e-07 Eh   ratio = 7.954
```

![Expansion about a movable H–H distance with tangent, quadratic and signed prediction error.](../figures/01-energy-landscapes-2.png)

## 7 · Two coordinates on a water surface

For a nonlinear molecule with $N$ atoms, three translations and three rotations leave $3N-6$ internal coordinates. Water has three. Set both OH distances equal and keep only the common length $r$ and angle $\theta$. The asymmetric stretch is frozen. This is a two-dimensional **slice**. A relaxed scan would minimize over the omitted coordinates at each point.

Put O at the origin and choose the positive $z$ axis as bisector. With $s=\sin(\theta/2)$ and $c=\cos(\theta/2)$ the rows for H are $(\pm rs,0,rc)$. Their Cartesian derivatives are

```math
X_{\pm,r}=(\pm s,0,c),\qquad
X_{\pm,\theta}=(\pm rc/2,0,-rs/2).
```

Stack those columns into a $9\times2$ Jacobian $B=\partial X/\partial q$ with $q=(r,\theta)$. Substituting $dX=B\,dq$ into $dE=g_X^T dX$ gives $g_q=B^T g_X$. Angles inside derivatives are radians. We switch to RHF/6-31G to keep this grid inexpensive.

```python
def water(q):
    r, theta = q
    s, c = np.sin(theta/2), np.cos(theta/2)
    dr = np.array([[0,0,0],[s,0,c],[-s,0,c]])
    dt = .5*r*np.array([[0,0,0],[c,0,-s],[-c,0,-s]])
    B = np.column_stack([dr.ravel(),dt.ravel()])
    return rhf(list(zip("OHH",r*dr)), "6-31g"), B

q0 = np.array([1.04, np.deg2rad(99.)])
w, B = water(q0)
gq = B.T @ w.nuc_grad_method().kernel().ravel()/BOHR
dq = np.array([-.025, np.deg2rad(2.)])
def path(t):
    return water(q0+t*dq)[0].e_tot
path_fd = (path(.001)-path(-.001))/.002
print("Jacobian\n", B)
print("Gradient (Eh/Å, Eh/radian)",gq)
print("dE/dt and numerical check (Eh)",gq@dq,path_fd)
print("Predicted and actual energy change at t = 1 (mEh)",1e3*gq@dq,1e3*(path(1)-w.e_tot))
assert abs(path_fd-gq@dq) < 1e-6 and gq@dq < 0
```

```text
Jacobian
 [[ 0.         0.       ]
 [ 0.         0.       ]
 [ 0.         0.       ]
 [ 0.760406   0.337713 ]
 [ 0.         0.       ]
 [ 0.649448  -0.3954111]
 [-0.760406  -0.337713 ]
 [ 0.         0.       ]
 [ 0.649448  -0.3954111]]
Gradient (Eh/Å, Eh/radian) [ 0.2476965 -0.0283844]
dE/dt and numerical check (Eh) -0.007183214261082512 -0.007183214144390604
```

```text
Predicted and actual energy change at t = 1 (mEh) -7.183214261082512 -6.45583943337158
```

## 8 · Read contours without mixing units

A path $q(t)=q_0+t\,d$ has initial slope $g_q^T d$. A negative value guarantees descent for sufficiently small positive $t$ by continuity. A tangent to a contour instead satisfies $g_q^T d=0$. Our coordinates have different units, so choosing a direction by measuring the length of an arrow on the page would depend on the axis scales.

The contour lines interpolate the computed grid. Their energy zero is the lowest sampled point. Chapter 02 will refine it and test all the missing directions.

```python
lengths = np.linspace(.86,1.1,13)
angles = np.linspace(86,126,11)
surface = np.array([[water((r,np.deg2rad(t)))[0].e_tot for r in lengths] for t in angles])
iy, ix = np.unravel_index(surface.argmin(),surface.shape)
print(f"Grid minimum  {lengths[ix]:.3f} Å  {angles[iy]:.1f}°  {surface.min():.8f} Eh")
fig, ax = plt.subplots(figsize=(8.3,4.3),layout="constrained")
z = (surface-surface.min())*1000
fill = ax.contourf(lengths,angles,z,levels=25,cmap="YlGnBu")
lines = ax.contour(lengths,angles,z,levels=[1,3,6,10,15,20],colors=ink,linewidths=.75)
ax.clabel(lines,fontsize=8)
ax.scatter(lengths[ix],angles[iy],s=120,color=ink,marker="*",label="Grid minimum")
ax.scatter(q0[0],99,color=rust,s=36,label="Start")
ax.annotate("",xy=(q0[0]+dq[0],101),xytext=(q0[0],99),
            arrowprops=dict(arrowstyle="-|>",color=rust,lw=2.5))
ax.set(title="Water   ·   symmetric stretch and bend",xlabel="Common O–H distance (Å)",
       ylabel="H–O–H angle (degrees)")
fig.colorbar(fill,ax=ax,label="Above grid minimum (mEh)")
ax.legend(loc="upper left",frameon=True,facecolor="white")
show(fig)
```

```text
Grid minimum  0.960 Å  110.0°  -75.98511634 Eh
```

![Water stretch and bend energy contours with a verified downhill step and the lowest sampled geometry.](../figures/01-energy-landscapes-3.png)

## 9 · Worked challenge, rescale the angle

**Predict first.** If the angle coordinate becomes degrees, does the suggested physical displacement change its first-order energy? Which gradient component changes?

Let $\phi=180\theta/\pi$. Then $g_\phi=g_\theta\pi/180$ and $d\phi=(180/\pi)d\theta$. The two factors cancel in the directional derivative. The raw Euclidean gradient norm generally changes. This is the simplest reason for specifying a metric when discussing steepest descent.

```python
scale = np.array([1.,180/np.pi])
print("Per Å and per degree", gq/scale)
print("Consistent change (mEh)", 1000*(gq/scale)@(dq*scale))
print("Mistaken use of radians gradient with degree step (mEh)",1000*gq@(dq*scale))
np.testing.assert_allclose((gq/scale)@(dq*scale),gq@dq)
```

```text
Per Å and per degree [ 0.2476965 -0.0004954]
Consistent change (mEh) -7.183214261082512
Mistaken use of radians gradient with degree step (mEh) -62.96119757617522
```

**Answer to the opening question.** At 1 Å the RHF derivative is positive and the FCI finite difference has the same sign. A small contraction lowers both energies. The Morse approximation predicts the same direction. At the bottom of the well the slope loses this diagnostic power, which is where second derivatives become essential.

## Reading and source map

- [Morse, Physical Review 34, 57 (1929)](https://doi.org/10.1103/PhysRev.34.57) introduces the anharmonic diatomic potential. Our curvature matching is a numerical exercise using our computed energies.
- [PySCF RHF implementation](https://pyscf.org/_modules/pyscf/scf/hf.html) · Follow `make_rdm1`, `get_veff` and `energy_elec` to identify the occupation and pair factors. Compare `energy_tot` with our reconstructed point.
- [PySCF configuration interaction guide](https://pyscf.org/user/ci.html) · Compare a solver initialized from an SCF object to an integral-level solver where a core energy must be supplied explicitly.
- [Nocedal and Wright, Numerical Optimization, 2nd ed.](https://doi.org/10.1007/978-0-387-40065-5), chapter 2, gives the multivariable optimality conditions and Taylor arguments used here.

---

[What the Hessian tells us](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/02-hessian.md) · [Computing and checking derivatives](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/03-derivatives.md)
