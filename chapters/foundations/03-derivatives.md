# 03 · Computing and checking derivatives

[← 02](../foundations/02-hessian.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 04](../classical-optimization/04-gradient-descent.md)  |  Helpful first [01](../foundations/01-energy-landscapes.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/03-derivatives.ipynb) · [Notebook](../../notebooks/03-derivatives.ipynb)

**If two calculations disagree on a force, which one would you trust?** We will reconstruct a nuclear gradient of hydrogen fluoride from PySCF's derivative integrals, audit it with energy differences, then implement a differentiable H₂ Hartree–Fock energy from primitive Gaussians. The last test checks an energy, first derivative and second derivative against three separate PySCF calls.

Use **Runtime → Run all** in Colab on a CPU. Chapter 01's density matrix and Chapter 02's Hessian conventions are useful. All definitions are repeated here. Every distance below is in **bohr**, every energy in hartree. A gradient is the derivative of energy. The physical force carries the opposite sign.

## 1 · Define the target before choosing the algorithm

Place fluorine at the origin and hydrogen at $(0,0,R)$. We want the derivative of the **converged** RHF/cc-pVDZ total energy at $R=2.0$ bohr. A nonstationary structure makes sign and unit errors visible. No atom other than H moves along this path. Hence $dE/dR$ is row 1, column 2 of the zero-based gradient array. We keep the atom order, charge, spin, basis and electronic branch fixed across the scan.

```python
import os, sys, subprocess, io
os.environ["OMP_NUM_THREADS"] = "1"
if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "pyscf==2.15.0", "ipywidgets>=8", "autograd>=1.8"])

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

Cache the scalar energies to avoid repeating electronic calculations shared by several stencils. Each new distance uses a fresh self-consistent field (SCF) calculation. This removes one possible dependence on scan direction. A converged flag alone cannot guarantee that the same electronic state is followed on more difficult surfaces.

```python
from functools import lru_cache

def diatomic(symbols, R, basis, tol=1e-13):
    mol = gto.M(atom=[(symbols[0],(0,0,0)),(symbols[1],(0,0,float(R)))],
                unit="Bohr", basis=basis, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = tol
    mf.conv_tol_grad = 1e-9 if tol < 1e-10 else np.sqrt(tol)
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"SCF at {R} bohr failed")
    return mf

R = 2.0
mf = diatomic("FH",R,"cc-pvdz")
grad = mf.nuc_grad_method()
reference = grad.kernel()
exact = reference[1,2]  # analytic reference within the chosen electronic model
print(f"Energy {mf.e_tot:.10f} Eh    dE/dR {exact:+.9f} Eh/bohr")
print("Cartesian gradient\n",reference)
assert abs(exact) > .01
np.testing.assert_allclose(reference.sum(axis=0),0,atol=1e-7)

@lru_cache(None)
def energy(r, tol=1e-13):
    return diatomic("FH",r,"cc-pvdz",tol).e_tot
```

```text
Energy -99.9977211854 Eh    dE/dR +0.123862582 Eh/bohr
Cartesian gradient
 [[-0.         0.        -0.1238626]
 [ 0.        -0.         0.1238626]]
```

## 2 · Why a moving AO basis contributes to a force

Let $C_o$ contain occupied canonical orbitals. With real orbitals and double occupation write $D=2C_oC_o^T$, $G(D)=J(D)-K(D)/2$ and $F=h+G(D)$. Differentiate

```math
E=\mathrm{Tr}(Dh)+\tfrac12\mathrm{Tr}[D G(D)]+E_{\rm nuc}.
```

Use a superscript $x$ on integrals for explicit differentiation with respect to a nuclear Cartesian coordinate **at fixed density coefficients**. The map $G$ is self-adjoint in the trace pairing by integral symmetry. Its two density derivatives therefore contribute equally. Collect them into $\mathrm{Tr}(F D')$.

```math
E'=\mathrm{Tr}(D h^x)+\tfrac12\mathrm{Tr}[D G^x(D)]
+\mathrm{Tr}(F D')+E'_{\rm nuc}.
```

Differentiate $D$ by the product rule. The two transposed contributions are equal because $F$ is symmetric. At convergence $F C_o=S C_o\epsilon_o$, giving

```math
\mathrm{Tr}(F D')=4\mathrm{Tr}(\epsilon_o C_o^T S C_o').
```

Differentiate $C_o^TSC_o=I$ and take the trace after multiplying by the diagonal orbital energies. The two coefficient terms are equal in that trace.

```math
2\mathrm{Tr}(\epsilon_o C_o^T S C_o')
=-\mathrm{Tr}(\epsilon_o C_o^T S^x C_o).
```

Define the energy-weighted density $W=2 C_o\epsilon_o C_o^T$. The coefficient contribution becomes $-\mathrm{Tr}(W S^x)$. This overlap term is often called the Pulay correction. Other derivative integrals also include motion of basis centers. Explicit first-order orbital coefficients have dropped out through variational stationarity. Second derivatives generally require their response.

```python
occ = mf.mo_occ > 0
C = mf.mo_coeff[:,occ]
eps = mf.mo_energy[occ]
D = 2*C@C.T
W = 2*(C*eps)@C.T   # eps scales columns
print("Occupied coefficient matrix",C.shape, " AO density",D.shape)
print("Electron count",np.trace(D@mf.get_ovlp()))
np.testing.assert_allclose(D,mf.make_rdm1(),atol=1e-10)
np.testing.assert_allclose(W,grad.make_rdm1e(mf.mo_energy,mf.mo_coeff,mf.mo_occ),atol=1e-10)
```

```text
Occupied coefficient matrix (19, 5)  AO density (19, 19)
Electron count 9.999999999999998
```

## 3 · Reconstruct the PySCF contractions

For atom $A$ the full one-electron derivative includes both moving basis functions and the changing nuclear attraction operator. PySCF's `hcore_generator` supplies this full matrix. The overlap and two-electron helpers here give derivatives on one AO side. Use the AO row interval belonging to $A$. Its two endpoints are the last two columns of `aoslice_by_atom()`.

The overlap derivative has two equal contributions after contraction. The two-electron tensor has four symmetry-related placements of a derivative on its AO slots. Combining four with the pair factor $1/2$ leaves a factor of two. For ordinary all-electron RHF with no extra force terms, the code evaluates

```math
g_{A\alpha}=\sum_{\mu\nu}D_{\mu\nu}h^{A\alpha}_{\mu\nu}
+2\sum_{\mu\in A,\nu}\left[D_{\mu\nu}V^{(1)}_{\alpha\mu\nu}
-W_{\mu\nu}S^{(1)}_{\alpha\mu\nu}\right]+g^{\rm nuc}_{A\alpha}.
```

For the nuclear piece, apply the chain rule to each pair and include the product of nuclear charges.

```math
\nabla_{\mathbf R_A}\frac{Z_A Z_B}{R_{AB}} =
-\frac{Z_A Z_B(\mathbf R_A-\mathbf R_B)}{R_{AB}^3}.
```

Compute this contribution independently. The sums below use real symmetric densities. A general Kohn–Sham gradient also needs the exchange–correlation derivatives and appropriate treatment of the integration grid.

```python
core_x = grad.hcore_generator(mf.mol)
overlap_x = grad.get_ovlp(mf.mol)
veff_x = grad.get_veff(mf.mol,D)
coords, Z = mf.mol.atom_coords(), mf.mol.atom_charges()
pieces = np.zeros((4,2,3))  # term, atom, Cartesian axis
for A, (_,_,lo,hi) in enumerate(mf.mol.aoslice_by_atom()):
    rows = slice(lo,hi)
    pieces[0,A] = np.einsum("xij,ij->x",core_x(A),D)
    pieces[1,A] = 2*np.einsum("xij,ij->x",veff_x[:,rows,:],D[rows,:])
    pieces[2,A] = -2*np.einsum("xij,ij->x",overlap_x[:,rows,:],W[rows,:])
    for B in range(len(Z)):
        if A != B:
            v = coords[A]-coords[B]
            pieces[3,A] -= Z[A]*Z[B]*v/np.linalg.norm(v)**3

for label, term in zip(["one electron","two electron","overlap","nuclear"],pieces):
    print(f"{label:14s}   Fz {term[0,2]:+.9f}   Hz {term[1,2]:+.9f}")
reconstructed = pieces.sum(axis=0)
print(f"Hydrogen derivative {reconstructed[1,2]:+.9f} Eh/bohr")
print(f"If overlap omitted {reconstructed[1,2]-pieces[2,1,2]:+.9f} Eh/bohr")
np.testing.assert_allclose(reconstructed,reference,atol=1e-8,rtol=0)
```

```text
one electron     Fz -5.913559703   Hz +5.913559703
two electron     Fz +3.159144904   Hz -3.159144904
overlap          Fz +0.380552218   Hz -0.380552218
nuclear          Fz +2.250000000   Hz -2.250000000
Hydrogen derivative +0.123862582 Eh/bohr
If overlap omitted +0.504414799 Eh/bohr
```

## 4 · Derive three finite-difference formulas

For a smooth scalar function, expand each sampled value about the center. Collect powers of $h$ before choosing the weights.

```math
\frac{1}{h}\sum_j w_j f(R+jh)=
\sum_{k=0}^{\infty}\frac{h^{k-1}}{k!}f^{(k)}(R)\sum_j w_j j^k .
```

Read this as a Taylor expansion through the available order with a remainder. To reproduce the first derivative, impose zero zeroth moment, unit first moment and zero higher moments up to the desired degree. For example, offsets $-1,1$ require $w_-+w_+=0$ and $-w_-+w_+=1$. Antisymmetry then cancels all even powers automatically.

```math
D_+ = \frac{f(R+h)-f(R)}{h}=f'+\tfrac h2f''+O(h^2),
```

```math
D_c = \frac{f(R+h)-f(R-h)}{2h}=f'+\tfrac{h^2}{6}f'''+O(h^4).
```

Doubling the spacing multiplies the leading central error by four. Eliminate it by Richardson extrapolation. Expand the numerator to verify the signs.

```math
D_5=\frac{4D_c(h)-D_c(2h)}{3}
=\frac{f(R-2h)-8f(R-h)+8f(R+h)-f(R+2h)}{12h}
=f'-\frac{h^4}{30}f^{(5)}+O(h^6).
```

Construct these weights by solving the small moment systems. Large Vandermonde systems can be ill-conditioned. For longer stencils or irregular nodes, see Fornberg's recursion in the reading list.

```python
def weights(offsets):
    j = np.array(offsets,dtype=float)
    A = np.vstack([j**k for k in range(len(j))])
    return np.linalg.solve(A,np.eye(len(j))[1])

stencils = {"Forward":[0,1],"Central":[-1,1],"Five point":[-2,-1,0,1,2]}
for name,j in stencils.items():
    print(name,weights(j))

def estimate(name,h,tol=1e-13):
    j = np.array(stencils[name])
    values = np.array([energy(float(R+h*t),tol) for t in j])
    # Subtract a common baseline before the dot product to limit cancellation.
    return weights(j) @ (values-values[0])/h

for name in stencils:
    errors = [abs(estimate(name,h)-exact) for h in [.04,.02,.01]]
    print(f"{name:11} errors", " ".join(f"{e:.3e}" for e in errors),
          "  observed orders",np.round(np.log2(np.array(errors[:-1])/errors[1:]),2))
assert abs(estimate("Central",.0005)-exact) < 1e-6
```

```text
Forward [-1.  1.]
Central [-0.5  0.5]
Five point [ 0.0833333 -0.6666667  0.         0.6666667 -0.0833333]
```

```text
Forward     errors 3.942e-03 2.032e-03 1.031e-03   observed orders [0.96 0.98]
Central     errors 2.555e-04 6.383e-05 1.596e-05   observed orders [2. 2.]
```

```text
Five point  errors 1.074e-06 6.699e-08 4.143e-09   observed orders [4.   4.02]
```

## 5 · Find the interval where the derivative is trustworthy

Suppose the absolute uncertainty in every evaluated energy is bounded by $\eta$. Propagating it through the stencil gives an error bound of $\eta\sum |w_j|/h$. The truncation error decreases with $h$ while this term increases. A simple envelope with $A,B$ positive gives

```math
e(h)\approx A h^p + B\eta/h,\qquad
h_{\rm balance}=\left(\frac{B\eta}{pA}\right)^{1/(p+1)}.
```

The balance follows by setting the derivative of the envelope to zero. This does not identify the exact best step of a noisy calculation. Solver tolerance is a stopping criterion and need not equal the energy uncertainty. We measure both tight and loose SCF results against the same tight analytic gradient.

**Experiment.** Switch the stencil and slide through nine decades of step size. The left panel highlights the selected error. The right shows the signed contributions of the chosen sample points after subtracting the common baseline. Their sum is the slope. Look for a range of agreement across steps and formulas.

```python
hs = np.logspace(-9,0,37)[:-2]  # keep R - 2h safely above zero
errors = {key: np.array([abs(estimate(key,h)-exact) for h in hs]) for key in stencils}
loose = np.array([abs(estimate("Central",h,1e-5)-exact) for h in hs])
for name, values in errors.items():
    idx = values.argmin()
    print(f"{name:11} smallest sampled error {values[idx]:.3e} at {hs[idx]:.2e} bohr")
    assert values.min() < 1e-6

def stencil_view(method,index):
    h = hs[index]
    j = np.array(stencils[method])
    vals = np.array([energy(float(R+t*h)) for t in j])
    parts = weights(j)*(vals-vals[0])/h
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.5,3.9),layout="constrained",width_ratios=[1.6,1])
    for (name,values),color in zip(errors.items(),[gold,sea,rust]):
        ax.loglog(hs,np.maximum(values,1e-16),label=name,color=color,
                  lw=2.5 if name==method else 1.3)
    ax.loglog(hs,np.maximum(loose,1e-16),"--",color=ink,lw=1,label="Central, loose SCF")
    ax.axvline(h,color=ink,alpha=.4,lw=1)
    ax.scatter(h,max(errors[method][index],1e-16),color=ink,s=48,zorder=4)
    ax.set(xlabel="Step h (bohr)",ylabel="Absolute error (Eh/bohr)",
           title=f"{method}   ·   h = {h:.2e} bohr")
    ax.legend(fontsize=8,loc="upper left",ncol=2,frameon=True)
    bx.bar(j,parts,color=[sea if v >= 0 else rust for v in parts],width=.65)
    bx.axhline(0,lw=1,color=ink)
    bx.set(xticks=j,xlabel="Offset in units of h",ylabel="Contribution (Eh/bohr)",
           title=f"Sum = {sum(parts):+.7f}")
    return fig

explore(stencil_view, method=widgets.ToggleButtons(options=list(stencils),value="Five point"),
        index=widgets.IntSlider(min=0,max=len(hs)-1,value=26,description="Step index",
                                continuous_update=False))
```

```text
Forward     smallest sampled error 1.173e-07 at 3.16e-07 bohr
Central     smallest sampled error 2.050e-11 at 1.78e-05 bohr
Five point  smallest sampled error 4.135e-12 at 1.78e-03 bohr
```

![Logarithmic derivative errors for three stencils and two SCF settings, with signed stencil contributions.](../../figures/03-derivatives-1.png)

## 6 · Second derivatives without a full Hessian

The Hessian is the Jacobian of the gradient. Along a fixed unit direction $d$, the vector of directional derivatives is $Hd$. It costs two gradient calls with central differences, independent of how many coordinates the molecule has. Compare this with a second difference of energies, whose error term due to imperfect energies can grow as $4\eta/h^2$.

```math
Hd=\frac{g(x+hd)-g(x-hd)}{2h}+O(h^2),\qquad
d^THd=\frac{E(x+hd)-2E(x)+E(x-hd)}{h^2}+O(h^2).
```

For our path, $d$ selects the hydrogen $z$ component. The first expression gives six numbers. The second gives only one. A correct scalar curvature can hide mistakes in the other components.

```python
H = mf.Hessian().kernel().transpose(0,2,1,3).reshape(6,6)
def gradient(r):
    return diatomic("FH",r,"cc-pvdz").nuc_grad_method().kernel().ravel()

for h in [1e-2,1e-3,1e-4,1e-5,1e-6]:
    Hv = (gradient(R+h)-gradient(R-h))/(2*h)
    scalar = (energy(R+h)-2*energy(R)+energy(R-h))/h**2
    print(f"h {h:.0e}   max column error {max(abs(Hv-H[:,5])):.2e}   scalar error {abs(scalar-H[5,5]):.2e}")
    if h == 1e-4:
        np.testing.assert_allclose(Hv,H[:,5],atol=3e-6,rtol=0)
```

```text
h 1e-02   max column error 5.60e-05   scalar error 2.80e-05
h 1e-03   max column error 5.78e-07   scalar error 3.56e-07
```

```text
h 1e-04   max column error 8.45e-09   scalar error 4.16e-06
h 1e-05   max column error 1.50e-06   scalar error 4.46e-04
```

```text
h 1e-06   max column error 1.90e-05   scalar error 3.21e-02
```

## 7 · Build an energy that can be differentiated automatically

Automatic differentiation (AD) applies the chain rule to the elementary operations of a program. For a scalar output $E$, reverse mode starts with $\bar E=1$. For every intermediate $v=f(u)$, add $\bar v \partial f/\partial u$ to the adjoint $\bar u$. If an intermediate contributes through several paths, the contributions add. For instance $E=2h+J+1/R$ sends adjoints 2 to $h$, 1 to $J$ and a direct contribution $-1/R^2$ to $R$.

We implement a full **H₂/STO-3G restricted bonding determinant** using Autograd-compatible array operations. PySCF supplies the basis parameters and independent reference results. No derivatives of the compiled PySCF solver are assumed.

In this special homonuclear minimal basis the normalized gerade spatial orbital is fixed by symmetry. The normalization still depends on separation.

```math
\psi_g=\frac{\chi_A+\chi_B}{\sqrt{2+2S_{AB}}},\qquad
E(R)=2\langle g|h|g\rangle+(gg|gg)+1/R .
```

The electron pair shares a spatial orbital with opposite spins. Its repulsion enters once. This shortcut ceases to work with more than one independent orbital of the same symmetry. A general differentiable SCF treatment must handle the orbital optimization.

Each contracted AO is a weighted sum of three normalized primitives. For the combined orbital we need all six, indexed by $i$.

```math
\phi_i(\mathbf r)=\left(\frac{2a_i}{\pi}\right)^{3/4}
e^{-a_i|\mathbf r-A_i|^2},\quad
\chi_A=\sum_{i\in A}c_i\phi_i .
```

```python
import autograd.numpy as anp
from autograd import grad as differentiate

model = diatomic("HH",1.6,"sto-3g")
alpha = np.tile(model.mol.bas_exp(0),2)
coeff = np.tile(model.mol.bas_ctr_coeff(0)[:,0],2)
site = np.repeat([0.,1.],3)
norm = (2*alpha/np.pi)**.75
print("Exponents",alpha[:3])
print("Normalized primitive coefficients",coeff[:3])
```

```text
Exponents [3.4252509 0.6239137 0.1688554]
Normalized primitive coefficients [0.154329  0.5353281 0.4446345]
```

## 8 · Gaussian products and one-electron integrals

All centers are on $z$. For a primitive pair on centers $A,B$, complete the square. Matching the quadratic and linear terms gives $p=a+b$, $P=(aA+bB)/p$. The remaining constant is $\mu(A-B)^2$ with $\mu=ab/p$.

```math
a|\mathbf r-A|^2+b|\mathbf r-B|^2
=p|\mathbf r-P|^2+\mu|A-B|^2 .
```

Let $K_{ij}=N_i N_j e^{-\mu|A-B|^2}$ include primitive normalizations. Integrating over three coordinates gives $S_{ij}=K_{ij}(\pi/p)^{3/2}$. Applying the kinetic operator to the second primitive multiplies it by $3b-2b^2|\mathbf r-B|^2$. The Gaussian average of the squared distance is $3/(2p)+|P-B|^2$, giving

```math
T_{ij}=\mu\left(3-2\mu|A-B|^2\right) S_{ij}.
```

To integrate Coulomb kernels use $1/r=(2/\sqrt{\pi})\int_0^\infty e^{-u^2r^2} du$. Completing another square around a nucleus $C$ gives a factor $(\pi/(p+u^2))^{3/2}$ and exponent $-pu^2|P-C|^2/(p+u^2)$. Substitute $t=u/\sqrt{p+u^2}$ to get

```math
F_0(T)=\int_0^1e^{-Tt^2}\,dt,\qquad
V_{ij}=-\frac{2\pi}{p}K_{ij}\sum_C Z_C F_0(p|P-C|^2).
```

This is the order-zero Boys function. At zero its value is one and its derivative is $-1/3$. Fixed Gauss–Legendre nodes avoid a removable singularity in the error-function expression. This approximation is checked for the geometries below. Extreme arguments require separate accuracy tests.

```python
nodes, weights_gl = np.polynomial.legendre.leggauss(32)
t2 = ((nodes+1)/2)**2

def boys(arg):
    return anp.sum(anp.exp(-anp.expand_dims(arg,-1)*t2)*(weights_gl/2),axis=-1)

print("F0(0), derivative",boys(0.),differentiate(boys)(0.))
np.testing.assert_allclose([boys(0.),differentiate(boys)(0.)],[1.,-1/3],atol=1e-13)

# Flatten the two primitive indices into one pair index of length 36.
i, j = np.indices((6,6)).reshape(2,-1)
p = alpha[i]+alpha[j]
mu = alpha[i]*alpha[j]/p
def pairs(r):
    z = site*r
    dist2 = (z[i]-z[j])**2
    P = (alpha[i]*z[i]+alpha[j]*z[j])/p
    K = norm[i]*norm[j]*anp.exp(-mu*dist2)
    S = K*(np.pi/p)**1.5
    T = mu*(3-2*mu*dist2)*S
    V = -2*np.pi*K/p*(boys(p*P**2)+boys(p*(P-r)**2))
    return P, K, S, T+V
```

```text
F0(0), derivative 1.0 -0.3333333333333337
```

## 9 · Electron repulsion, normalization and the full program

For pairs $(i,j)$ and $(k,l)$ denote their exponents by $p,q$ and centers by $P,Q$. Integrate out the common center of two Gaussian products. The difference coordinate has exponent $\rho=pq/(p+q)$ and center $P-Q$. Its Coulomb integral follows the same Boys formula as above, multiplied by $(\pi/(p+q))^{3/2}$. Simplifying gives

```math
(ij|kl)=K_{ij}K_{kl}\frac{2\pi^{5/2}}{pq\sqrt{p+q}}
F_0\!\left(\frac{pq}{p+q}|P-Q|^2\right).
```

Define unnormalized pair coefficients $b_{ij}=c_ic_j$ across both atoms. The overlap norm of the unnormalized sum is $n=\sum b_{ij}S_{ij}$. Each pair in a normalized density therefore has weight $b_{ij}/n$. The one-electron expectation needs one such vector and the repulsion needs two. Differentiation must pass through $n$ as well as through the integrals.

```python
def components(r):
    P, K, S, core = pairs(r)
    b = coeff[i]*coeff[j]
    n = anp.sum(b*S)
    density = b/n
    psum = p[:,None]+p[None,:]
    prod = p[:,None]*p[None,:]
    arg = prod/psum*(P[:,None]-P[None,:])**2
    eri = (2*np.pi**2.5/(prod*np.sqrt(psum)) *
           K[:,None]*K[None,:]*boys(arg))
    one = 2*anp.sum(density*core)
    two = anp.dot(density,anp.dot(eri,density))
    return one, two, 1/r

def total(r):
    one, two, nuclear = components(r)
    return one + two + nuclear

first = differentiate(total)
second = differentiate(first)
print("One-electron, pair, nuclear energies (Eh)",np.array(components(1.6)))
print(f"At 1.6 bohr    E {total(1.6):.10f}   g {first(1.6):+.9f}   H {second(1.6):+.9f}")
```

```text
One-electron, pair, nuclear energies (Eh) [-2.3826479  0.654507   0.625    ]
At 1.6 bohr    E -1.1031409705   g +0.099793246   H +0.255841072
```

## 10 · Validate the function and two derivatives separately

Check compressed, near-equilibrium and elongated structures. For the same path, the analytic second derivative is the H₂ tensor element `[1,1,2,2]`. A small energy error can coexist with a large derivative error, so we enforce independent absolute tolerances. The curves below come from the differentiable implementation, with PySCF values drawn as separate circles.

```python
def ad_triplet(r):
    return np.array([total(r),first(r),second(r)])

def pyscf_triplet(r):
    ref = diatomic("HH",r,"sto-3g")
    return np.array([ref.e_tot,ref.nuc_grad_method().kernel()[1,2],
                     ref.Hessian().kernel()[1,1,2,2]])

test_r = np.array([1.,1.35,1.6,2.,2.7])
targets = np.array([pyscf_triplet(r) for r in test_r])
diff = np.abs(np.array([ad_triplet(r) for r in test_r])-targets)
print("Max absolute discrepancy in energy, gradient and Hessian")
print("   ".join(f"{v:.3e}" for v in diff.max(axis=0)))
assert np.all(diff.max(axis=0) < np.array([2e-9,2e-8,2e-7]))

dist = np.linspace(.95,2.85,60)
curves = np.array([ad_triplet(r) for r in dist])
fig, axes = plt.subplots(1,3,figsize=(10.5,3.3),layout="constrained")
for k,(axis,title,unit) in enumerate(zip(axes,["Energy","Slope","Curvature"],
                                         ["Eh","Eh/bohr","Eh/bohr²"])):
    axis.plot(dist,curves[:,k],color=sea,label="Gaussian code")
    axis.scatter(test_r,targets[:,k],color=rust,facecolors="white",linewidths=1.6,
                 s=38,zorder=3,label="PySCF")
    if k:
        axis.axhline(0,color=ink,lw=.9,ls=":")
    axis.set(title=title,xlabel="Separation (bohr)",ylabel=unit)
axes[0].legend(fontsize=8)
show(fig)
```

```text
Max absolute discrepancy in energy, gradient and Hessian
9.104e-15   1.409e-14   1.676e-14
```

![Energy, slope and curvature of H2 computed with automatic differentiation and checked against PySCF.](../../figures/03-derivatives-2.png)

## 11 · Worked challenge, differentiate an optimized geometry

Introduce a small constant tensile load $f$ by replacing $E$ with $E-fR$. How sensitive is a local minimum $R_{\mathrm{eq}}(f)$ to the load? At stationarity $E'(R_{\mathrm{eq}})-f=0$. Differentiate this equation implicitly to obtain

```math
E''(R_{\mathrm{eq}})\frac{dR_{\mathrm{eq}}}{df}-1=0,\qquad
\frac{dR_{\mathrm{eq}}}{df}=\frac{1}{E''(R_{\mathrm{eq}})}.
```

A soft bond responds more strongly. A near-zero curvature makes the implicit problem poorly conditioned. This argument follows a local branch. A linear tensile term would make the energy unbounded at arbitrarily large separation. Use a bracket surrounding the well and verify positive curvature.

```python
from scipy.optimize import brentq
def equilibrium(load):
    r = brentq(lambda r: first(r)-load,1.1,1.75)
    assert second(r) > 0
    return r

r0 = equilibrium(0.)
df = 1e-4
response = (equilibrium(df)-equilibrium(-df))/(2*df)
print(f"Local equilibrium {r0:.8f} bohr")
print(f"Implicit {1/second(r0):.8f}   re-solved {response:.8f} bohr²/Eh")
np.testing.assert_allclose(response,1/second(r0),rtol=2e-5)
```

```text
Local equilibrium 1.34591936 bohr
Implicit 1.74540073   re-solved 1.74540091 bohr²/Eh
```

**What to trust.** The RHF contraction and PySCF gradient share integral machinery. Their agreement checks signs and indexing. Finite differences probe the energy from another direction and depend on solver accuracy. The H₂ implementation also recomputes its integrals independently from common basis parameters. These checks establish numerical consistency within the stated models. They do not establish that a basis or wavefunction is sufficient for an experimental prediction.

## Reading and source map

- [Pulay, Molecular Physics 17, 197 (1969)](https://doi.org/10.1080/00268976900100941) · Variational derivatives with atom-centered basis functions.
- [PySCF RHF gradient source](https://pyscf.org/_modules/pyscf/grad/rhf.html) · Read `grad_elec`, `make_rdm1e`, `get_ovlp` and `get_veff` together. The AO slices in section 3 correspond directly to the atom loop.
- [Fornberg, Mathematics of Computation 51, 699 (1988)](https://doi.org/10.1090/S0025-5718-1988-0935077-0) · Systematic generation of finite-difference weights.
- [Baydin et al., JMLR 18 (2018)](https://jmlr.org/papers/v18/17-468.html) · Forward and reverse accumulation. Compare the reverse-mode example to [Autograd](https://github.com/HIPS/autograd).
- [Goings, A guide to the computer implementation of molecular integrals](https://joshuagoings.com/assets/integrals.pdf) · Extend the Gaussian integrals here to higher angular momentum. The explicit pair matrix in this example scales poorly and is intended for the stated minimal basis.

---

[Reading a molecular energy landscape](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/foundations/01-energy-landscapes.md) · [What the Hessian tells us](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/foundations/02-hessian.md)