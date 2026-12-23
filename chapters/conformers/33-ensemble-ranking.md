# 33 · Ranking conformers and auditing populations

[← 32](../conformers/32-thermochemistry.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md)  |  Helpful first [01](../foundations/01-energy-landscapes.md) · [32](../conformers/32-thermochemistry.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/33-ensemble-ranking.ipynb) · [Notebook](../../notebooks/33-ensemble-ranking.ipynb)

**Which family of 1,2-difluoroethane should be more populated, and how certain is the prediction?** Carry two optimized geometries from Chapter 31 through three electronic models, calculate the second-order correlation correction explicitly, include the Chapter 32 thermal terms and quantify the effect of counting equivalent wells.

This is a controlled composite calculation. We keep RHF/STO-3G structures and frequencies fixed. Larger-basis energies are single points on these structures. No experimental populations are assumed.

## 1 · Keep geometry, electronic energy and thermal corrections distinct

For conformer $i$ define a working free energy at electronic level $L$,

```math
G_i^{L//0}(T)=E_i^L(R_i^0)+[G_i^0(T)-E_i^0(R_i^0)].
```

The double slash identifies the geometry level. The bracket is an approximate thermal correction at that geometry, containing ZPE, finite-temperature vibrational and rotational terms. A common translational term cancels. The high-level gradient need not vanish at $R_i^0$. This separation lets us isolate model changes without claiming to have optimized a correlated free energy.

The embedded structures are ordered gauche, anti and expressed in bohr. The Hessian code uses isotope masses and removes rigid motion before testing all eighteen vibrations.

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

structures = {
    "gauche": np.array([
        [-2.42457145971, 2.45793334560, -0.21853804729],
        [-1.47404736824, 0.03217057995, 0.01251265844],
        [1.47404760765, 0.02692468980, 0.02160656025],
        [2.42457085865, 1.03970623406, 2.23789998463],
        [-2.16100536662, -0.83204161365, 1.77084800967],
        [-2.12826793450, -1.13612932499, -1.57392380683],
        [2.12826826875, -1.93112413245, -0.19695517750],
        [2.16100539401, 1.11757835289, -1.60599325469]]),
    "anti": np.array([
        [-2.35594402850, 2.48274386027, 0.00000000000],
        [-1.47667497583, 0.01900491500, -0.00000000000],
        [1.47667497583, -0.01900491500, -0.00000000000],
        [2.35594402850, -2.48274386027, -0.00000000000],
        [-2.17398699372, -0.98594083151, 1.67713363818],
        [-2.17398699372, -0.98594083151, -1.67713363818],
        [2.17398699372, 0.98594083151, -1.67713363818],
        [2.17398699372, 0.98594083151, 1.67713363818]]),
}
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
```

## 2 · Recompute the common thermal reference

Let $\Theta_i=hc\tilde\nu_i/k_B$. Each mode contributes $R\Theta_i/2+RT\ln(1-e^{-\Theta_i/T})$. The rotational free energy is $-RT\ln q_{\rm rot}$, with $q_{\rm rot}$ proportional to $\sqrt{I_1 I_2 I_3}T^{3/2}/\sigma$. Use the same rotational symmetry number for each individual well. Electronic energies enter the calculation in hartree. Thermal terms use kcal/mol throughout.

```python
mass = np.array([18.998403,12.,12.,18.998403]+[1.007825]*4)
R = const.R/4184  # kcal per mole per kelvin

def moments(x,m):
    z = x-np.average(x,axis=0,weights=m)
    A = (z.T*m)@z
    return np.linalg.eigvalsh(np.trace(A)*np.eye(3)-A)*const.u*const.physical_constants["Bohr radius"][0]**2

def thermal(freq,I,T,sym=2,cut=0.):
    if min(freq)<=0 or T<=0 or min(I)<=0:
        raise ValueError("Need a nonlinear minimum and positive temperature")
    theta = const.h*const.c*100*freq/const.k
    zpe = .5*R*sum(theta)
    u = np.maximum(theta,const.h*const.c*100*cut/const.k)/T
    vib = R*T*np.log(-np.expm1(-u)).sum()
    logq = .5*np.log(np.pi)-np.log(sym)+.5*np.log(8*np.pi**2*const.k*T*I/const.h**2).sum()
    return np.array([zpe,vib,-R*T*logq])

def characterize(x):
    mf = electronic(x,"FCCFHHHH",basis="sto-3g")
    g,H = derivatives(mf)
    freq = spectrum(modes(x,H,mass)[0])
    assert np.max(abs(g))<1e-5 and len(freq)==18 and min(freq)>0
    return mf.e_tot,freq,moments(x,mass)

records = {name:characterize(x) for name,x in structures.items()}

def correction(T):
    return np.array([thermal(f,I,T).sum() for e,f,I in records.values()])

T0 = 298.15
thermal_gap = np.diff(correction(T0))[0]*-1
print("Thermal gauche minus anti / kcal mol^-1",thermal_gap)
```

```text
Thermal gauche minus anti / kcal mol^-1 0.11811612245367087
```

## 3 · Derive the closed-shell MP2 correction

Start from a canonical restricted Hartree–Fock determinant. In second-order perturbation theory a configuration $K$ contributes the squared coupling divided by its unperturbed energy separation. Singles vanish for stationary canonical HF orbitals by Brillouin's theorem. The two-body interaction connects at most two substitutions. For doubly excited spin orbitals,

```math
E^{(2)}=\frac14\sum_{ijab}
\frac{|\langle ij\Vert ab\rangle|^2}{\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b}.
```

The factor removes the two orders of each occupied and virtual pair. For spatial orbitals define $G_{iajb}=(ia|jb)$ and $X_{iajb}=(ib|ja)$. The spin summation gives two direct contributions and one exchange subtraction. Equivalently, same-spin exchange is absent from the opposite-spin term. The resulting restricted expression is

```math
E^{(2)}=\sum_{iajb}\frac{G_{iajb}(2G_{iajb}-G_{ibja})}{(\epsilon_i-\epsilon_a)+(\epsilon_j-\epsilon_b)} .
```

Use all occupied orbitals, including cores, and no density fitting. The fourth-order tensor is affordable for this example. Its storage grows as $n_o^2 n_v^2$. The denominator must remain separated from zero for a perturbative interpretation. A large negative absolute correction does not determine the small difference between conformers.

## 4 · Map the indices to NumPy and audit the result

Transform AO integrals with orbital spaces $(O,V,O,V)$. The matrix of occupied-minus-virtual energies is expanded twice by broadcasting. Transposition `(0,3,2,1)` swaps only the virtual labels. Recompute the correlation with PySCF's MP2 driver as an independent contraction check. The calculations share the same HF orbitals, so this does not validate basis convergence.

```python
from pyscf import ao2mo,mp

def correlation(mf):
    mask = mf.mo_occ>0
    O,V = mf.mo_coeff[:,mask],mf.mo_coeff[:,~mask]
    eo,ev = mf.mo_energy[mask],mf.mo_energy[~mask]
    diff = eo[:,None]-ev
    denom = diff[:,:,None,None]+diff[None,None,:,:]
    G = ao2mo.general(mf.mol,(O,V,O,V),compact=False).reshape(denom.shape)
    assert denom.max()<0
    return np.sum(G*(2*G-G.transpose(0,3,2,1))/denom)

def refined(x):
    mf = electronic(x,"FCCFHHHH",basis="6-31g(d)")
    corr = correlation(mf)
    other = mp.MP2(mf).kernel()[0]
    assert abs(other-corr)<1e-7
    return mf.e_tot,mf.e_tot+corr

levels_high = np.array([refined(x) for x in structures.values()])
energies = np.column_stack([[rec[0] for rec in records.values()],levels_high])
delta = (energies[0]-energies[1])*kcal
labels = ["HF small","HF larger","MP2 larger"]
print("Electronic gauche minus anti / kcal mol^-1",delta)

for name,row in zip(structures,energies):
    print(name,"E / hartree",row)
print("Correlation effect on the relative energy",delta[2]-delta[1])
print("Relative free energies at 298.15 K",delta+thermal_gap)
assert np.sign(delta[0])!=np.sign(delta[1]) and np.sign(delta[1])!=np.sign(delta[2])
```

```text
Electronic gauche minus anti / kcal mol^-1 [-0.3289188  0.3199832 -0.2003508]
gauche E / hartree [-273.1987772 -276.9142848 -277.5162081]
anti E / hartree [-273.198253  -276.9147947 -277.5158888]
Correlation effect on the relative energy -0.5203340639965852
Relative free energies at 298.15 K [-0.2108027  0.4380994 -0.0822347]
```

## 5 · From per-well free energies to family probabilities

The probability of a family with $d_i$ equivalent wells is proportional to $d_i\exp(-G_i/RT)$. We have two equivalent gauche orientations and one anti well. The factor two counts separate wells in conformational space. Rotational symmetry numbers have already removed equivalent orientations of each rigid molecule.

```math
\frac{p_g}{p_a}=\frac{d_g}{d_a}\exp[-(G_g-G_a)/(RT)],\qquad
p_g=\frac{1}{1+(d_a/d_g)\exp[(G_g-G_a)/(RT)]}.
```

Equal probabilities occur at $\Delta G=RT\ln(d_g/d_a)$. A slightly less favorable per-well free energy can still give the more abundant family. A stable implementation subtracts the largest log weight before exponentiation. This leaves ratios invariant and prevents overflow from large absolute electronic energies.

```python
def populations(G,counts,T):
    G = np.asarray(G,dtype=float)
    counts = np.asarray(counts,dtype=float)
    if T<=0 or G.shape!=counts.shape or np.any(counts<=0):
        raise ValueError("Positive temperature and one positive multiplicity per energy")
    z = np.log(counts)-(G-G.min())/(R*T)
    weights = np.exp(z-z.max())
    return weights/weights.sum()

def fraction(gap,T,n=2):
    return populations([gap,0.],[n,1],T)[0]

for name,de in zip(labels,delta):
    dg = de+thermal_gap
    p = fraction(dg,T0)
    expanded = populations([dg,dg,0.],[1,1,1],T0)
    assert np.isclose(p,expanded[:2].sum())
    print(name,"gauche family",round(p,4),"if counted only once",round(fraction(dg,T0,1),4))
print("Equal-population threshold / kcal mol^-1",R*T0*np.log(2))
```

```text
HF small gauche family 0.7406 if counted only once 0.588
HF larger gauche family 0.4884 if counted only once 0.3231
MP2 larger gauche family 0.6968 if counted only once 0.5346
Equal-population threshold / kcal mol^-1 0.4106792724182964
```

## 6 · Inspect what reverses the prediction

The three electronic columns separate a basis change from a correlation correction. Each method uses the same multiplicity and thermal correction. Compare the energy bars to the threshold and then inspect the predicted population. The electronic ordering changes twice. A comparison of populations must include the entropy of the second gauche orientation.

```python
fig,(ax,bx) = plt.subplots(1,2,figsize=(10.7,3.8),layout="constrained")
pos = np.arange(3)
ax.bar(pos-.17,delta,.34,color=ink,label="Electronic")
ax.bar(pos+.17,delta+thermal_gap,.34,color=sea,label="Per-well ΔG")
ax.axhline(R*T0*np.log(2),ls="--",color=rust,label="Equal populations")
ax.set(title="Gauche − anti",ylabel="Difference / (kcal/mol)",ylim=(-.43,.74))
for n,col in [(1,gold),(2,sea)]:
    bx.bar(pos+(n-1.5)*.34,[fraction(d+thermal_gap,T0,n) for d in delta],.34,color=col,label=f"{n} gauche well(s)")
bx.set(title="Gauche family at 298.15 K",ylim=(0,1.13),ylabel="Probability")
for a in (ax,bx):
    a.set_xticks(pos,labels,fontsize=9)
    a.legend(fontsize=8,ncol=2)
show(fig)
```

![Electronic and corrected conformer differences at three levels beside populations with and without gauche multiplicity.](../../figures/33-ensemble-ranking-1.png)

## 7 · Propagate an error in relative energy

Differentiate the normalized weight with respect to the per-well gap,

```math
\frac{\partial p_g}{\partial\Delta G}=-\frac{p_g(1-p_g)}{RT}.
```

Sensitivity is largest near equal probabilities. Vary an additive electronic error and choose the temperature. The shaded range below represents the consequences of a specified ±0.30 kcal/mol perturbation. It is a sensitivity interval with no statistical coverage claim. Every temperature recomputes the rotational and vibrational logarithms.

```python
def panel(temperature,level):
    j = labels.index(level)
    T = temperature
    corr = correction(T)
    gap = delta[j]+corr[0]-corr[1]
    eps = np.linspace(-1,1,101)
    grid = np.arange(100,601,5)
    vals = np.array([delta[j]+np.array([1.,-1.])@correction(t) for t in grid])
    def curve(error):
        return np.array([fraction(d+error,t) for d,t in zip(vals,grid)])
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    ax.plot(eps,[fraction(gap+z,T) for z in eps],color=ink)
    ax.axvspan(-.3,.3,color=sea,alpha=.14)
    ax.scatter(0,fraction(gap,T),color=rust,s=75,zorder=4)
    ax.set(title=f"{level} at {T} K",xlabel="Gap perturbation / (kcal/mol)",ylabel="Gauche probability",ylim=(0,1))
    bx.fill_between(grid,curve(.3),curve(-.3),color=sea,alpha=.18)
    bx.plot(grid,curve(0),color=sea)
    bx.scatter(T,fraction(gap,T),color=rust,s=75,zorder=4)
    bx.set(title="Sensitivity to ±0.30 kcal/mol",xlabel="Temperature / K",ylabel="Gauche probability",ylim=(0,1))
    return fig

explore(panel,temperature=widgets.IntSlider(min=100,max=600,value=300,step=5,description="Kelvin",continuous_update=False),
        level=widgets.ToggleButtons(options=labels,value=labels[2]))
```

![Temperature and model controls show the effect of a relative energy perturbation on conformer populations.](../../figures/33-ensemble-ranking-2.png)

## 8 · Worked audit · did the arithmetic or the chemistry change?

Test the analytic sensitivity at the correlated result and check invariance to an arbitrary common energy shift. Then compare the change in the larger-basis HF and MP2 energy differences against the imposed sensitivity interval. The interval width was a choice. A spread between approximations is not a calibrated uncertainty.

```python
d = delta[2]+thermal_gap
p = fraction(d,T0)
h = .0001
slope = (fraction(d+h,T0)-fraction(d-h,T0))/(2*h)
print("Probability change per kcal/mol",slope)
assert np.isclose(slope,-p*(1-p)/(R*T0))
assert np.isclose(p,populations([d-170000,-170000],[2,1],T0)[0])
print("Change in ΔE upon adding MP2",delta[2]-delta[1])
```

```text
Probability change per kcal/mol -0.356605269521415
Change in ΔE upon adding MP2 -0.5203340639965852
```

## 9 · What to improve first

A defensible higher-accuracy study would reoptimize both families, check vibrational stability again, assess basis convergence and replace the soft torsion with a tested treatment. The comparison here isolates the effect of exchanging electronic energies at fixed geometry. These gas-phase populations are conditional on the models. They are neither a solution-phase prediction nor a measurement.

## Reading and source map

- [Franco et al. (2008)](https://doi.org/10.1021/ct800014w) study the conformational energy differences at correlated levels. Compare the basis and geometry conventions.
- [Grimme et al. (2021)](https://doi.org/10.1021/acs.jpca.1c00971) discuss conformer ensembles and free energies. [PySCF MP2 source](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/mp/mp2.py) exposes direct and exchange contributions and a memory-aware iteration over occupied orbitals.
- For the assumptions behind the thermal correction revisit [Chapter 32](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/conformers/32-thermochemistry.md).

---

[From molecular Hessians to free energies](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/conformers/32-thermochemistry.md)