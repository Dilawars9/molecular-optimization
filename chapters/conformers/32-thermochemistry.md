# 32 · From molecular Hessians to free energies

[← 31](../conformers/31-conformer-search.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 33](../conformers/33-ensemble-ranking.md)  |  Helpful first [02](../foundations/02-hessian.md) · [31](../conformers/31-conformer-search.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/32-thermochemistry.ipynb) · [Notebook](../../notebooks/32-thermochemistry.ipynb)

**Can vibrations reverse a conformer ranking?** Compute analytic RHF/STO-3G Hessians for gauche and anti 1,2-difluoroethane. Derive the rotational and vibrational partition functions, evaluate each contribution to their relative free energy and test sensitivity to low frequencies.

## 1 · Start from audited structures

Use one representative per family. These independent optimizations with the Chapter 31 driver started at 60° and 180° and give the same wells as the grid search. Positions are in bohr with atom order F, C, C, F, H, H, H, H. No files need to be uploaded. We will recompute the gradient before using a Hessian. The two gauche orientations enter separately through a multiplicity in Chapter 33.

The target is the difference $G_g-G_a$ for two gas-phase structures of the same molecule, with identical electronic multiplicity. Translational and common ideal-gas standard-state factors cancel. The absolute Gibbs energy requires more terms than we calculate here.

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

## 2 · Classify each candidate in mass-weighted coordinates

For Cartesian $H$ and diagonal masses repeated three times, form $K=M^{-1/2}HM^{-1/2}$. Translate the center of mass to zero and build rigid columns from the mass-weighted translations and rotations. Use a full SVD to extract their complement $Q$. A nonlinear eight-atom molecule has $24-6=18$ vibrations. Diagonalize $Q^TKQ$.

For a positive numerical eigenvalue $d_i$ in atomic energy and length units with masses in u,

```math
\tilde\nu_i=\frac{1}{2\pi c}\sqrt{\frac{d_i E_h}{a_0^2m_u}}.
```

Use $c$ in meters per second and divide by 100 to obtain inverse centimeters. An imaginary mode is grounds to revisit the structure. Taking its absolute value would incorrectly assign a bound partition function to an unstable direction.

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
```

## 3 · Sum a quantum oscillator exactly

Introduce the temperature $\Theta_i=h c\tilde\nu_i/k_B$, converting inverse centimeters to inverse meters. The energy levels are $(n+1/2)k_B\Theta_i$. Sum their Boltzmann weights as a geometric series,

```math
q_i=\frac{\exp[-\Theta_i/(2T)]}{1-\exp[-\Theta_i/T]},\qquad
-RT\ln q_i=\tfrac12 R\Theta_i+RT\ln(1-e^{-\Theta_i/T}).
```

The first term is zero-point energy (ZPE). The second is negative, especially for low frequencies. For independent oscillators partition functions multiply, so logarithms add. Evaluate $1-\exp(-u)$ using `-expm1(-u)` to preserve small values.

Differentiating at fixed frequencies gives the mode entropy

```math
S_i=R\left[\frac{u_i}{e^{u_i}-1}-\ln(1-e^{-u_i})\right],\qquad u_i=\Theta_i/T.
```

As $u_i$ approaches zero this grows approximately as $R(1-\ln u_i)$. Large-amplitude torsions can violate the harmonic assumption long before this divergence. We will perturb the treatment of the low modes explicitly.

## 4 · Include the rigid rotor

Compute the inertia tensor about the center of mass,

```math
I=\sum_A m_A[(r_A^Tr_A)I_3-r_A r_A^T].
```

With principal moments in kg m² the high-temperature nonlinear rotor partition function is

```math
q_{\rm rot}=\frac{\sqrt\pi}{\sigma}
\prod_{j=1}^{3}\left(\frac{8\pi^2 k_BT I_j}{h^2}\right)^{1/2}.
```

The three factors arise by integrating three independent components of angular momentum in principal axes. The orientation volume is $8\pi^2$, the phase-space cell is $h^3$ and the proper rotational symmetry number removes repeated orientations. Use two for each idealized conformer. The identical divisor cancels in this difference. It does not count the two mirror-related gauche wells.

## 5 · Assemble in kcal per mole

Use the molar gas constant divided by 4184. The function returns three separate terms so we can inspect their signs. An optional cutoff replaces the frequency only inside the thermal logarithm. It is a sensitivity experiment. A fitted hindered rotor would require an additional potential scan.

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

T = 298.15
for name,(e,f,I) in records.items():
    print(name,"E / Eh",e,"frequencies / cm^-1",f.round(1))
    print("Moments / kg m²",*[f"{v:.4e}" for v in I])
    print("ZPE, vibrational thermal, rotation / kcal mol^-1",thermal(f,I,T))

def contributions(T,cut=0.):
    (eg,fg,Ig),(ea,fa,Ia) = records["gauche"],records["anti"]
    return np.r_[(eg-ea)*kcal,thermal(fg,Ig,T,cut=cut)-thermal(fa,Ia,T,cut=cut)]
parts = contributions(T)
print("Gauche minus anti",parts,"sum",sum(parts))
```

```text
gauche E / Eh -273.1987771687354 frequencies / cm^-1 [ 113.6  327.5  529.4 1021.4 1054.6 1257.7 1351.  1370.7 1437.4 1482.7
 1672.4 1699.5 1798.8 1805.3 3546.6 3550.7 3659.  3664.1]
Moments / kg m² 4.8365e-46 1.7643e-45 2.0034e-45
ZPE, vibrational thermal, rotation / kcal mol^-1 [44.8062846 -0.7084001 -5.9591283]
anti E / Eh -273.1982530032225 frequencies / cm^-1 [  88.1  313.8  493.7  911.1 1187.6 1297.6 1354.2 1367.4 1415.6 1512.5
 1581.  1734.2 1809.9 1822.9 3549.9 3552.5 3657.9 3669.8]
Moments / kg m² 2.6103e-46 2.2644e-45 2.4200e-45
ZPE, vibrational thermal, rotation / kcal mol^-1 [44.773741  -0.8467799 -5.9063211]
Gauche minus anti [-0.3289188  0.0325435  0.1383798 -0.0528072] sum -0.21080270286799102
```

## 6 · Check thermodynamic and geometric invariants

A center-of-mass shift cannot change the principal moments. Check the electronic input by demanding eighteen positive vibrations for each structure. Independently differentiate the vibrational free energy with temperature and compare the negative slope with the analytical entropy. Keep the ZPE in this derivative to verify that a constant contribution drops out.

```python
for name,(e,f,I) in records.items():
    assert np.allclose(moments(structures[name]+[3.,-1.,5.],mass)/I,1.)
    u = const.h*const.c*100*f/(const.k*T)
    entropy = R*np.sum(u/np.expm1(u)-np.log(-np.expm1(-u)))
    h = .01
    numerical = (sum(thermal(f,I,T-h)[:2])-sum(thermal(f,I,T+h)[:2]))/(2*h)
    print(name,"vibrational entropy / cal mol^-1 K^-1",entropy*1000,"difference",entropy-numerical)
    assert abs(entropy-numerical)<1e-9
```

```text
gauche vibrational entropy / cal mol^-1 K^-1 5.348893022233607 difference -1.385731807079793e-13
anti vibrational entropy / cal mol^-1 K^-1 6.012924346832934 difference -4.35684474608955e-14
```

## 7 · Which modes govern the correction?

Order modes by frequency within each conformer. Equal rank need not imply the same normal motion. Compare the cumulative thermal term to identify which part of the spectrum matters most. Use a logarithmic frequency axis so the low modes remain visible.

```python
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
for (name,(e,f,I)),col in zip(records.items(),[sea,rust]):
    k = np.arange(1,len(f)+1)
    u = const.h*const.c*100*f/(const.k*T)
    ax.semilogy(k,f,"o-",color=col,label=name)
    bx.plot(k,np.cumsum(R*T*np.log(-np.expm1(-u))),"o-",color=col,ms=4)
ax.set(title="Positive vibrational modes",xlabel="Rank",ylabel="Wavenumber / cm⁻¹")
ax.legend()
bx.set(title="Accumulated thermal term at 298 K",xlabel="Rank",ylabel="Contribution / (kcal/mol)")
show(fig)
```

![Difluoroethane mode spectra and cumulative thermal vibrational terms for the two conformers.](../../figures/32-thermochemistry-1.png)

## 8 · Inspect temperature and a low-frequency cutoff

Move the temperature while comparing the electronic, zero-point, thermal vibration and rotation contributions. Then switch the cutoff from zero to 150 inverse centimeters. The electronic term and ZPE must stay fixed. The change in total free energy measures sensitivity to one modeling decision.

```python
def panel(temperature,cutoff):
    grid = np.arange(100,601,5)
    cut = float(cutoff)
    data = contributions(temperature,cut)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.4,3.7),layout="constrained")
    ax.bar(["Electronic","ZPE","Thermal","Rotor"],data,color=[ink,gold,sea,rust])
    ax.set(title=f"Gauche − anti  ·  {temperature} K",ylabel="Difference / (kcal/mol)")
    bx.plot(grid,[sum(contributions(t)) for t in grid],"--",color=ink,label="Harmonic")
    bx.plot(grid,[sum(contributions(t,cut)) for t in grid],color=sea,label=f"Floor {cutoff} cm⁻¹")
    bx.scatter(temperature,sum(data),s=80,color=rust,zorder=4)
    bx.set(title="Per-well free energy difference",xlabel="Temperature / K",ylabel="ΔG / (kcal/mol)")
    bx.legend()
    return fig

explore(panel,temperature=widgets.IntSlider(min=100,max=600,value=300,step=5,description="Kelvin",continuous_update=False),
        cutoff=widgets.ToggleButtons(options=["0","100","150"],value="100"))
```

![Free energy components and temperature response with an adjustable low-frequency threshold.](../../figures/32-thermochemistry-2.png)

## 9 · Worked investigation · distinguish thermal and electronic uncertainty

Find the temperature-dependent correction required to reverse the electronic ranking. At a fixed temperature the critical electronic difference equals the negative sum of the other terms. Compare this threshold with the available electronic energy. In Chapter 33 we change the electronic model while keeping these structures and thermal terms fixed.

```python
for T in [150.,298.15,500.]:
    v = contributions(T)
    print(T,"critical electronic difference",-sum(v[1:]),"current total",v.sum())
    assert np.allclose(v[:2],contributions(T,150.)[:2])
```

```text
150.0 critical electronic difference -0.05380140680023604 current total -0.27511741852142574
298.15 critical electronic difference -0.11811612245367076 current total -0.21080270286799102
500.0 critical electronic difference -0.22163909957130468 current total -0.1072797257503571
```

A low-frequency cutoff cannot establish a true conformational entropy. A hindered-rotor calculation would need a torsional potential, an appropriate inertia and careful treatment of the wells already counted in the partition sum. Replacing a harmonic mode and also adding its full contribution a second time would double count that degree of freedom.

## Reading and source map

- [PySCF thermochemistry](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/hessian/thermo.py) includes full ideal-gas terms. Compare its symmetry, unit and frequency conventions with this relative calculation.
- [Grimme (2012)](https://doi.org/10.1002/chem.201200497) and [GoodVibes](https://doi.org/10.12688/f1000research.22758.1) discuss treatments of low modes. The simple thermal floor here isolates sensitivity.
- [SciPy constants](https://docs.scipy.org/doc/scipy/reference/constants.html) and [NIST isotope masses](https://physics.nist.gov/PhysRefData/Compositions/index.html) specify the conversions.

---

[Searching conformers of 1,2-difluoroethane](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/conformers/31-conformer-search.md) · [Ranking conformers and auditing populations](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/conformers/33-ensemble-ranking.md)