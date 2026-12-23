# Reading and implementation notes

[Learning guide](README.md#learning-guide) · [BibTeX for the core reading](REFERENCES.bib)

Each chapter includes direct links to the relevant PySCF source. The online documentation can change. The saved outputs used PySCF 2.15.0. To read exactly what is running in your notebook, insert this after creating a mean-field object called `mf`.

```python
import inspect
import pyscf
from pyscf.grad import rhf
from pyscf.hessian import thermo

print(pyscf.__version__)
print(inspect.getsource(mf.energy_elec))
print(inspect.getsource(rhf.grad_elec))
print(inspect.getsource(thermo.harmonic_analysis))
```

## Core reading

| Where to start | What to look for |
| --- | --- |
| [Morse (1929), Physical Review 34, 57–64](https://doi.org/10.1103/PhysRev.34.57) | In [01](chapters/foundations/01-energy-landscapes.md) identify the dissociation limit and differentiate the potential at its minimum. The notebook obtains its own parameters from finite-basis FCI. |
| [Sun et al. (2020), Journal of Chemical Physics 153, 024109](https://doi.org/10.1063/5.0006074) | Follow how a PySCF molecule, a mean-field solver and subsequent electronic calculations share orbitals and integrals. |
| [Nocedal and Wright (2006), Numerical Optimization](https://doi.org/10.1007/978-0-387-40065-5) | Chapters 2 and 3 connect the directional derivative in 01 to the positive-definiteness and convergence tests in [02](chapters/foundations/02-hessian.md). |
| [Wang and Song (2016), Journal of Chemical Physics 144, 214108](https://doi.org/10.1063/1.4952956) | Compare the global translations and rotations removed in 02 with relative fragment motions that matter when optimizing molecular complexes. |
| [Pulay (1969), Molecular Physics 17, 197–204](https://doi.org/10.1080/00268976900100941) | In [03](chapters/foundations/03-derivatives.md) trace the energy-weighted density back to the derivative of orbital orthonormality. |
| [Fornberg (1988), Mathematics of Computation 51, 699–706](https://doi.org/10.1090/S0025-5718-1988-0935077-0) | Compare recursive stencil construction with the small moment systems used for hydrogen fluoride. |
| [Baydin et al. (2018), JMLR 18, 1–43](https://jmlr.org/papers/v18/17-468.html) | Follow reverse accumulation through the normalization and Coulomb contractions in 03. |

## From a paper to a running optimizer

Read [Nocedal and Wright](https://doi.org/10.1007/978-0-387-40065-5) alongside the experiments. Use chapters 2–3 for descent and line searches, 6–7 for secant updates and 4 for trust regions. The notebooks use readable loops and explicit diagnostics. Their numerical choices are documented in the chapters.

| Experiment | Original work | Locate this operation in the notebook |
| --- | --- | --- |
| [04 · Preconditioning](chapters/classical-optimization/04-gradient-descent.md) | [Lindh et al. (1995)](https://doi.org/10.1016/0009-2614(95)00646-L) | Compare a geometry-dependent model Hessian with the fixed radial and tangent stiffnesses used by `descend`. What happens to the soft direction? |
| [05 · Sufficient decrease](chapters/classical-optimization/05-line-search.md) | [Armijo (1966)](https://doi.org/10.2140/pjm.1966.16.1) | Find the linear bound in `armijo`. Change the initial coefficient and count the rejected trials. |
| [05 · Curvature](chapters/classical-optimization/05-line-search.md) | [Wolfe (1969)](https://doi.org/10.1137/1011036) | Track how `strong_wolfe` changes the preferred endpoint. The paper discusses ascent. Our line search minimizes energy and uses the strong curvature condition. |
| [06 · Indefinite curvature](chapters/classical-optimization/06-newton.md) | [Baker (1986)](https://doi.org/10.1002/jcc.540070402) | Inspect `direction` and explain why its positive eigenvalue floor is useful for minimization but cannot select an uphill transition-state mode. |
| [07 · Variable metric](chapters/classical-optimization/07-quasi-newton.md) | [Fletcher (1970)](https://doi.org/10.1093/comjnl/13.3.317) | Multiply the direct and inverse updates for the first measured water pair. Which two rank-one terms enforce the secant equation? |
| [07 · Limited storage](chapters/classical-optimization/07-quasi-newton.md) | [Nocedal (1980)](https://doi.org/10.1090/S0025-5718-1980-0572855-7) | Step through `two_loop` in both directions. Replay the same pairs with the same initial matrix to verify the action on a vector. |
| [08 · Radius-constrained step](chapters/classical-optimization/08-trust-regions.md) | [Moré and Sorensen (1983)](https://doi.org/10.1137/0904038) | Inspect `certify`. At planar ammonia, check why the singular shifted system needs an additional eigenvector component. |
| [08 · Truncated CG](chapters/classical-optimization/08-trust-regions.md) | [Steihaug (1983)](https://doi.org/10.1137/0720042) | Trace the exit branches of `truncated`. Explain why the generated space can omit the unstable direction even when a Hessian product is exact. |

## Source code comparisons

- In 04–08, `solve` creates a self-consistent electronic solution. The [RHF gradient](https://pyscf.org/_modules/pyscf/grad/rhf.html) differentiates the electronic and nuclear terms. The [RHF Hessian](https://pyscf.org/_modules/pyscf/hessian/rhf.html) includes the orbital response. These derivatives feed our Python geometry loops.
- In 05, compare the accepted set with [SciPy line_search](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.line_search.html). A different valid coefficient is possible.
- In 07, compare the relative curvature test with [SciPy BFGS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.BFGS.html) and its exception strategies.
- In 08, compare a dense trust-region solve with the Hessian-product interfaces in the [SciPy optimization tutorial](https://docs.scipy.org/doc/scipy/tutorial/optimize.html).

## Internal coordinates and the peroxide calculations

These papers cover different parts of the geometry problem. The numerical values in the chapters come from the notebooks' own calculations. The peroxide example uses RHF/6-31G(d) so the rigid, constrained and unrestricted results share one electronic model.

| Chapter | Reading | Question to take back to the code |
| --- | --- | --- |
| [09 · Torsion conventions](chapters/molecular-optimization/09-molecular-coordinates.md) | [Senent, Fernández-Herrera and Smeyers (2000)](https://doi.org/10.1016/S1386-1425(99)00267-X) | What information beyond a rigid electronic energy scan enters the calculation of torsional energy levels? |
| [10 · Redundancy](chapters/molecular-optimization/10-wilson-matrix.md) | [Pulay and Fogarasi (1992)](https://doi.org/10.1063/1.462844) and [Bakken and Helgaker (2002)](https://doi.org/10.1063/1.1515483) | Why can two internal gradients describe exactly the same Cartesian force? Inspect the null space and projectors. |
| [11 · Finite steps](chapters/molecular-optimization/11-back-transformation.md) | [Kabsch (1976)](https://doi.org/10.1107/S0567739476001873) and [Hermes et al. (2021)](https://doi.org/10.1063/5.0060146) | Compare the effect of removing rigid motions with the problem of reaching a finite target on a curved coordinate manifold. |
| [12 · Initial curvature](chapters/molecular-optimization/12-model-hessians.md) | [Lindh et al. (1995)](https://doi.org/10.1016/0009-2614(95)00646-L) and [the numerical parameter table](https://trygvehelgaker.no/Publications/JChemPhys_117_09160_2002.pdf#page=6) | Which stiffnesses change when only the OO length changes? Which couplings does the diagonal model omit? |
| [13 · Constrained scans](chapters/molecular-optimization/13-constrained-scans.md) | [Qiu et al. (2020)](https://doi.org/10.1063/5.0009232) | How could a different initial conformer or propagation direction change a relaxed profile? |
| [14 · Geometry optimizer](chapters/molecular-optimization/14-geometry-optimizer.md) | [Wang and Song (2016)](https://doi.org/10.1063/1.4952956) and [geomeTRIC's implementation guide](https://geometric.readthedocs.io/en/latest/how-it-works.html) | Which components do the teaching and reference runs share? Which decisions about coordinates, curvature and acceptance are independent? |

### Trace the production reference

Follow [PySCF's geometry interface](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/geomopt/geometric_solver.py) into [geomeTRIC's coordinate definitions](https://github.com/leeping/geomeTRIC/blob/master/geometric/internal.py) and [optimization loop](https://github.com/leeping/geomeTRIC/blob/master/geometric/optimize.py). For the actual installed versions, run this after the installation cell in Chapter 14.

```python
import inspect
import geometric
from geometric.internal import InternalCoordinates
from pyscf.geomopt import geometric_solver

print(geometric.__version__)
print(inspect.getsource(geometric_solver.kernel))
print(inspect.getsource(InternalCoordinates.wilsonB))
```

The constrained example in 14 locks one primitive by its index. Compare this choice with the [geomeTRIC constraints documentation](https://geometric.readthedocs.io/en/latest/constraints.html), which uses a separate input file and one-based atom numbering.

## Implementation companions

- [Goings on molecular integrals](https://joshuagoings.com/assets/integrals.pdf) and [Autograd source](https://github.com/HIPS/autograd) support the last experiment in 03. The Gaussian implementation is restricted to s functions on two hydrogen centers.
- [NIST isotope masses](https://physics.nist.gov/PhysRefData/Compositions/index.html) and [SciPy constants](https://docs.scipy.org/doc/scipy/reference/constants.html) give the inputs for the unit conversion in 02.
- [PySCF geometry optimization](https://pyscf.org/user/geomopt.html) connects analytic gradients to production optimizers. Compare their stopping criteria to the explicit Cartesian stationarity test in 02.

## Transition structures and reaction paths

Read the method and the chemical example together. The electronic energies and force histories are computed in the notebooks. The papers supply algorithmic context and examples at their own levels of theory.

| Chapter | Method and example | Question to take back to the code |
| --- | --- | --- |
| [15 · Mode following](chapters/transition-states/15-mode-following.md) | [Baker (1986)](https://doi.org/10.1002/jcc.540070402) and [PySCF vibrational analysis](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/hessian/thermo.py) | Why do unit masses work for the saddle search while the frequency check requires isotope masses? |
| [16 · Partitioned RFO](chapters/transition-states/16-rational-function.md) | [Banerjee et al. (1985)](https://doi.org/10.1021/j100247a015), [geomeTRIC transition states](https://geometric.readthedocs.io/en/latest/transition.html) and [Wladkowski et al. on fluoride exchange (1994)](https://doi.org/10.1021/j100102a018) | Which two shifted systems are solved? Why would the mean of the C–F distances miss substitution? |
| [17 · IRC](chapters/transition-states/17-intrinsic-reaction-coordinate.md) | [Fukui (1981)](https://doi.org/10.1021/ar00072a001), [Ishida et al. on HNC → HCN (1977)](https://doi.org/10.1063/1.434152) and [Gonzalez and Schlegel (1989)](https://doi.org/10.1063/1.456010) | How does a constrained path step differ from the explicit midpoint step? Which quantities change with isotope mass? |
| [18 · NEB](chapters/transition-states/18-nudged-elastic-band.md) | [Henkelman and Jónsson on tangents (2000)](https://doi.org/10.1063/1.1323224), [Henkelman et al. on climbing images (2000)](https://doi.org/10.1063/1.1329672) and [Broyden (1965)](https://doi.org/10.1090/S0025-5718-1965-0198670-6) | Which force component is removed and then restored with the opposite sign? Why restart the inverse Jacobian? |
| [19 · Strings and geodesics](chapters/transition-states/19-string-and-geodesics.md) | [E, Ren and Vanden-Eijnden (2007)](https://doi.org/10.1063/1.2720838), [Zhu, Thompson and Martínez (2019)](https://doi.org/10.1063/1.5090303) and [geodesic-interpolate](https://github.com/virtualzx-nad/geodesic-interpolate) | Where does the first electronic gradient enter? Which quantities distinguish a well-spaced string from a stationary structure? |

### Compare the implementations

Start with [PySCF's RHF gradient](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/grad/rhf.py) and follow its nine Cartesian components through `fg` in 17 and `evaluate` in 18–19. The former divides by square roots of mass. The latter multiplies by a fixed chart Jacobian transpose. The same molecule can have different downhill curves under those two metrics. Compare `forces` with [ASE's NEB source](https://gitlab.com/ase/ase/-/blob/master/ase/mep/neb.py) and `residual` with the geodesic reference implementation. The notebooks use a fixed climbing index after the first relaxation and a custom regularized embedding for the initial string.

## Further reading on reaction paths

The ammonia scan in 02 probes one line through a saddle. A path between two minima is a separate optimization problem. [Reproducible orchestration of best practices for reaction path optimization with the nudged elastic band (2026)](https://doi.org/10.1016/j.mex.2026.103899) gives a workflow perspective. [Locating Ab Initio Transition States via Approximate Geodesics on Machine Learned Potential Energy Surfaces](https://arxiv.org/abs/2507.17968) is a research extension on path initialization. Compare the computational budget of those approaches with the gradient counts in 17–19.

## Modern methods

| Chapters | Primary reading | Question for the implementation |
| --- | --- | --- |
| [20](chapters/modern-methods/20-hessian-products.md) | [Lanczos (1950)](https://doi.org/10.6028/jres.045.026) and [Steihaug (1983)](https://doi.org/10.1137/0720042) | Which products serve both an eigenvalue search and a Newton solve? How can a small residual hide a missed mode? |
| [21](chapters/modern-methods/21-gaussian-processes.md) | [Denzel and Kästner](https://doi.org/10.1063/1.5017103) and [Schmitz and Christiansen](https://doi.org/10.1063/1.5009347) | Locate the two derivative signs and the variance reduction in `posterior`. |
| [22](chapters/modern-methods/22-learned-preconditioning.md) | [Xie and Bowman](https://doi.org/10.1021/ct9004917), [Yang et al.](https://doi.org/10.1063/5.0049665) and [Wu et al.](https://doi.org/10.1021/acs.jctc.6c00554) | Contrast learning invariant energies with learning the negative-curvature direction. Which information does eigenvalue clipping destroy? |
| [23](chapters/modern-methods/23-optimizer-benchmarks.md) | [Dolan and Moré](https://doi.org/10.1007/s101070100263) and [Shajan et al.](https://doi.org/10.1021/acs.jctc.3c00188) | What is the denominator of a performance profile when every solver fails on one case? |

## Excited states and crossings

- **[24–25 · Formaldehyde](chapters/excited-states/24-excited-gradients.md)**. Read [Dreuw and Head-Gordon](https://doi.org/10.1021/cr0505627) alongside [PySCF's response gradient](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/grad/tdrhf.py). Separate the singlet block, orbital response, gradient and root-selection policy.
- **[26–27 · Neutral H₃](chapters/excited-states/26-branching-plane.md)**. [Bearpark et al.](https://doi.org/10.1016/0009-2614(94)00433-1) and [Maeda et al.](https://doi.org/10.1021/ct1000268) study crossing searches. Our two constraints are explicit matrix entries in a local frame obtained from determinant overlaps.
- **[28 · Geometric phase](chapters/excited-states/28-geometric-phase.md)**. Compare [Berry's phase](https://doi.org/10.1098/rspa.1984.0023) with the [hydrogen exchange application](https://pubmed.ncbi.nlm.nih.gov/16109876/). Reversing one eigenvector must change two neighboring links.
- **[29–30 · Methylene](chapters/excited-states/30-minimum-energy-crossing.md)**. [Harvey et al.](https://doi.org/10.1007/s002140050309) describe noninteracting crossings. [Marie and Burton](https://doi.org/10.1021/acs.jpca.3c00603) illustrate pitfalls in state selection. The FCI basis and optimizations here are our own examples.

## Conformers and free energies

Follow [the difluoroethane search](chapters/conformers/31-conformer-search.md) into [thermal corrections](chapters/conformers/32-thermochemistry.md) and [MP2 ranking](chapters/conformers/33-ensemble-ranking.md).

- [Franco et al.](https://doi.org/10.1021/ct800014w) motivate checking correlation and basis dependence. Compare their treatment of geometry with our fixed-geometry comparison.
- [Grimme (2012)](https://doi.org/10.1002/chem.201200497) and [GoodVibes](https://doi.org/10.12688/f1000research.22758.1) motivate the sensitivity study. The simple cutoff used in 32 changes only the thermal logarithm.
- [Grimme et al. (2021)](https://doi.org/10.1021/acs.jpca.1c00971) place individual structures in a broader ensemble framework. Identify each place a multiplicity or symmetry factor enters.

[Return to the learning guide](LEARNING.md) · [BibTeX](REFERENCES.bib)
