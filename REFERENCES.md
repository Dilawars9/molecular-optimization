# Reading and implementation notes

[Learning guide](README.md#learning-guide) · [BibTeX for the core reading](references.bib)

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
| [Morse (1929), Physical Review 34, 57–64](https://doi.org/10.1103/PhysRev.34.57) | In [01](chapters/01-energy-landscapes.md) identify the dissociation limit and differentiate the potential at its minimum. The notebook obtains its own parameters from finite-basis FCI. |
| [Sun et al. (2020), Journal of Chemical Physics 153, 024109](https://doi.org/10.1063/5.0006074) | Follow how a PySCF molecule, a mean-field solver and subsequent electronic calculations share orbitals and integrals. |
| [Nocedal and Wright (2006), Numerical Optimization](https://doi.org/10.1007/978-0-387-40065-5) | Chapters 2 and 3 connect the directional derivative in 01 to the positive-definiteness and convergence tests in [02](chapters/02-hessian.md). |
| [Wang and Song (2016), Journal of Chemical Physics 144, 214108](https://doi.org/10.1063/1.4952956) | Compare the global translations and rotations removed in 02 with relative fragment motions that matter when optimizing molecular complexes. |
| [Pulay (1969), Molecular Physics 17, 197–204](https://doi.org/10.1080/00268976900100941) | In [03](chapters/03-derivatives.md) trace the energy-weighted density back to the derivative of orbital orthonormality. |
| [Fornberg (1988), Mathematics of Computation 51, 699–706](https://doi.org/10.1090/S0025-5718-1988-0935077-0) | Compare recursive stencil construction with the small moment systems used for hydrogen fluoride. |
| [Baydin et al. (2018), JMLR 18, 1–43](https://jmlr.org/papers/v18/17-468.html) | Follow reverse accumulation through the normalization and Coulomb contractions in 03. |

## From a paper to a running optimizer

Read [Nocedal and Wright](https://doi.org/10.1007/978-0-387-40065-5) alongside the experiments. Use chapters 2–3 for descent and line searches, 6–7 for secant updates and 4 for trust regions. The notebooks use readable loops and explicit diagnostics. Their numerical choices are documented in the chapters.

| Experiment | Original work | Locate this operation in the notebook |
| --- | --- | --- |
| [04 · Preconditioning](chapters/04-gradient-descent.md) | [Lindh et al. (1995)](https://doi.org/10.1016/0009-2614(95)00646-L) | Compare a geometry-dependent model Hessian with the fixed radial and tangent stiffnesses used by `descend`. What happens to the soft direction? |
| [05 · Sufficient decrease](chapters/05-line-search.md) | [Armijo (1966)](https://doi.org/10.2140/pjm.1966.16.1) | Find the linear bound in `armijo`. Change the initial coefficient and count the rejected trials. |
| [05 · Curvature](chapters/05-line-search.md) | [Wolfe (1969)](https://doi.org/10.1137/1011036) | Track how `strong_wolfe` changes the preferred endpoint. The paper discusses ascent. Our line search minimizes energy and uses the strong curvature condition. |
| [06 · Indefinite curvature](chapters/06-newton.md) | [Baker (1986)](https://doi.org/10.1002/jcc.540070402) | Inspect `direction` and explain why its positive eigenvalue floor is useful for minimization but cannot select an uphill transition-state mode. |
| [07 · Variable metric](chapters/07-quasi-newton.md) | [Fletcher (1970)](https://doi.org/10.1093/comjnl/13.3.317) | Multiply the direct and inverse updates for the first measured water pair. Which two rank-one terms enforce the secant equation? |
| [07 · Limited storage](chapters/07-quasi-newton.md) | [Nocedal (1980)](https://doi.org/10.1090/S0025-5718-1980-0572855-7) | Step through `two_loop` in both directions. Replay the same pairs with the same initial matrix to verify the action on a vector. |
| [08 · Radius-constrained step](chapters/08-trust-regions.md) | [Moré and Sorensen (1983)](https://doi.org/10.1137/0904038) | Inspect `certify`. At planar ammonia, check why the singular shifted system needs an additional eigenvector component. |
| [08 · Truncated CG](chapters/08-trust-regions.md) | [Steihaug (1983)](https://doi.org/10.1137/0720042) | Trace the exit branches of `truncated`. Explain why the generated space can omit the unstable direction even when a Hessian product is exact. |

## Source code comparisons

- In 04–08, `solve` creates a self-consistent electronic solution. The [RHF gradient](https://pyscf.org/_modules/pyscf/grad/rhf.html) differentiates the electronic and nuclear terms. The [RHF Hessian](https://pyscf.org/_modules/pyscf/hessian/rhf.html) includes the orbital response. These derivatives feed our Python geometry loops.
- In 05, compare the accepted set with [SciPy line_search](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.line_search.html). A different valid coefficient is possible.
- In 07, compare the relative curvature test with [SciPy BFGS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.BFGS.html) and its exception strategies.
- In 08, compare a dense trust-region solve with the Hessian-product interfaces in the [SciPy optimization tutorial](https://docs.scipy.org/doc/scipy/tutorial/optimize.html).

## Implementation companions

- [Goings on molecular integrals](https://joshuagoings.com/assets/integrals.pdf) and [Autograd source](https://github.com/HIPS/autograd) support the last experiment in 03. The Gaussian implementation is restricted to s functions on two hydrogen centers.
- [NIST isotope masses](https://physics.nist.gov/PhysRefData/Compositions/index.html) and [SciPy constants](https://docs.scipy.org/doc/scipy/reference/constants.html) give the inputs for the unit conversion in 02.
- [PySCF geometry optimization](https://pyscf.org/user/geomopt.html) connects analytic gradients to production optimizers. Compare their stopping criteria to the explicit Cartesian stationarity test in 02.

## Further reading on reaction paths

The ammonia scan in 02 probes one line through a saddle. A path between two minima is a separate optimization problem. [Reproducible orchestration of best practices for reaction path optimization with the nudged elastic band (2026)](https://doi.org/10.1016/j.mex.2026.103899) gives a workflow perspective. [Locating Ab Initio Transition States via Approximate Geodesics on Machine Learned Potential Energy Surfaces](https://arxiv.org/abs/2507.17968) is a research extension on path initialization. These methods are reading suggestions for later chapters.
