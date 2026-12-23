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

## Implementation companions

- [Goings on molecular integrals](https://joshuagoings.com/assets/integrals.pdf) and [Autograd source](https://github.com/HIPS/autograd) support the last experiment in 03. The Gaussian implementation is restricted to s functions on two hydrogen centers.
- [NIST isotope masses](https://physics.nist.gov/PhysRefData/Compositions/index.html) and [SciPy constants](https://docs.scipy.org/doc/scipy/reference/constants.html) give the inputs for the unit conversion in 02.
- [PySCF geometry optimization](https://pyscf.org/user/geomopt.html) connects analytic gradients to production optimizers. Compare their stopping criteria to the explicit Cartesian stationarity test in 02.

## Further reading on reaction paths

The ammonia scan in 02 probes one line through a saddle. A path between two minima is a separate optimization problem. [Reproducible orchestration of best practices for reaction path optimization with the nudged elastic band (2026)](https://doi.org/10.1016/j.mex.2026.103899) gives a workflow perspective. [Locating Ab Initio Transition States via Approximate Geodesics on Machine Learned Potential Energy Surfaces](https://arxiv.org/abs/2507.17968) is a research extension on path initialization. These methods are reading suggestions for later chapters.
