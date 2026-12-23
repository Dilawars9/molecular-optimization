# Learning guide

[Home](README.md) · [Theory and code](THEORY.md) · [Reading notes](REFERENCES.md) · [Python package](src/insideopt) · [Examples](examples)

**Choose a question.** The prerequisite numbers jump to the relevant calculation. Each Colab notebook includes its own data and setup. Run the cells in order on a CPU. The full text includes saved outputs and figures.

- [01–03 · Foundations](chapters/foundations/)
- [04–08 · Classical optimization](chapters/classical-optimization/)
- [09–14 · Molecular coordinates and optimization](chapters/molecular-optimization/)
- [15–19 · Transition states and paths](chapters/transition-states/)
- [20–23 · Modern methods](chapters/modern-methods/)
- [24–30 · Excited states and crossings](chapters/excited-states/)
- [31–33 · Conformers and free energies](chapters/conformers/)

## 01–03 · Foundations

| Read the full chapter | Helpful first | What you will calculate | Run |
| --- | --- | --- | --- |
| [01 · Reading a molecular energy landscape](chapters/foundations/01-energy-landscapes.md) | Start here | Rebuild RHF energy, explore dissociation and map water. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/01-energy-landscapes.ipynb) |
| [02 · What the Hessian tells us](chapters/foundations/02-hessian.md) | [01](chapters/foundations/01-energy-landscapes.md) | Remove rigid motion, change masses and classify vibrations. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/02-hessian.ipynb) |
| [03 · Computing and checking derivatives](chapters/foundations/03-derivatives.md) | [01](chapters/foundations/01-energy-landscapes.md) | Check analytic gradients, difference formulas and automatic differentiation. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/03-derivatives.ipynb) |

[Back to top](#learning-guide)

## 04–08 · Classical optimization

| Read the full chapter | Helpful first | What you will calculate | Run |
| --- | --- | --- | --- |
| [04 · Steepest descent and the choice of metric](chapters/classical-optimization/04-gradient-descent.md) | [01](chapters/foundations/01-energy-landscapes.md) · [03](chapters/foundations/03-derivatives.md) | Compare metrics and diagnose oscillating steps. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/04-gradient-descent.ipynb) |
| [05 · Line searches and the Wolfe conditions](chapters/classical-optimization/05-line-search.md) | [04](chapters/classical-optimization/04-gradient-descent.md) | Implement Armijo and strong Wolfe steps. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/05-line-search.ipynb) |
| [06 · Newton steps and negative curvature](chapters/classical-optimization/06-newton.md) | [02](chapters/foundations/02-hessian.md) · [03](chapters/foundations/03-derivatives.md) | Identify bad Newton directions and transform Hessians. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/06-newton.ipynb) |
| [07 · Learning curvature with BFGS and L-BFGS](chapters/classical-optimization/07-quasi-newton.md) | [05](chapters/classical-optimization/05-line-search.md) · [06](chapters/classical-optimization/06-newton.md) | Use secant equations to relax formaldehyde. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/07-quasi-newton.ipynb) |
| [08 · Trust regions and the hard case](chapters/classical-optimization/08-trust-regions.md) | [06](chapters/classical-optimization/06-newton.md) | Compare trust-region steps on water and ammonia. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/08-trust-regions.ipynb) |

[Back to top](#learning-guide)

## 09–14 · Molecular coordinates and optimization

| Read the full chapter | Helpful first | What you will calculate | Run |
| --- | --- | --- | --- |
| [09 · Cartesian and internal coordinates](chapters/molecular-optimization/09-molecular-coordinates.md) | [01](chapters/foundations/01-energy-landscapes.md) | Construct signed peroxide torsions. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/09-molecular-coordinates.ipynb) |
| [10 · The Wilson B matrix and redundant coordinates](chapters/molecular-optimization/10-wilson-matrix.md) | [03](chapters/foundations/03-derivatives.md) · [09](chapters/molecular-optimization/09-molecular-coordinates.md) | Derive the Wilson matrix and identify redundancy. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/10-wilson-matrix.ipynb) |
| [11 · From an internal step to Cartesian atoms](chapters/molecular-optimization/11-back-transformation.md) | [10](chapters/molecular-optimization/10-wilson-matrix.md) | Iterate a nonlinear Cartesian back-transformation. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/11-back-transformation.ipynb) |
| [12 · Model Hessians and coordinate scaling](chapters/molecular-optimization/12-model-hessians.md) | [06](chapters/classical-optimization/06-newton.md) · [10](chapters/molecular-optimization/10-wilson-matrix.md) | Build and scale geometry-dependent force constants. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/12-model-hessians.ipynb) |
| [13 · Constraints and relaxed torsion scans](chapters/molecular-optimization/13-constrained-scans.md) | [05](chapters/classical-optimization/05-line-search.md) · [11](chapters/molecular-optimization/11-back-transformation.md) | Preserve a constraint while relaxing the remaining coordinates. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/13-constrained-scans.ipynb) |
| [14 · Building a molecular geometry optimizer](chapters/molecular-optimization/14-geometry-optimizer.md) | [07](chapters/classical-optimization/07-quasi-newton.md) · [11](chapters/molecular-optimization/11-back-transformation.md) · [12](chapters/molecular-optimization/12-model-hessians.md) | Check an internal-coordinate solver against geomeTRIC. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/14-geometry-optimizer.ipynb) |

[Back to top](#learning-guide)

## 15–19 · Transition states and paths

| Read the full chapter | Helpful first | What you will calculate | Run |
| --- | --- | --- | --- |
| [15 · Saddle points and mode following](chapters/transition-states/15-mode-following.md) | [02](chapters/foundations/02-hessian.md) · [06](chapters/classical-optimization/06-newton.md) | Find the planar ammonia saddle and relax both pyramids. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/15-mode-following.ipynb) |
| [16 · Partitioned rational function optimization](chapters/transition-states/16-rational-function.md) | [08](chapters/classical-optimization/08-trust-regions.md) · [15](chapters/transition-states/15-mode-following.md) | Partition uphill and downhill modes in HCN and fluoride exchange. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/16-rational-function.ipynb) |
| [17 · Following the intrinsic reaction coordinate](chapters/transition-states/17-intrinsic-reaction-coordinate.md) | [15](chapters/transition-states/15-mode-following.md) · [16](chapters/transition-states/16-rational-function.md) | Connect HCN and HNC and assess integration error. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/17-intrinsic-reaction-coordinate.ipynb) |
| [18 · Nudged elastic bands and climbing images](chapters/transition-states/18-nudged-elastic-band.md) | [15](chapters/transition-states/15-mode-following.md) · [17](chapters/transition-states/17-intrinsic-reaction-coordinate.md) | Turn a band maximum into a verified saddle. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/18-nudged-elastic-band.ipynb) |
| [19 · String methods and geodesic interpolation](chapters/transition-states/19-string-and-geodesics.md) | [10](chapters/molecular-optimization/10-wilson-matrix.md) · [18](chapters/transition-states/18-nudged-elastic-band.md) | Compare geometric interpolation and electronic strings. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/19-string-and-geodesics.ipynb) |

[Back to top](#learning-guide)

## 20–23 · Modern methods

| Read the full chapter | Helpful first | What you will calculate | Run |
| --- | --- | --- | --- |
| [20 · Hessian products and Krylov solvers](chapters/modern-methods/20-hessian-products.md) | [02](chapters/foundations/02-hessian.md) · [08](chapters/classical-optimization/08-trust-regions.md) | Recover a peroxide mode with products and solve a truncated Newton step. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/20-hessian-products.ipynb) |
| [21 · Gaussian processes with energies and gradients](chapters/modern-methods/21-gaussian-processes.md) | [03](chapters/foundations/03-derivatives.md) · [08](chapters/classical-optimization/08-trust-regions.md) | Condition a Gaussian process on water energies and gradients. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/21-gaussian-processes.ipynb) |
| [22 · Learning a potential to precondition optimization](chapters/modern-methods/22-learned-preconditioning.md) | [07](chapters/classical-optimization/07-quasi-newton.md) · [10](chapters/molecular-optimization/10-wilson-matrix.md) | Fit a permutation-invariant potential and initialize BFGS. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/22-learned-preconditioning.ipynb) |
| [23 · Benchmarking optimizers and diagnosing failures](chapters/modern-methods/23-optimizer-benchmarks.md) | [21](chapters/modern-methods/21-gaussian-processes.md) · [22](chapters/modern-methods/22-learned-preconditioning.md) | Replay six starts under a fixed budget, then charge training. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/23-optimizer-benchmarks.ipynb) |

[Back to top](#learning-guide)

## 24–30 · Excited states and crossings

| Read the full chapter | Helpful first | What you will calculate | Run |
| --- | --- | --- | --- |
| [24 · Excited-state gradients and state tracking](chapters/excited-states/24-excited-gradients.md) | [01](chapters/foundations/01-energy-landscapes.md) · [03](chapters/foundations/03-derivatives.md) | Rebuild the singlet CIS matrix and track formaldehyde excitations. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/24-excited-gradients.ipynb) |
| [25 · Finding an excited-state minimum](chapters/excited-states/25-excited-minimum.md) | [07](chapters/classical-optimization/07-quasi-newton.md) · [24](chapters/excited-states/24-excited-gradients.md) | Relax an excited geometry and check six independent curvatures. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/25-excited-minimum.ipynb) |
| [26 · Constructing the branching plane](chapters/excited-states/26-branching-plane.md) | [02](chapters/foundations/02-hessian.md) · [24](chapters/excited-states/24-excited-gradients.md) | Use determinant overlaps to resolve two splitting directions in H₃. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/26-branching-plane.ipynb) |
| [27 · Optimizing a conical intersection](chapters/excited-states/27-conical-intersection.md) | [10](chapters/molecular-optimization/10-wilson-matrix.md) · [26](chapters/excited-states/26-branching-plane.md) | Find the minimum along the H₃ intersection seam. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/27-conical-intersection.ipynb) |
| [28 · Transporting a state around an intersection](chapters/excited-states/28-geometric-phase.md) | [26](chapters/excited-states/26-branching-plane.md) | Transport a real wavefunction around two different loops. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/28-geometric-phase.ipynb) |
| [29 · Spin crossings in methylene](chapters/excited-states/29-spin-crossing.md) | [01](chapters/foundations/01-energy-landscapes.md) · [24](chapters/excited-states/24-excited-gradients.md) | Bracket a spin crossing of methylene and audit both roots. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/29-spin-crossing.ipynb) |
| [30 · Minimum-energy crossing points](chapters/excited-states/30-minimum-energy-crossing.md) | [13](chapters/molecular-optimization/13-constrained-scans.md) · [29](chapters/excited-states/29-spin-crossing.md) | Minimize on the crossing seam and test the Lagrangian Hessian. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/30-minimum-energy-crossing.ipynb) |

[Back to top](#learning-guide)

## 31–33 · Conformers and free energies

| Read the full chapter | Helpful first | What you will calculate | Run |
| --- | --- | --- | --- |
| [31 · Searching conformers of 1,2-difluoroethane](chapters/conformers/31-conformer-search.md) | [07](chapters/classical-optimization/07-quasi-newton.md) · [09](chapters/molecular-optimization/09-molecular-coordinates.md) | Enumerate difluoroethane rotamers and compare mirror-related wells. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/31-conformer-search.ipynb) |
| [32 · From molecular Hessians to free energies](chapters/conformers/32-thermochemistry.md) | [02](chapters/foundations/02-hessian.md) · [31](chapters/conformers/31-conformer-search.md) | Separate electronic, zero-point, thermal and rotational terms. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/32-thermochemistry.ipynb) |
| [33 · Ranking conformers and auditing populations](chapters/conformers/33-ensemble-ranking.md) | [01](chapters/foundations/01-energy-landscapes.md) · [32](chapters/conformers/32-thermochemistry.md) | Rebuild the MP2 correction and quantify population sensitivity. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/33-ensemble-ranking.ipynb) |

[Back to top](#learning-guide)
