# Molecular Optimization

**From electronic energies to geometry steps and reaction paths**

A molecule has a downhill force. You follow it, solve the electronic problem again, and the energy goes **up**. What went wrong? In these notebooks you can inspect the proposed displacement, recompute the energy and change the rule that picked the step.

**Chapters 01–08 are available.** Read the complete chapters on GitHub or run the experiments in Google Colab. Each notebook builds its own geometries and includes the derivations, Python implementation, numerical checks, interactive figures and references.

[Begin with Chapter 01](chapters/01-energy-landscapes.md) · [Open the first notebook in Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/01-energy-landscapes.ipynb) · [Compare optimizers](#one-molecule-eight-runs) · [Explore the roadmap](#roadmap-beyond-chapter-08) · [Reading guide](REFERENCES.md)

![Computed water surface with three optimization paths and a comparison of gradient norms](figures/04-gradient-descent-1.png)

*The same water molecule starts at an O–H distance of 1.12 Å and an angle of 92°. One trajectory oscillates across the valley. In [Chapter 04](chapters/04-gradient-descent.md), move the marker along each trajectory and identify the motion that refuses to settle.*

## Learning guide

### Choose a starting point

| Your goal | Suggested route | What to do along the way |
| --- | --- | --- |
| Learn the subject in order | 01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 | Predict the sign of each change before running the next cell. Keep a log of the function calls and failed trials. |
| Understand a geometry optimization log | [01](chapters/01-energy-landscapes.md) → [04](chapters/04-gradient-descent.md) → [05](chapters/05-line-search.md) → [08](chapters/08-trust-regions.md) | Distinguish a force threshold, a rejected move and a small energy change. |
| Check a gradient or a Hessian | [03](chapters/03-derivatives.md) → [02](chapters/02-hessian.md) → [06](chapters/06-newton.md) | Compare a derivative against displacements, verify the tensor ordering and transform the curvature to a bond angle. |
| Implement a working optimizer | [04](chapters/04-gradient-descent.md) → [05](chapters/05-line-search.md) → [07](chapters/07-quasi-newton.md) | Write a function that returns an energy and a gradient. Use it unchanged with descent and BFGS. |
| Prepare for saddle points and reaction paths | [02](chapters/02-hessian.md) → [06](chapters/06-newton.md) → [08](chapters/08-trust-regions.md) | Find an imaginary mode, examine an indefinite Hessian and follow both signs of an unstable displacement. |

**Before you start**

You should be comfortable with basic Python, dot products, matrix multiplication and single-variable derivatives. Chapter 01 introduces electronic energy and molecular coordinates. Chapter 02 develops the curvature tests. Chapter 03 builds the derivative machinery. Familiarity with PySCF is optional.

**How to use a chapter**

Read a derivation and identify the dimensions and units of each array. Run the implementation, then change one quantity in the experiment. Try to predict which numerical check will fail if you remove a factor, transpose the wrong axes or skip an acceptance test. Each chapter ends with a worked investigation and pointers to the software or papers behind the method.

### Stage I · Build and verify the energy model

| Chapter and full text | Build from the equations | Run or inspect |
| --- | --- | --- |
| [01 · Reading a molecular energy landscape](chapters/01-energy-landscapes.md) | Reconstruct RHF energy from orbitals, compare H₂ dissociation with full CI, match a Morse potential and map a 143-point water surface. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/01-energy-landscapes.ipynb) · [Notebook](notebooks/01-energy-landscapes.ipynb) |
| [02 · What the Hessian tells us](chapters/02-hessian.md) | Project rotations and translations, displace water modes, substitute D for H and classify the planar ammonia saddle. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/02-hessian.ipynb) · [Notebook](notebooks/02-hessian.ipynb) |
| [03 · Computing and checking derivatives](chapters/03-derivatives.md) | Assemble the hydrogen fluoride gradient, change the numerical stencil and differentiate an H₂ energy built from Gaussian integrals. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/03-derivatives.ipynb) · [Notebook](notebooks/03-derivatives.ipynb) |

**Checkpoint**

Can you explain why the nuclear gradient is opposite to the force, why an isolated water molecule has three vibrational modes and why a smaller finite-difference step can give a worse result? Test your answers by moving the H₂ expansion center, selecting a water mode and sweeping the displacement in the numerical derivative plot.

### Stage II · Choose a direction and decide how far to move

| Chapter and full text | Build from the equations | Run or inspect |
| --- | --- | --- |
| [04 · Steepest descent and the choice of metric](chapters/04-gradient-descent.md) | Implement fixed-step and preconditioned descent. Predict oscillations from a curvature spectrum and diagnose false convergence. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/04-gradient-descent.ipynb) · [Notebook](notebooks/04-gradient-descent.ipynb) |
| [05 · Line searches and the Wolfe conditions](chapters/05-line-search.md) | Derive sufficient decrease, code backtracking and strong-Wolfe bracketing and zoom, then test a displacement cap. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/05-line-search.ipynb) · [Notebook](notebooks/05-line-search.ipynb) |
| [06 · Newton steps and negative curvature](chapters/06-newton.md) | Project an analytic Hessian, stabilize a stretched H–F bond and recover the missing geometric term in an angular second derivative. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/06-newton.ipynb) · [Notebook](notebooks/06-newton.ipynb) |

**Checkpoint**

Write down a descent direction, a step length and an acceptance condition separately. Explain how a correct linear solve can yield a bad geometry. Reproduce the first water move in 06 and predict what halving the step will do.

### Stage III · Learn curvature or restrict the model

| Chapter and full text | Build from the equations | Run or inspect |
| --- | --- | --- |
| [07 · Learning curvature with BFGS and L-BFGS](chapters/07-quasi-newton.md) | Derive direct and inverse updates and the two-loop recursion. Optimize all 12 Cartesian variables of formaldehyde and check its six vibrations. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/07-quasi-newton.ipynb) · [Notebook](notebooks/07-quasi-newton.ipynb) |
| [08 · Trust regions and the hard case](chapters/08-trust-regions.md) | Solve the constrained quadratic, implement Cauchy, dogleg and truncated CG steps, and uncover a symmetry-hidden descent in ammonia. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/08-trust-regions.ipynb) · [Notebook](notebooks/08-trust-regions.ipynb) |

**Checkpoint**

Explain why a secant pair can be unsafe even after the energy falls. Then identify the information a trust-region method can reuse after rejection. Compare the two ammonia displacements with the step that conjugate gradients found.

![Quadratic model contours, a trust radius and candidate water steps beside the measured and predicted energy drops](figures/08-trust-regions-1.png)

*Move the radius in [Chapter 08](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/08-trust-regions.ipynb). The calculated energy starts rising while the quadratic model continues to predict larger drops.*

## One molecule, eight runs

The five optimizer chapters share an RHF/6-31G calculation on symmetric water. Oxygen is fixed and the two coordinates are orthonormal combinations of hydrogen displacements in bohr. Each run begins at **1.12 Å and 92°** and stops when the reduced gradient norm falls below **10⁻⁵ hartree/bohr**. The reference solution from Chapter 02 has **0.94963 Å and 111.545°** at this level of theory.

| Method | Accepted moves | Energy calls | Gradient calls | Hessian calls |
| --- | ---: | ---: | ---: | ---: |
| [Fixed descent, α = 2.5](chapters/04-gradient-descent.md) | 28 | 29 | 29 | 0 |
| [Scaled descent, α = 0.8](chapters/04-gradient-descent.md) | 17 | 18 | 18 | 0 |
| [Descent with Armijo](chapters/05-line-search.md) | 22 | 31 | 31 | 0 |
| [Descent with strong Wolfe](chapters/05-line-search.md) | 15 | 28 | 28 | 0 |
| [Modified Newton](chapters/06-newton.md) | 4 | 5 | 5 | 4 |
| [BFGS](chapters/07-quasi-newton.md) | 8 | 10 | 10 | 0 |
| [L-BFGS, three pairs](chapters/07-quasi-newton.md) | 7 | 9 | 9 | 0 |
| [Spectral trust region](chapters/08-trust-regions.md) | 4 | 6 | 5 | 4 |

Counts come from the saved runs. They include the initial point and rejected trials, and exclude plots, independent checks and optional diagnostics. Energy and gradient calls can share one SCF solution. A Hessian requires extra response work. These counts describe this starting structure, implementation and tuning. They do not establish a general speed ranking.

**Try a comparison of your own**

After the baseline, define `q_alt = geometry(1.05,100.)` and pass it to a copy of each driver. In 05, replace the initial `q0.copy()` in that copy with `q_alt.copy()`. Keep the same basis, convergence criteria and chart. Record accepted moves, rejected trials, derivative calls, final energy, geometry and maximum Cartesian gradient. The worked examples include assertions specific to the published starting point, so run a new driver call after the baseline. Explain any disagreement before comparing performance.

## Roadmap beyond Chapter 08

The following topics are **planned**. The chapter numbers indicate the proposed order and may evolve with the molecular examples.

| Stage | Planned chapters | Practical goal |
| --- | --- | --- |
| Molecular coordinates and geometry optimization | **09** Cartesian and internal coordinates · **10** Wilson B matrix and redundant coordinates · **11** back-transformation · **12** model Hessians and scaling · **13** constraints and relaxed scans · **14** complete geometry optimizer | Convert proposed internal steps into valid geometries, track constraint errors and compare the result with a production optimizer. |
| Transition states and reaction paths | **15** saddle classification and mode following · **16** rational function optimization · **17** intrinsic reaction coordinates · **18** nudged elastic bands and climbing images · **19** string methods and geodesic paths | Locate an index-one saddle, verify its unstable mode and establish which minima it connects. |
| Modern methods | **20** Hessian-vector products and large-scale solvers · **21** Gaussian-process surrogates · **22** machine-learned potentials and preconditioning · **23** benchmark design and failure analysis | Measure savings in expensive electronic evaluations and check candidate structures against a reference surface. |
| Excited-state surfaces | **24** excited-state gradients and state tracking · **25** excited-state minima · **26** crossing seams and branching spaces · **27** conical intersection optimization | Track electronic identity along a geometry update and distinguish a state minimum from a crossing. |

## Run the notebooks

**Colab**

Use the Colab link for any chapter and select **Runtime → Run all** on a CPU. A GPU is unnecessary. Each notebook installs additional packages and generates its own molecular data. GitHub shows precomputed frames. Colab and local Jupyter activate the controls when the cells run. If a runtime disconnects, rerun the cells from the top.

**Local Jupyter**

The saved calculations used Python 3.12 and PySCF 2.15.0. From the repository root, in a fresh Python environment, run

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab notebooks
```

**Reproduce and verify**

The [notebooks](notebooks) are the editable sources for the [Markdown chapters](chapters) and [figures](figures). The first command below verifies that the committed exports match the saved outputs. The second reruns a chapter, including its scientific assertions, and updates those files. Omit `--only 07` to rebuild all eight. The last command runs the notebooks again, changes the widget values and checks that the plots respond.

```bash
python tools/chapters.py --check
python tools/chapters.py --run --only 07
python tools/test_controls.py
```

Numerical libraries can change the last digits, eigenvector signs and precise search histories. A failed SCF calculation or a switch of electronic state needs investigation before interpreting a geometry step. The small basis sets keep the experiments practical. Compare computed geometries and frequencies within the specified model.

[Annotated papers and implementation notes](REFERENCES.md) · [BibTeX](references.bib) · [Return to the learning guide](#learning-guide)
