# Molecular Optimization

**From electronic energies to geometry steps and reaction paths**

A molecule has a downhill force. You follow it, solve the electronic problem again, and the energy goes **up**. What went wrong? In these notebooks you can inspect the proposed displacement, recompute the energy and change the rule that picked the step.

**Chapters 01–19 are available.** Read the complete chapters on GitHub or run the experiments in Google Colab. Each notebook builds its own geometries and includes the derivations, Python implementation, numerical checks, interactive figures and references.

[Begin with Chapter 01](chapters/01-energy-landscapes.md) · [Open the first notebook in Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/01-energy-landscapes.ipynb) · [Build a geometry optimizer](#peroxide-from-start-to-finish) · [Compare optimizers](#one-molecule-eight-runs) · [Compare HCN reaction paths](#one-reaction-four-methods) · [Explore the roadmap](#roadmap-beyond-chapter-19) · [Reading guide](REFERENCES.md)

![Computed water surface with three optimization paths and a comparison of gradient norms](figures/04-gradient-descent-1.png)

*The same water molecule starts at an O–H distance of 1.12 Å and an angle of 92°. One trajectory oscillates across the valley. In [Chapter 04](chapters/04-gradient-descent.md), move the marker along each trajectory and identify the motion that refuses to settle.*

## Learning guide

### Choose a starting point

| Your goal | Suggested route | What to do along the way |
| --- | --- | --- |
| Learn the subject in order | 01–03 → 04–06 → 07–08 → 09–11 → 12–14 → 15–17 → 18–19 | Predict the sign of each change before running the next cell. Keep a log of the function calls and failed trials. |
| Understand a geometry optimization log | [01](chapters/01-energy-landscapes.md) → [04](chapters/04-gradient-descent.md) → [05](chapters/05-line-search.md) → [08](chapters/08-trust-regions.md) | Distinguish a force threshold, a rejected move and a small energy change. |
| Check a gradient or a Hessian | [03](chapters/03-derivatives.md) → [02](chapters/02-hessian.md) → [06](chapters/06-newton.md) | Compare a derivative against displacements, verify the tensor ordering and transform the curvature to a bond angle. |
| Implement a working optimizer | [04](chapters/04-gradient-descent.md) → [05](chapters/05-line-search.md) → [07](chapters/07-quasi-newton.md) | Write a function that returns an energy and a gradient. Use it unchanged with descent and BFGS. |
| Work with molecular coordinates | [09](chapters/09-molecular-coordinates.md) → [10](chapters/10-wilson-matrix.md) → [11](chapters/11-back-transformation.md) | Measure an internal coordinate, derive its Cartesian row and take a finite step. |
| Run a torsion scan | [09](chapters/09-molecular-coordinates.md) → [13](chapters/13-constrained-scans.md) → [14](chapters/14-geometry-optimizer.md) | Compare rigid, constrained and unrestricted peroxide geometries. |
| Put the pieces together | [07](chapters/07-quasi-newton.md) → [11](chapters/11-back-transformation.md) → [12](chapters/12-model-hessians.md) → [14](chapters/14-geometry-optimizer.md) | Build an internal-coordinate optimizer and audit it against geomeTRIC. |
| Prepare for saddle points and reaction paths | [02](chapters/02-hessian.md) → [06](chapters/06-newton.md) → [08](chapters/08-trust-regions.md) | Find an imaginary mode, examine an indefinite Hessian and follow both signs of an unstable displacement. |
| Find a saddle from one geometry | [15](chapters/15-mode-following.md) → [16](chapters/16-rational-function.md) → [17](chapters/17-intrinsic-reaction-coordinate.md) | Choose the uphill direction, verify the Hessian index and establish connectivity. |
| Start with two known minima | [18](chapters/18-nudged-elastic-band.md) → [19](chapters/19-string-and-geodesics.md) → [16](chapters/16-rational-function.md) | Initialize a path, relax it, then decide whether a sampled maximum deserves a saddle search. |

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

### Stage IV · Convert internal steps into molecular geometries

Start with a twist of the H–O–O–H chain. You can rotate one bond in a specially chosen frame, but a general optimizer receives Cartesian positions in arbitrary orientations. These chapters show how to measure the twist, differentiate it and turn a proposed change into valid coordinates.

| Chapter and full text | Build from the equations | Run or inspect |
| --- | --- | --- |
| [09 · Cartesian and internal coordinates](chapters/09-molecular-coordinates.md) | Build peroxide from six coordinates, handle the ±180° seam and recover a torque from Cartesian gradients. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/09-molecular-coordinates.ipynb) · [Notebook](notebooks/09-molecular-coordinates.ipynb) |
| [10 · The Wilson B matrix and redundant coordinates](chapters/10-wilson-matrix.md) | Derive the stretch, bend and torsion rows. Test all twelve Cartesian columns and project an impossible request with a pseudoinverse. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/10-wilson-matrix.ipynb) · [Notebook](notebooks/10-wilson-matrix.ipynb) |
| [11 · From an internal step to Cartesian atoms](chapters/11-back-transformation.md) | Iterate the nonlinear back-transformation, align structures with a proper rotation and detect an inconsistent target. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/11-back-transformation.ipynb) · [Notebook](notebooks/11-back-transformation.ipynb) |

**Checkpoint**

Explain why a planar peroxide loses a direction if you keep only pair distances. Set the target in 11 to 130° and follow the first correction. How much did the OH lengths move during a nominal pure twist? Show how the inner loop removes the unintended changes before any energy call.

### Stage V · Build a geometry optimizer

| Chapter and full text | Build from the equations | Run or inspect |
| --- | --- | --- |
| [12 · Model Hessians and coordinate scaling](chapters/12-model-hessians.md) | Initialize distance-dependent stretch, bend and torsion stiffnesses. Transform a real Hessian away from equilibrium and check it with gradient differences. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/12-model-hessians.ipynb) · [Notebook](notebooks/12-model-hessians.ipynb) |
| [13 · Constraints and relaxed torsion scans](chapters/13-constrained-scans.md) | Hold one torsion fixed, optimize five free variables and recover the relaxed energy derivative from the constraint reaction. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/13-constrained-scans.ipynb) · [Notebook](notebooks/13-constrained-scans.ipynb) |
| [14 · Building a molecular geometry optimizer](chapters/14-geometry-optimizer.md) | Combine inverse mapping, a model Hessian, Armijo and BFGS. Compare against geomeTRIC, classify the endpoint, freeze a torsion and switch to water. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/14-geometry-optimizer.ipynb) · [Notebook](notebooks/14-geometry-optimizer.ipynb) |

![Peroxide rigid and relaxed torsional energy curves with the reaction torque at the selected angle](figures/13-constrained-scans-1.png)

*At 60°, letting the other five coordinates move recovers 3.99 millihartree. The torque remains nonzero. In [Chapter 13](chapters/13-constrained-scans.md), check the constraint, the tangent gradient and the relaxed energy derivative independently.*

**Checkpoint**

The lowest sampled relaxed energy in 13 is at 120°. The free optimizer in 14 finds about 115°. Use the 15° scan spacing to explain the difference. Then compare the fixed 60° result from both chapters. The two calculations enforce the same constraint using different coordinate algorithms.

### Stage VI · Find a transition structure and establish connectivity

| Chapter and full text | Build from the equations | Run or inspect |
| --- | --- | --- |
| [15 · Saddle points and mode following](chapters/15-mode-following.md) | Locate the planar ammonia saddle without imposing planarity. Track the umbrella mode by overlap, test the frequency against PySCF and relax both signs. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/15-mode-following.ipynb) · [Notebook](notebooks/15-mode-following.ipynb) |
| [16 · Partitioned rational function optimization](chapters/16-rational-function.md) | Derive the two augmented eigenproblems. Find the HCN ⇌ HNC saddle and identify the exchanging C–F bonds in F⁻ + CH₃F. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/16-rational-function.ipynb) · [Notebook](notebooks/16-rational-function.ipynb) |
| [17 · Following the intrinsic reaction coordinate](chapters/17-intrinsic-reaction-coordinate.md) | Launch both mass-weighted branches, halve the midpoint step and compare with independently optimized linear HCN and HNC. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/17-intrinsic-reaction-coordinate.ipynb) · [Notebook](notebooks/17-intrinsic-reaction-coordinate.ipynb) |

![HCN to HNC saddle geometry and the energies on both mass-weighted downhill paths](figures/17-intrinsic-reaction-coordinate-2.png)

**Checkpoint**

At the HCN saddle the H–C distance is about 0.299 Å shorter than H–N. Does equality of these distances locate the barrier? In [17](chapters/17-intrinsic-reaction-coordinate.md) the equal-distance structure lies about 5.25 kcal/mol below the saddle on the HNC side. Find it by moving the point slider and check the interpolation in the worked investigation.

### Stage VII · Build a path from two minima

| Chapter and full text | Build from the equations | Run or inspect |
| --- | --- | --- |
| [18 · Nudged elastic bands and climbing images](chapters/18-nudged-elastic-band.md) | Build the energy-weighted tangent, solve the coupled NEB force equations with Broyden updates and check the climbing image with a Cartesian Hessian. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/18-nudged-elastic-band.ipynb) · [Notebook](notebooks/18-nudged-elastic-band.ipynb) |
| [19 · String methods and geodesic interpolation](chapters/19-string-and-geodesics.md) | Differentiate a regularized distance embedding, fit a path by Gauss–Newton and relax electronic strings at two image counts. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/19-string-and-geodesics.ipynb) · [Notebook](notebooks/19-string-and-geodesics.ipynb) |

**Checkpoint**

Hide the reference saddle energy. Use the true gradient, perpendicular gradient, spacing and maximum displacement to decide what each solver has achieved. In [18](chapters/18-nudged-elastic-band.md) switch between NEB and Climbing at image 3. In [19](chapters/19-string-and-geodesics.md) follow the same label while the string relaxes.

## One reaction, four methods

**HCN ⇌ HNC at RHF/6-31G(d)** connects the last four chapters. Run them independently or compare the saved outputs. H, C and N keep their indices throughout. All energies below are relative to optimized HCN, in kcal/mol.

| Calculation | What the algorithm receives | Forward barrier or highest sampled energy | What to verify |
| --- | --- | ---: | --- |
| [Partitioned RFO](chapters/16-rational-function.md) | One bent guess | 52.159 | Small Cartesian gradient and one imaginary frequency near 1227 cm⁻¹ |
| [IRC](chapters/17-intrinsic-reaction-coordinate.md) | The saddle from 16 | 52.159 at the supplied saddle | Both branches lead to the intended minima. The saddle is an input here. |
| [NEB, 9 images](chapters/18-nudged-elastic-band.md) | Two endpoints and a bowed guess | 48.686 | A small perpendicular force can coexist with a large tangential slope. |
| [Climbing image, 9 images](chapters/18-nudged-elastic-band.md) | The relaxed band | 52.159 | Check all nine Cartesian gradient components, then count negative modes. |
| [Simplified string, 9 images](chapters/19-string-and-geodesics.md) | Geodesic initial path | 48.446 | Measure the residual normal force after redistribution. |
| [Simplified string, 17 images](chapters/19-string-and-geodesics.md) | Fresh, finer initial path | 52.155 | A node samples the crest closely. Test stationarity separately. |

![Comparison of two string resolutions with update sizes and normal forces](figures/19-string-and-geodesics-2.png)

The reverse electronic barrier is **39.564 kcal/mol** and HNC lies **12.594 kcal/mol** above HCN. The finer IRC ends within 0.00011 Å of the optimized pair distances, yet halving the step changes individual distances by up to 0.031 Å along the shared path. Endpoint agreement alone leaves uncertainty in intermediate structures.

**What transfers between the chapters?** The electronic model stays fixed. The IRC uses the isotope mass metric. The band and string use a scaled triatomic coordinate system, and the geodesic initializer uses distances alone to describe the chemistry. Intermediate trajectories can differ. These electronic energies omit vibrational and thermal corrections and are intended for checking algorithms within this model.

## Peroxide from start to finish

The capstone starts with an asymmetric, distorted geometry. The teaching optimizer and geomeTRIC both call PySCF at RHF/6-31G(d). The comparison checks the geometry algorithms on a common surface. It does not measure agreement with experiment.

| Quantity | Starting geometry | Optimized geometry |
| --- | ---: | ---: |
| Left OH | 1.05000 Å | 0.94946 Å |
| OO | 1.58000 Å | 1.39689 Å |
| Right OH | 0.92000 Å | 0.94947 Å |
| HOO and OOH bends | 94°, 106° | 102.022°, 102.022° |
| Signed HOOH torsion | 78° | 115.004° |

The saved run took **nine accepted moves**. The independently optimized structures agree within 0.001° in the torsion. A fresh electronic Hessian gives six positive vibrational modes. The final notebook also prints a copyable XYZ record.

**Scope of the implementation**

- Chapters 10 and 11 handle redundant measurements and show where incompatible targets fail. Chapter 14 uses an explicit independent coordinate list for a nonlinear molecule with fixed connectivity.
- The optimizer uses one electronic state, analytic nuclear gradients and a positive-definite curvature approximation. Its validation uses a separate analytic Hessian. A transition-state search will need a different curvature policy.
- For a new example, start with the water cell at the end of 14. Supply atom labels and coordinates in the same order as the primitive definitions. Use bohr for input positions and radians for internal angles. The XYZ output is in Å.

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

## Roadmap beyond Chapter 19

The following topics are **planned**. The chapter numbers indicate the proposed order and may evolve with the molecular examples.

| Stage | Planned chapters | Practical goal |
| --- | --- | --- |
| Modern methods | **20** Hessian-vector products and large-scale solvers · **21** Gaussian-process surrogates · **22** machine-learned potentials and preconditioning · **23** benchmark design and failure analysis | Measure savings in expensive electronic evaluations and check candidate structures against a reference surface. |
| Excited-state surfaces | **24** excited-state gradients and state tracking · **25** excited-state minima · **26** crossing seams and branching spaces · **27** conical intersection optimization | Track electronic identity along a geometry update and distinguish a state minimum from a crossing. |

## Run the notebooks

**Colab**

Use the Colab link for any chapter and select **Runtime → Run all** on a CPU. A GPU is unnecessary. Chapter 14 installs geomeTRIC 1.1.1 for its reference calculation. Each notebook installs additional packages and generates its own molecular data. GitHub shows precomputed frames. Colab and local Jupyter activate the controls when the cells run. If a runtime disconnects, rerun the cells from the top.

**Budget for reaction paths**

Chapter 17 is the longest integration. Its saved coarse and fine traces required 877 and 978 new electronic gradients. Allow several minutes and keep the kernel alive. The two strings in 19 used 156 and 330 new gradients. For quick exploration use the Markdown figures and printed tables first. Once a notebook has run, the sliders reuse computed structures.

**Local Jupyter**

The saved calculations used Python 3.12 and PySCF 2.15.0. From the repository root, in a fresh Python environment, run

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab notebooks
```

**Reproduce and verify**

The [notebooks](notebooks) are the editable sources for the [Markdown chapters](chapters) and [figures](figures). The first command below verifies that the committed exports match the saved outputs. The second reruns a chapter, including its scientific assertions, and updates those files. Omit `--only 07` to rebuild all nineteen. The last command runs the notebooks again, changes the widget values and checks that the plots respond.

```bash
python tools/chapters.py --check
python tools/chapters.py --run --only 07
python tools/test_controls.py
# Or test the new interactive controls only
python tools/test_controls.py --only 15 16 17 18 19
```

Numerical libraries can change the last digits, eigenvector signs and precise search histories. A failed SCF calculation or a switch of electronic state needs investigation before interpreting a geometry step. The small basis sets keep the experiments practical. Compare computed geometries and frequencies within the specified model.

[Annotated papers and implementation notes](REFERENCES.md) · [BibTeX](references.bib) · [Return to the learning guide](#learning-guide)
