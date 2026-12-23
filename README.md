# Molecular Optimization

**How do you decide where the nuclei should move, and how do you know when to stop?** Learn numerical optimization by following molecular energies from electronic structure calculations to geometry steps, normal modes and reaction paths.

Start with [Chapter 01 on GitHub](chapters/01-energy-landscapes.md) or [run it in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/01-energy-landscapes.ipynb). Every chapter contains the derivations, runnable Python, calculated results, worked challenges and a guide to the relevant source code.

![Calculated water energy contours showing the starting geometry and a downhill step](figures/01-energy-landscapes-3.png)

*Water at RHF/6-31G. Each contour joins geometries with the same energy. The red arrow shortens both bonds and opens the angle. The gradient predicts a drop of 7.18 mEh. A new calculation gives 6.46 mEh. Chapter 01 explains the difference.*

## Learning guide

| Chapter | Computational experiment | Run |
| --- | --- | --- |
| **[01 · Reading a molecular energy landscape](chapters/01-energy-landscapes.md)** | Rebuild the RHF energy, dissociate H₂ with RHF and full CI, explore a Morse expansion, then predict a step on a 143-point water surface. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/01-energy-landscapes.ipynb) · [Notebook](notebooks/01-energy-landscapes.ipynb) |
| **[02 · What the Hessian tells us](chapters/02-hessian.md)** | Optimize H₂O, project rigid motions, displace the modes, compare D₂O and test the unstable direction in planar NH₃. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/02-hessian.ipynb) · [Notebook](notebooks/02-hessian.ipynb) |
| **[03 · Computing and checking derivatives](chapters/03-derivatives.md)** | Reconstruct the hydrogen fluoride gradient, compare numerical stencils and differentiate an H₂ energy built from primitive Gaussian integrals. | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/03-derivatives.ipynb) · [Notebook](notebooks/03-derivatives.ipynb) |

**How to use the figures**
GitHub shows saved results. In Colab choose **Runtime → Run all** on a CPU. Each notebook installs its additional packages and generates its geometries from scratch. Rerun the experiment cell if you reconnect to a runtime. In 01 slide the expansion center through the inflection point. In 02 choose a mode and move the atoms. In 03 vary the stencil and displacement to see why a smaller step can give a worse derivative.

**Background**
A first course in calculus, matrix multiplication and some Python are useful. Start at 01 for the definitions of the AO density and energy. Chapter 02 develops eigenvectors and mass weighting. Chapter 03 derives the orbital normalization term and uses a minimal basis to expose every step in a differentiable energy.

**Scope**
The examples use isolated molecules and small basis sets to make independent checks practical. The reported energies and harmonic frequencies are predictions within these models. The H₂ automatic differentiation example exploits minimal-basis symmetry. It does not differentiate the PySCF solver. [Reading and implementation notes](REFERENCES.md) connect the calculations to papers and software.

## Run locally

The saved calculations used Python 3.12. From the repository root, in a fresh environment, run

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab notebooks
```

The notebook files are the editable sources. To execute them in fresh kernels, regenerate Markdown and PNGs, then check the exports and live controls, run

```bash
python tools/chapters.py --run
python tools/chapters.py --check
python tools/test_controls.py
```

Use `--only 02` with the first two commands to select a chapter. The export check compares the saved notebook outputs with the published files. A fresh execution additionally runs the scientific assertions. Small differences in the last digits, eigenvector signs and the step giving the smallest finite-difference error can occur across platforms.

## Where the learning goes next

The first three chapters establish the local energy model. The planned sequence continues with descent, line searches, Newton and quasi-Newton methods and trust regions (04–08), molecular coordinates and geometry optimization (09–14), transition states and reaction paths (15–19), modern optimization methods (20–23) and excited-state surfaces (24–27). Only 01–03 are available in this release.
