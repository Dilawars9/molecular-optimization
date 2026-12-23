# Research exercises

These are follow-up experiments. The [published comparison](../benchmarks/) covers only the baseline. Save your changed settings, computational environment, structures and failures with any new results.

## Are gradient savings transferable?

Start with [23](../chapters/modern-methods/23-optimizer-benchmarks.md). Freeze a holdout set of water geometries outside the training rectangle before fitting. Compare a clipped learned initial Hessian, the identity and a diagonal model on identical starts. Record initial curvature, accepted and rejected calls and the fraction reaching the same minimum. Plot performance profiles both with a pretrained model and with training cost amortized over a declared number of cases. Repeat with asymmetric distortions only after replacing the two-dimensional optimization chart.

## Does the electronic frame change the crossing?

Use [27](../chapters/excited-states/27-conical-intersection.md). Rotate the two reference columns by an orthogonal matrix. Compare the two signed gap components, the branching projector and the optimized three side lengths. The individual components can rotate. The physical gap and projector should stay fixed. Move the reference well away from the solution and report the smallest singular value before interpreting any discrepancy.

## Can a population prediction survive the next approximation?

Use the [two structures](../molecules/minima/) from [33](../chapters/conformers/33-ensemble-ranking.md). First recompute both gradients at the larger basis. Next relax each conformer and check its vibrational index again. Separate the change from geometry relaxation from the change in correlation energy. Compare each change with the energy shift required for equal family probabilities. If a different well is found, report its identity before combining the energies.

[All chapters](../LEARNING.md) · [Papers](../REFERENCES.md)
