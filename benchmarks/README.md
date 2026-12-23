# Water optimization benchmark

[Read Chapter 23](../chapters/modern-methods/23-optimizer-benchmarks.md) · [Saved table](water.csv) · [Runner](water.py)

Run `OMP_NUM_THREADS=1 python benchmarks/water.py > my-results.csv` after [installing the package](../src/insideopt/). The runner uses six starting geometries and three independent optimizers. The same 24 training observations serve all learned runs.

A call is an RHF/6-31G solution with its analytic gradient. Counts include the start and all rejected trials. Each case has a budget of 24. Require gradient norm below 0.00001 hartree per bohr in the two-coordinate chart, OH within 0.0005 Å of 0.94963 Å and angle within 0.05° of 111.545°. The separate stationarity audit and plot data in the notebook are excluded.

The columns give case, initial OH and angle, method, calls, rejections, final reduced gradient norm, energy in hartree, final OH and angle, then success as 1 or 0. Online totals are 58, 41 and 39 for BFGS, learned BFGS and GP. Add 24 to the learned column if training for this workload alone. Changes in numerical libraries may alter line-search histories. This benchmark compares starts on one molecule.
