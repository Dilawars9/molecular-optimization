# Equations and code

[All 33 chapters](LEARNING.md) · [Source modules](src/insideopt/) · [Papers](REFERENCES.md) · [Tests](tests/)

Choose the quantity you have. Each section gives the equation, the arrays it acts on and a check to run before modifying the code.

[Energy](#energy-and-forces) · [Coordinates](#changing-coordinates) · [Curvature](#curvature-and-steps) · [Saddles](#saddles-and-paths) · [Learning](#learning-from-electronic-data) · [Excited states](#state-identity-and-crossings) · [Ensembles](#thermal-and-electronic-energies)

## Energy and forces

Use atom-major order throughout. A geometry has shape `(N,3)`, a flattened gradient has `3*N` entries and the force is its negative. Positions entering the electronic engine are in bohr, energies in hartree and angles in radians unless a function explicitly accepts degrees. XYZ files specify Å.

For a real closed-shell reference, the AO density is twice the projector built from occupied MO coefficients. In a nonorthogonal basis the electron count is the trace with the overlap matrix.

```math
D=2C_o C_o^T,\quad N_e=\mathrm{Tr}(DS),\quad
E=\tfrac12\mathrm{Tr}[D(h+F)]+E_{\mathrm{nuc}}.
```

[01](chapters/foundations/01-energy-landscapes.md) reconstructs the energy. [03](chapters/foundations/03-derivatives.md) differentiates the reference. Compare `g @ v` with a symmetric energy difference. Displace nuclei and solve the electronic problem again at both signs. The gradient includes the effect of a basis moving with the nuclei.

## Changing coordinates

For internal measurements $q(x)$ the Wilson matrix has one row per measurement. Infinitesimal displacements map forward, while gradients map back by the transpose. Equating the two expressions for differential work gives

```math
dq=B\,dx,\qquad g_x^T dx=g_q^T B dx,\qquad g_x=B^Tg_q.
```

For redundant rows use a pseudoinverse and test the projected residual. A finite displacement requires repeatedly recomputing the nonlinear measurements. A torsional difference has to be wrapped before solving. See [09–11](chapters/molecular-optimization/) and [`internal` and `backtransform`](src/insideopt/coordinates/__init__.py).

For a reconstruction $x(q)$, let $J=dx/dq$. The Hessian transformation includes a gradient-weighted geometric correction,

```math
H_q=J^T H_x J+\sum_i g_{x,i}\nabla_q^2 x_i .
```

The second term vanishes for an affine chart such as [symmetric water](src/insideopt/water/__init__.py) and at an unconstrained stationary point. In a constrained scan the full gradient can remain nonzero. Compare [12](chapters/molecular-optimization/12-model-hessians.md) and [13](chapters/molecular-optimization/13-constrained-scans.md).

## Curvature and steps

The quadratic model predicts a decrease of $-g^Ts-s^THs/2$. Its stationary step solves $Hs=-g$. A line search controls distance along a chosen direction. A trust region selects a step within a ball. A positive definite inverse model guarantees descent for nonzero gradient.

```math
s=x_{k+1}-x_k,\quad y=g_{k+1}-g_k,\quad
D_+y=s,\qquad D_+=L D L^T+\frac{ss^T}{s^Ty},\quad L=I-\frac{sy^T}{s^Ty}.
```

Check `s @ y` before updating [BFGS](src/insideopt/optimizers/__init__.py). Follow [04–08](chapters/classical-optimization/) into the [full molecular optimizer](chapters/molecular-optimization/14-geometry-optimizer.md). For [20](chapters/modern-methods/20-hessian-products.md), replace matrix access by a [directional product](src/insideopt/derivatives/__init__.py) and verify the residual in the original space.

For frequencies, convert $H$ into the mass metric and project rigid directions. With an orthonormal complement $Q$ diagonalize

```math
K=Q^T M^{-1/2}H M^{-1/2}Q.
```

[`modes`](src/insideopt/hessians/__init__.py) returns curvatures and lifted eigenvectors. Divide a mass-weighted eigenvector by square roots of masses before displacing Cartesian coordinates. A linear molecule has five rigid modes. A nonlinear one has six.

## Saddles and paths

A first-order saddle has a small true gradient and one negative vibrational curvature. [15–16](chapters/transition-states/) locate it using [mode following and rational steps](src/insideopt/transition_states/__init__.py). The target direction maximizes its rational model, the complementary directions minimize theirs.

For [17](chapters/transition-states/17-intrinsic-reaction-coordinate.md), normalize the negative gradient in the isotope mass metric. For [18](chapters/transition-states/18-nudged-elastic-band.md) remove the parallel electronic force on ordinary images. Let $P=\tau\tau^T$ with unit tangent $\tau$.

```math
F_{\rm NEB}=-(I-P)g+k(L_+-L_-)\tau,\qquad
F_{\rm climb}=-g+2Pg .
```

Compare [`forces` and `redistribute`](src/insideopt/pathways/__init__.py) with the [string](chapters/transition-states/19-string-and-geodesics.md). Check the physical gradient of the proposed saddle independently of the path residual.

## Learning from electronic data

Differentiating a kernel with respect to its left and right inputs gives energy–gradient and gradient–gradient covariances. For a Gaussian kernel with $a=(x-y)/\ell^2$,

```math
K_{xy}=k(x,y)\begin{bmatrix}1&a^T\\-a&I/\ell^2-aa^T\end{bmatrix}.
```

Test `block(x,y) == block(y,x).T` numerically in [21](chapters/modern-methods/21-gaussian-processes.md). [22](chapters/modern-methods/22-learned-preconditioning.md) instead differentiates a polynomial energy to supply a conservative force. Both are [implemented here](src/insideopt/surrogates/__init__.py). In [23](chapters/modern-methods/23-optimizer-benchmarks.md) a failure has infinite cost in the profile. Include it in the denominator. [Inspect the CSV](benchmarks/water.csv).

## State identity and crossings

[24–25](chapters/excited-states/) construct $E_I=E_0+\omega_I$ and differentiate the total. Compare [transition tensors](src/insideopt/excited/__init__.py) across geometries using cross-basis overlaps. Near degeneracy compare the subspace. Eigenvector signs at separate points carry no absolute meaning.

For real interacting states, [26–28](chapters/excited-states/26-branching-plane.md) resolve two constraints in a local frame. For spin-free states of distinct spin, [29–30](chapters/excited-states/29-spin-crossing.md) require only equality of energies.

```math
H_{\rm pair}=mI+\begin{bmatrix}a&b\\b&-a\end{bmatrix},\qquad
\Delta E=2\sqrt{a^2+b^2}.
```

For constraint Jacobian $A$ and orthonormal null basis $Z$, check feasibility, projected stationarity and positive tangent curvature. [`seam_search`](src/insideopt/intersections/__init__.py) uses a straight equilateral seam. `constrained` differentiates the Lagrangian on a curved spin crossing.

```math
c=0,\quad Z^T\nabla f=0,\quad
Z^T\left(H_f+\sum_j\lambda_jH_{c_j}\right)Z\succ0 .
```

## Thermal and electronic energies

In [31–33](chapters/conformers/) distinguish the number of optimized structures, the number of distinct families and the multiplicity of each well. The relative free energy includes electronic, zero-point, thermal vibrational and rotational contributions at stated levels of theory.

```math
p_i=\frac{d_i e^{-G_i/(RT)}}{\sum_j d_j e^{-G_j/(RT)}}.
```

[`populations`](src/insideopt/conformers/__init__.py) subtracts a common energy before exponentiation. Verify that a twofold family gives the same total probability as two explicit equal-energy entries. The rotational symmetry number has already been applied to each well.

[Learning guide](LEARNING.md) · [Research exercises](research/)
