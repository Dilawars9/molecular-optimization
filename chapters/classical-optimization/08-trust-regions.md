# 08 · Trust regions and the hard case

[← 07](../classical-optimization/07-quasi-newton.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 09](../molecular-optimization/09-molecular-coordinates.md)  |  Helpful first [06](../classical-optimization/06-newton.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/08-trust-regions.ipynb) · [Notebook](../../notebooks/08-trust-regions.ipynb)

**When should you reject an accurate solution of a quadratic model?** On our water surface the full first Newton move is uphill. We will reconstruct that failure, derive a radius rule and implement a trust-region solver that also handles negative curvature. Then we will put it at planar ammonia, where symmetry hides a downhill direction from the gradient.

Run the cells in order on a CPU. We use RHF/6-31G, hartree and bohr. The dimension of the teaching subproblems is two. The spectral solver extends to small dense matrices. We also implement dogleg and truncated conjugate gradients to see what changes when diagonalization is too expensive.

## 1 · Put a boundary on the model

Let $B$ be the symmetric Hessian of our local energy model. Choose the entire step by solving

```math
\min_{\|s\|\leq\Delta} m(s)=g^Ts+\tfrac12s^TBs.
```

The constant current energy has been subtracted. A positive radius makes the feasible set compact. Even a negative eigenvalue leaves this constrained minimum finite. For a model step with positive predicted decrease define

```math
\mathrm{pred}=-m(s),\qquad \mathrm{ared}=E(q)-E(q+s),\qquad
\rho=\frac{\mathrm{ared}}{\mathrm{pred}}.
```

A negative ratio signals an uphill trial. A ratio near one means accurate agreement for that step. A ratio above one means the energy fell further than predicted. A nearly zero denominator makes the ratio unreliable. Check stationarity and model decrease first.

```python
import os, sys, subprocess, io
os.environ["OMP_NUM_THREADS"] = "1"
if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "pyscf==2.15.0", "ipywidgets>=8"])

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display
import ipywidgets as widgets
import pyscf
from pyscf import gto, scf
from pyscf.data.nist import BOHR  # angstrom per bohr

ink, sea, rust, gold = "#172f49", "#007f7b", "#c34431", "#cc880e"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#aabac9", "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.labelcolor": ink,
                     "text.color": ink, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e7ecf0", "legend.frameon": False,
                     "lines.linewidth": 2, "font.size": 10})
np.set_printoptions(precision=7, suppress=True)
print("PySCF", pyscf.__version__, " |  NumPy", np.__version__)

def show(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=135, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    display(Image(data=buf.getvalue()))

def explore(draw, **controls):
    # Save a readable default frame even in viewers without a widget kernel.
    if os.environ.get("MO_BATCH") == "1" or "ipykernel" not in sys.modules:
        show(draw(**{k: c.value for k, c in controls.items()}))
        return
    out = widgets.Output()
    def update(change=None):
        with out:
            out.clear_output(wait=True)
            show(draw(**{k: c.value for k, c in controls.items()}))
    for control in controls.values():
        control.observe(update, names="value")
    display(widgets.VBox([*controls.values(), out]))
    update()
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
```

## 2 · Reproduce the failed water step

For H coordinates $(\pm q_1/\sqrt2,0,q_2/\sqrt2)$ and fixed O at the origin, stack the rows as $x=Pq$. The two orthonormal columns make our radius the norm of all Cartesian displacements in this fixed frame. Use $P^Tg_x$ and $P^TH_xP$. Remember that the PySCF Hessian stores both atom indices first.

```python
P = np.array([[0,0,0,1,0,0,-1,0,0],
              [0,0,0,0,0,1, 0,0,1]],dtype=float).T/np.sqrt(2)
np.testing.assert_allclose(P.T@P,np.eye(2),atol=1e-14)

def geometry(r_ang,angle_deg):
    t = np.deg2rad(angle_deg)/2
    return np.sqrt(2)*r_ang/BOHR*np.array([np.sin(t),np.cos(t)])

def physical(q):
    return np.linalg.norm(q)*BOHR/np.sqrt(2), 2*np.rad2deg(np.arctan2(*q))

def solve(symbols,xyz):
    mol = gto.M(atom=list(zip(symbols,xyz)),basis="6-31g",unit="Bohr",verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-9
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF failed. Inspect the trial geometry.")
    return mf

def water(q):
    if np.min(q) <= 0:
        raise ValueError("Outside the chosen water coordinate chart")
    return solve("OHH",(P@q).reshape(3,3))

def fg(q):
    mf = water(q)
    return mf.e_tot, P.T@mf.nuc_grad_method().kernel().ravel()

q0 = geometry(1.12,92.)
tol = 1e-5  # Euclidean norm in the two-dimensional subspace, Eh/bohr

def fgh(q):
    mf = water(q)
    gx = mf.nuc_grad_method().kernel().ravel()
    tensor = mf.Hessian().kernel()
    H = tensor.transpose(0,2,1,3).reshape(9,9)
    B = P.T@H@P
    assert abs(B-B.T).max() < 1e-6
    return mf.e_tot, P.T@gx, (B+B.T)/2

def reduction(g,B,s):
    return -(g@s+.5*s@B@s)

f0,g0,B0 = fgh(q0)
newton = np.linalg.solve(B0,-g0)
pred = reduction(g0,B0,newton)
actual = f0-water(q0+newton).e_tot
print(f"Newton length {np.linalg.norm(newton):.5f} bohr")
print(f"Predicted {pred*1e3:+.4f} mEh   observed {actual*1e3:+.4f} mEh   ratio {actual/pred:+.4f}")
assert pred > 0 > actual
```

```text
Newton length 1.07572 bohr
Predicted +70.8840 mEh   observed -26.6710 mEh   ratio -0.3763
```

## 3 · Derive the optimality conditions

Use the Lagrangian $m(s)+\lambda(s^Ts-\Delta^2)/2$. Differentiating with respect to the step gives a shifted linear system. A global solution of the quadratic trust-region problem is characterized by

```math
(B+\lambda I)s=-g,\qquad B+\lambda I\succeq 0,\qquad
\lambda\geq0,\quad\|s\|\leq\Delta,\quad
\lambda(\Delta^2-\|s\|^2)=0.
```

Why is this sufficient even for an indefinite Hessian? For any feasible competitor $v$, substitute $g=-(B+\lambda I)s$ in the difference of quadratic values. Rearrange to get

```math
m(v)-m(s)=\tfrac12(v-s)^T(B+\lambda I)(v-s)
+\tfrac{\lambda}{2}(\|s\|^2-\|v\|^2).
```

The first term is nonnegative. Either the multiplier vanishes or the chosen step reaches the boundary, so the second term is nonnegative too. A positive-definite Hessian and a feasible Newton step give the interior case. A boundary solution can change direction because shifting eigenvalues penalizes soft directions differently.

## 4 · Reduce a matrix problem to a scalar root

Diagonalize $B=U\mathrm{diag}(d_i)U^T$ and write $b=U^Tg$. For $\lambda\gt\max(0,-d_{\min})$ all denominators are positive,

```math
s_i^{\rm eig}=-\frac{b_i}{d_i+\lambda},\qquad
F(\lambda)=\sum_i\frac{b_i^2}{(d_i+\lambda)^2}-\Delta^2,\qquad
F'(\lambda)=-2\sum_i\frac{b_i^2}{(d_i+\lambda)^3}.
```

For a nonzero gradient this function decreases strictly. Expand the upper bound until the step fits, then bisect. The lower bound may itself be a valid singular solution.

**The hard case.** Suppose $d_{\min}\lt0$ and the gradient has zero projection onto its eigenspace. At $\lambda=-d_{\min}$ form the minimum-norm particular solution by setting those components to zero. If it lies inside the sphere, add a vector in that eigenspace with length $\sqrt{\Delta^2-\lVert s_{\rm part}\rVert^2}$. Either sign gives the same model value. For a positive-semidefinite matrix with zero multiplier we can simply use the feasible minimum-norm solution.

The small threshold below distinguishes numerical zeros for these examples. It is an absolute tolerance in the stated atomic units. A nearly singular, badly scaled large problem needs a more careful solver.

```python
def trust_step(g,B,radius):
    if radius <= 0:
        raise ValueError("Positive radius required")
    np.testing.assert_allclose(B,B.T,atol=1e-11,rtol=0)
    d,U = np.linalg.eigh(B)
    b = U.T@g
    lower = max(0.,-d[0])
    den = d+lower
    null = den < 1e-12
    if np.linalg.norm(b[null]) <= 1e-12:
        part = np.divide(-b,den,out=np.zeros_like(b),where=~null)
        if np.linalg.norm(part) <= radius:
            if lower > 0:
                part[np.flatnonzero(null)[0]] = np.sqrt(max(0.,radius**2-part@part))
                return U@part,lower,"hard"
            return U@part,0.,"free"

    def at(mu):
        return -b/(d+mu)
    upper = lower+1.
    while np.linalg.norm(at(upper)) > radius:
        upper = lower+2*(upper-lower)
    for _ in range(80):
        mid = (lower+upper)/2
        if mid==lower or mid==upper:
            break
        if np.linalg.norm(at(mid)) > radius:
            lower = mid
        else:
            upper = mid
    return U@at(upper),upper,"boundary"

def certify(g,B,radius,s,mu):
    shifted = B+mu*np.eye(len(s))
    assert mu >= 0 and np.linalg.eigvalsh(shifted).min() >= -1e-10
    assert np.linalg.norm(s) <= radius+1e-9
    assert abs(mu*(radius**2-s@s)) < 1e-9
    assert np.linalg.norm(shifted@s+g) < 1e-9

for radius in [.1,.3,.6,1.2]:
    s,mu,kind = trust_step(g0,B0,radius)
    certify(g0,B0,radius,s,mu)
    print(f"Δ {radius:.2f}  {kind:9}  λ {mu:.5f}  step {s}")
```

```text
Δ 0.10  boundary   λ 1.23848  step [-0.0538812 -0.0842426]
Δ 0.30  boundary   λ 0.31817  step [-0.143396  -0.2635101]
Δ 0.60  boundary   λ 0.09386  step [-0.2352697 -0.5519494]
Δ 1.20  free       λ 0.00000  step [-0.3025647 -1.0322916]
```

## 5 · Compare three cheaper constructions

**Cauchy point.** Substitute $s=-tg$ into the model. Differentiating in $t$ gives the free minimizer $t=g^Tg/(g^TBg)$ for positive directional curvature. Truncate at $t=\Delta/\lVert g\rVert$. With nonpositive curvature, follow the ray to the boundary.

**Dogleg.** For a positive-definite matrix, follow steepest descent to its free line minimizer and then follow a straight segment toward the Newton step. Stop at the first boundary intersection, or take Newton if feasible. For $s=z+\tau d$ solve the quadratic

```math
(d^Td)\tau^2+2(z^Td)\tau+z^Tz-\Delta^2=0.
```

**Steihaug truncated conjugate gradients.** Start at zero with residual $r=g+Bz$ and direction $d=-r$. Minimize along that direction with $\alpha=r^Tr/(d^TBd)$ and use the conjugate update $d_{\rm new}=-r_{\rm new}+\beta d$ where $\beta=\lVert r_{\rm new}\rVert^2/\lVert r\rVert^2$. Exit at a boundary crossing or nonpositive curvature. Only products with $B$ are needed. A zero initial gradient makes this version blind to negative curvature outside its generated space.

```python
def edge(z,d,radius):
    zz,zd,dd = z@z,z@d,d@d
    tau = (-zd+np.sqrt(max(0.,zd**2+dd*(radius**2-zz))))/dd
    return z+tau*d

def cauchy(g,B,radius):
    if np.linalg.norm(g)==0:
        return np.zeros_like(g)
    t = radius/np.linalg.norm(g)
    if g@B@g > 0:
        t = min(t,(g@g)/(g@B@g))
    return -t*g

def dogleg(g,B,radius):
    np.linalg.cholesky(B)
    n = np.linalg.solve(B,-g)
    if np.linalg.norm(n) <= radius:
        return n
    c = cauchy(g,B,radius)
    if np.linalg.norm(c) >= radius*(1-1e-12):
        return c
    return edge(c,n-c,radius)

def truncated(g,product,radius):
    z = np.zeros_like(g)
    r,d = g.copy(),-g.copy()
    if np.linalg.norm(r) < 1e-12:
        return z
    for _ in range(len(g)):
        Bd = product(d)
        if d@Bd <= 0:
            return edge(z,d,radius)
        alpha = (r@r)/(d@Bd)
        if np.linalg.norm(z+alpha*d) >= radius:
            return edge(z,d,radius)
        z = z+alpha*d
        new = r+alpha*Bd
        if np.linalg.norm(new) < 1e-11:
            return z
        d = -new+(new@new)/(r@r)*d
        r = new
    return z

def alternatives(radius):
    return {"Cauchy":cauchy(g0,B0,radius),
            "Dogleg":dogleg(g0,B0,radius),
            "Truncated CG":truncated(g0,lambda d:B0@d,radius),
            "Spectral":trust_step(g0,B0,radius)[0]}

for label,s in alternatives(1.).items():
    print(f"{label:14}  step {s}   model drop {1e3*reduction(g0,B0,s):.4f} mEh")
```

```text
Cauchy          step [-0.5172679 -0.7474907]   model drop 63.1072 mEh
Dogleg          step [-0.3850284 -0.9229047]   model drop 69.7368 mEh
Truncated CG    step [-0.3850284 -0.9229047]   model drop 69.7368 mEh
Spectral        step [-0.2966952 -0.9549722]   model drop 70.5576 mEh
```

## 6 · Interact with the first trust region

Move the radius through the Newton length. On the left, contours show the **quadratic** change, with the origin at the current geometry. The right panel compares predicted and measured drops for the spectral step only. The energy of each such point is computed with a new SCF calculation. Closer agreement at smaller radii often comes at the cost of shorter progress.

Two methods can choose the same step. With an early boundary crossing the first truncated CG direction coincides with the Cauchy ray. Overlapping symbols are expected.

```python
radii = np.linspace(.05,1.3,26)
drops = []
for radius in radii:
    choices = alternatives(radius)
    s = choices["Spectral"]
    pred = reduction(g0,B0,s)
    for candidate in choices.values():
        assert np.linalg.norm(candidate) <= radius+1e-9
        assert reduction(g0,B0,candidate) <= pred+1e-10
    drops.append((pred,f0-water(q0+s).e_tot))
drops = np.array(drops)*1000

def region(index):
    radius = radii[index]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    span = np.linspace(-1.4,1.4,110)
    xy = np.stack(np.meshgrid(span,span),axis=-1)
    model = xy@g0+.5*np.einsum("...i,ij,...j->...",xy,B0,xy)
    ax.contour(span,span,model,levels=20,colors="#ccd9df",linewidths=.9)
    ax.add_patch(plt.Circle((0,0),radius,fill=False,color=ink,ls="--"))
    ax.scatter(0,0,c=ink,s=20)
    for (label,p),col,marker in zip(alternatives(radius).items(),[gold,rust,ink,sea],["o","s","+","x"]):
        ax.plot(*p,marker=marker,mec=col,mfc="none",ms=10,mew=1.8,ls="",label=label)
    ax.set(aspect="equal",title=f"Radius {radius:.2f} bohr",xlabel="Step along q₁",ylabel="Step along q₂")
    ax.legend(fontsize=8,ncol=2,loc="upper right",frameon=True)
    for j,(name,color) in enumerate([("Predicted",ink),("Measured",sea)]):
        bx.plot(radii,drops[:,j],label=name,color=color)
        bx.scatter(radius,drops[index,j],s=55,color=color,zorder=5)
    bx.axhline(0,color=rust,lw=1)
    bx.axvline(radius,color=gold,lw=1)
    bx.set(title=f"Agreement ratio {drops[index,1]/drops[index,0]:+.3f}",
           xlabel="Radius (bohr)",ylabel="Energy decrease (mEh)")
    bx.legend()
    return fig

explore(region,index=widgets.IntSlider(min=0,max=len(radii)-1,value=17,
                                  description="Radius index",continuous_update=False))
```

![Trust circle and candidate steps over water model contours with predicted and measured energy drops.](../../figures/08-trust-regions-1.png)

## 7 · Implement acceptance, rejection and radius updates

Use the following policy for this experiment. Accept if $\rho\gt0.1$. When $\rho\lt0.25$, quarter the radius. When $\rho\gt0.75$ and the step touches the boundary, double the radius up to 1.5 bohr. Otherwise leave it unchanged. A modestly successful step can be accepted while shrinking the radius. A rejected trial changes the radius while retaining the old geometry, gradient and Hessian.

Recompute the gradient only after accepting an energy. Reuse the SCF object at that geometry. Count every attempted move and record the radius **before** changing it. Start with a deliberately generous radius to test rejection.

```python
def optimize(start,radius=1.2):
    q = start.copy()
    m = water(q)
    log = []
    Hcalls = 0
    for _ in range(25):
        g = P.T@m.nuc_grad_method().kernel().ravel()
        if np.linalg.norm(g) < tol:
            return q,log,Hcalls
        T = m.Hessian().kernel()
        Hcalls += 1
        B = P.T@T.transpose(0,2,1,3).reshape(9,9)@P
        B = (B+B.T)/2
        for _ in range(15):
            s,mu,kind = trust_step(g,B,radius)
            certify(g,B,radius,s,mu)
            pred = reduction(g,B,s)
            if pred <= 0:
                raise ArithmeticError("Predicted decrease is nonpositive")
            trial = water(q+s)
            actual = m.e_tot-trial.e_tot
            rho = actual/pred
            keep = rho > .1
            log.append((radius,kind,pred,actual,rho,keep))
            if rho < .25:
                radius *= .25
            elif rho > .75 and np.linalg.norm(s) >= .99*radius:
                radius = min(1.5,2*radius)
            if keep:
                q,m = q+s,trial
                break
        else:
            raise RuntimeError("Repeated rejection")
    raise RuntimeError("Outer iteration limit")

end,log,nh = optimize(q0)
for radius,kind,pred,actual,rho,keep in log:
    print(f"Δ {radius:.3f}  {kind:9}   pred {pred:.3e}  actual {actual:+.3e}  "
          f"ρ {rho:+.3f}   {'accept' if keep else 'reject'}")
moves = sum(bool(row[-1]) for row in log)
print(moves,"moves,",len(log)+1,"energies,",moves+1,"gradients,",nh,"Hessians")
assert not log[0][-1] and nh == moves
def audit(q):
    mf = water(q)
    cart = mf.nuc_grad_method().kernel()
    r, angle = physical(q)
    print(f"OH {r:.6f} Å   angle {angle:.5f}°   E {mf.e_tot:.10f} Eh")
    print(f"Max Cartesian gradient {abs(cart).max():.3e} Eh/bohr")
    assert np.linalg.norm(P.T@cart.ravel()) < tol
    assert abs(cart).max() < 2*tol
    # Independent reference from Chapter 02, rounded to the printed precision.
    assert abs(r-.9496306) < .0001 and abs(angle-111.54537) < .01

audit(end)
```

```text
Δ 1.200  free        pred 7.088e-02  actual -2.667e-02  ρ -0.376   reject
Δ 0.300  boundary    pred 3.503e-02  actual +3.282e-02  ρ +0.937   accept
Δ 0.600  free        pred 1.251e-02  actual +1.163e-02  ρ +0.930   accept
Δ 0.600  free        pred 2.935e-04  actual +2.996e-04  ρ +1.021   accept
Δ 0.600  free        pred 4.067e-07  actual +4.071e-07  ρ +1.001   accept
4 moves, 6 energies, 5 gradients, 4 Hessians
OH 0.949630 Å   angle 111.54533°   E -75.9853591764 Eh
Max Cartesian gradient 6.519e-07 Eh/bohr
```

## 8 · The hard case in planar ammonia

Use coordinates $u=\sqrt3 r$ for a common radial movement of three hydrogens and $z$ for out-of-plane nitrogen displacement. Put hydrogens 120° apart on the xy plane. These linear coordinates have orthonormal columns. Choose a radius slightly compressed from Chapter 02's planar stationary geometry so the radial derivative is nonzero.

Reflection through the plane implies $E(u,z)=E(u,-z)$. Thus $g_z$ and the mixed derivative vanish at zero height. Verify these symmetry predictions before setting tiny numerical remnants to zero. Curvature along z can be negative even though the gradient has no z component. The hard case is now visible within a real molecular subspace.

```python
phi = 2*np.pi*np.arange(3)/3
radial = np.column_stack([np.cos(phi),np.sin(phi),np.zeros(3)])/np.sqrt(3)
A = np.zeros((12,2))
A[3:,0] = radial.ravel()
A[2,1] = 1.
np.testing.assert_allclose(A.T@A,np.eye(2),atol=1e-12)

def ammonia(q):
    return solve("NHHH",(A@q).reshape(4,3))

qa = np.array([np.sqrt(3)*1.85,0.])
ma = ammonia(qa)
ga = A.T@ma.nuc_grad_method().kernel().ravel()
Ba = A.T@ma.Hessian().kernel().transpose(0,2,1,3).reshape(12,12)@A
print("Gradient",ga,"\nProjected Hessian\n",Ba)
assert abs(ga[1]) < 1e-9 and max(abs(Ba[0,1]),abs(Ba[1,0])) < 1e-8
ga[1] = Ba[0,1] = Ba[1,0] = 0.
assert Ba[1,1] < 0 < Ba[0,0] and abs(ga[0]) > 1e-4
radius = .24
step,mu,kind = trust_step(ga,Ba,radius)
certify(ga,Ba,radius,step,mu)
cg = truncated(ga,lambda v:Ba@v,radius)
print(kind,"   multiplier",mu,"  spectral step",step,"   CG step",cg)
assert kind=="hard" and abs(cg[1]) < 1e-10
assert reduction(ga,Ba,step) > reduction(ga,Ba,cg)
```

```text
Gradient [-0.0139346 -0.       ]
Projected Hessian
 [[ 0.586947  -0.       ]
 [-0.        -0.0270414]]
hard    multiplier 0.02704137542615248   spectral step [0.0226952 0.2389245]    CG step [0.0237408 0.       ]
```

## 9 · Worked challenge, test both signs with fresh energies

The linear system is singular at the hard-case multiplier. Adding either sign of the negative mode gives a feasible global model minimum. Predict whether the actual energies will be equal. In this molecular example a symmetry operation interchanges the geometries, so even higher-order terms respect the equality.

Independently sample the circle to check the optimum and compare the true energies of the two displacements. The circle is a model diagnostic. Only the highlighted molecular comparisons below require fresh electronic calculations.

```python
mirror = step*np.array([1.,-1.])
steps = [step,mirror,cg]
calc = np.array([ammonia(qa+s).e_tot-ma.e_tot for s in steps])
model = np.array([-reduction(ga,Ba,s) for s in steps])
print("Model changes (mEh)",model*1000,"\nRHF changes (mEh)",calc*1000)
assert abs(calc[0]-calc[1]) < 1e-9 and max(calc[:2]) < 0
angles = np.linspace(-180,180,721)
circle = radius*np.column_stack([np.cos(np.deg2rad(angles)),np.sin(np.deg2rad(angles))])
change = np.array([-reduction(ga,Ba,s) for s in circle])
assert model[0] <= change.min()+1e-10
fig,(ax,bx) = plt.subplots(1,2,figsize=(10.4,3.7),layout="constrained")
ax.plot(angles,1000*change,color=ink)
for s in steps[:2]:
    ax.scatter(np.rad2deg(np.arctan2(s[1],s[0])),1000*model[0],color=rust,zorder=4)
ax.set(title="Ammonia   ·   two equal minima",xlabel="Step angle on circle (degrees)",
       ylabel="Model change (mEh)")
x = np.arange(3)
bx.bar(x-.18,1000*model,.36,color=ink,label="Model")
bx.bar(x+.18,1000*calc,.36,color=sea,label="RHF")
bx.set(title="Moving away from the plane",xticks=x,xticklabels=["Branch A","Branch B","CG"],
       ylabel="Energy change (mEh)")
bx.legend(fontsize=8,loc="lower right")
show(fig)
```

```text
Model changes (mEh) [-0.9369157 -0.9369157 -0.165409 ]
RHF changes (mEh) [-0.4600778 -0.4600778 -0.167923 ]
```

![Planar ammonia model on the trust circle and measured energy changes for two equivalent distortions and CG.](../../figures/08-trust-regions-2.png)

The CG iterations stayed in the radial subspace because the Hessian maps it into itself. An ordinary gradient-only stopping test at the exact planar saddle could terminate before even attempting a step. Always classify a candidate with curvature information. The hard-case calculation demonstrates minimization away from the saddle. A transition-state search would deliberately retain one unstable direction.

## 10 · From model radius to molecular coordinates

The boundary here is Euclidean in two explicitly scaled coordinates. A radius in mixed bond distances and angles needs a defined metric. Internal coordinates also require converting the proposed step back to Cartesian geometry. Those choices motivate the next group of chapters.

## Reading and source map

- [Moré and Sorensen, SIAM Journal on Scientific and Statistical Computing 4, 553–572 (1983)](https://doi.org/10.1137/0904038) develops the trust-region subproblem. Our dense eigendecomposition and bisection implement the optimality equations for teaching.
- [Steihaug, SIAM Journal on Numerical Analysis 20, 626–637 (1983)](https://doi.org/10.1137/0720042) develops the conjugate-gradient approach. Compare the product callback with Chapter 03's gradient differences.
- [Nocedal and Wright, Numerical Optimization, chapter 4](https://doi.org/10.1007/978-0-387-40065-5) covers the Cauchy point, dogleg and global solution conditions.
- [PySCF RHF Hessian](https://pyscf.org/_modules/pyscf/hessian/rhf.html) supplies the derivative blocks. [SciPy's optimization guide](https://docs.scipy.org/doc/scipy/tutorial/optimize.html) describes related large-scale solvers.

---

[Learning curvature with BFGS and L-BFGS](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/classical-optimization/07-quasi-newton.md)