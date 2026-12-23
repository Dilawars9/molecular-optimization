# 20 · Hessian products and Krylov solvers

[← 19](../transition-states/19-string-and-geodesics.md) · [All chapters](../../LEARNING.md) · [Topic](README.md) · [Theory](../../THEORY.md) · [Next 21](../modern-methods/21-gaussian-processes.md)  |  Helpful first [02](../foundations/02-hessian.md) · [08](../classical-optimization/08-trust-regions.md)

[Open in Google Colab](https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/20-hessian-products.ipynb) · [Notebook](../../notebooks/20-hessian-products.ipynb)

**How much curvature do we need to move a molecule?** Compute the softest projected curvature and a Newton step for a distorted hydrogen peroxide molecule. Give the iterative algorithms only a function that multiplies a vector. Afterward, form an analytic Hessian to measure the error. Chapters 02 and 08 supply the projection and trust-region prerequisites.

## 1 · Two ways to ask for curvature

Write the Cartesian gradient as $g(x)$ in hartree per bohr. Taylor expansion in a unit direction $u$ gives

```math
g(x\pm hu)=g(x)\pm hHu+\tfrac12 h^2 D_u^2g(x)\pm\tfrac16 h^3 D_u^3g(x)+O(h^4).
```

Subtract the two gradients and set $u=v/\lVert v\rVert$. The length factor matters because an iterative solver may send unnormalized search directions.

```math
Hv=\lVert v\rVert\frac{g(x+hu)-g(x-hu)}{2h}+O(\lVert v\rVert h^2).
```

An error of size $\epsilon$ in either electronic gradient contributes up to $\lVert v\rVert\epsilon/h$. Making the displacement arbitrarily small eventually amplifies that error. A zero vector requires no electronic call.

Alternatively differentiate the self-consistent equations once along the requested perturbation. For occupied orbitals $C_o$, differentiation of $FC_o=SC_o\epsilon_o$ produces

```math
F C_o^{(v)}-S C_o^{(v)}\epsilon_o
=-(F^{(v)}-S^{(v)}\epsilon_o)C_o+SC_o\epsilon_o^{(v)}.
```

The Fock derivative contains the induced density. PySCF's `gen_hop` contracts the perturbation before solving the coupled orbital response. It also constructs a partial Hessian and caches derivative integrals. The iterative solver avoids a full relaxed Hessian. This particular electronic backend still incurs quadratic storage.

## 2 · Freeze a local vibrational basis

Use H, O, O, H in that order. The geometry builder accepts Å and degrees, then converts to bohr. The left singular vectors orthogonal to three translations and three infinitesimal rotations give the twelve by six matrix $Q$. Hold it fixed at the expansion point. With unit masses we seek the Cartesian curvature $A=Q^THQ$. Rebuilding a basis at each displaced geometry and subtracting components in different frames would change the derivative.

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

from functools import lru_cache
from scipy import constants as const
kcal = const.physical_constants["Hartree energy"][0]*const.N_A/4184
def electronic(x,symbols="HCN",charge=0,basis="6-31g(d)"):
    mol = gto.M(atom=list(zip(symbols,x)),unit="Bohr",basis=basis,
                charge=charge,spin=0,verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol,mf.conv_tol_grad,mf.max_cycle = 1e-11,1e-7,100
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF failed. Inspect the geometry and electronic state.")
    return mf

def derivatives(mf):
    g = mf.nuc_grad_method().kernel().ravel()
    T = mf.Hessian().kernel()
    H = T.transpose(0,2,1,3).reshape(g.size,g.size)
    assert np.max(abs(H-H.T)) < 1e-5
    return g,(H+H.T)/2

def peroxide(phi=110., lengths=(.97,1.46,.97), bends=(100.,100.)):
    r,d,s = np.array(lengths)/BOHR
    a,b,t = np.deg2rad([*bends,phi])
    return np.array([[r*np.cos(a),r*np.sin(a),0.],
                     [0.,0.,0.],[d,0.,0.],
                     [d-s*np.cos(b),s*np.sin(b)*np.cos(t),s*np.sin(b)*np.sin(t)]])

def complement(x,mass):
    z = x-np.average(x,axis=0,weights=mass)
    root = np.sqrt(mass)[:,None]
    columns = [(root*e).ravel() for e in np.eye(3)]
    columns += [(root*np.cross(e,z)).ravel() for e in np.eye(3)]
    U,s,_ = np.linalg.svd(np.column_stack(columns),full_matrices=True)
    return U[:,np.count_nonzero(s>s[0]*1e-9):]

def modes(x,H,mass):
    Q = complement(x,mass)
    inv = 1/np.sqrt(np.repeat(mass,3))
    K = inv[:,None]*H*inv[None,:]
    d,V = np.linalg.eigh(Q.T@K@Q)
    return d,Q@V

def spectrum(d):
    Eh = const.physical_constants["Hartree energy"][0]
    a0 = const.physical_constants["Bohr radius"][0]
    return np.sign(d)*np.sqrt(abs(d)*Eh/(a0*a0*const.u))/(2*np.pi*const.c*100)

from pyscf.hessian.rhf import gen_hop
x = peroxide(115,(.98,1.45,.96),(101,103))
mf = electronic(x,"HOOH")
Q = complement(x,np.ones(4))
g = Q.T@mf.nuc_grad_method().kernel().ravel()
hop,partial_diag = gen_hop(mf.Hessian())
def action(v):
    return Q.T@hop(Q@v)

def gradient(z):
    return electronic(z,"HOOH").nuc_grad_method().kernel().ravel()

print("Q shape",Q.shape,"projected force norm",np.linalg.norm(g))
print("Partial diagonal",partial_diag)
```

```text
PySCF 2.15.0  |  NumPy 2.5.5
```

```text
Q shape (12, 6) projected force norm 0.06016898169126095
Partial diagonal [ 0.086754   0.2900186  0.001302  -0.3136869  0.2493359 -0.0862313
 -0.3230973 -0.020611   0.2247729  0.0817867  0.0497553  0.2853931]
```

## 3 · Extract an eigenpair from products

Start with $v_1$ and build an orthonormal basis of the Krylov space spanned by $v_1,Av_1,\ldots,A^{k-1}v_1$. Store both $V$ and $W=AV$. Minimize the Rayleigh quotient of $Vy$ over unit $y$. The constraint gives

```math
T y=\theta y,\quad T=V^TW,\quad r=Wy-\theta Vy,\quad V^Tr=0.
```

The residual is orthogonal to all directions searched. For a real symmetric operator, expanding $Vy$ in the exact eigenbasis shows that some eigenvalue lies within $\lVert r\rVert$ of $\theta$. The residual cannot tell you which one. A seed exactly orthogonal to the lowest mode can miss it completely.

In exact arithmetic symmetry makes the projected matrix tridiagonal. Indeed $Av_i$ belongs to the first $i+1$ vectors and $v_i^TAv_j=(Av_i)^Tv_j$ vanishes when $j>i+1$. We use two orthogonalization passes against every saved vector, a more expensive but transparent variant of the Lanczos construction. Explicit symmetrization removes small antisymmetry from iterative electronic response.

```python
def difference_product(gradient,x,v,h):
    length = np.linalg.norm(v)
    if length==0:
        return np.zeros_like(v)
    dx = (h/length)*v.reshape(x.shape)
    return length*(gradient(x+dx)-gradient(x-dx))/(2*h)

def ritz(action,start,steps):
    # Store both columns for the explicit residual check.
    w = np.asarray(start,dtype=float).copy()
    if np.linalg.norm(w)==0:
        raise ValueError("A nonzero Krylov seed is required")
    vectors,products,history = [],[],[]
    for k in range(min(steps,len(w))):
        v = w/np.linalg.norm(w)
        w = action(v)
        vectors.append(v)
        products.append(w)
        V,AV = np.column_stack(vectors),np.column_stack(products)
        T = V.T@AV
        lam,Y = np.linalg.eigh((T+T.T)/2)
        y = Y[:,0]
        residual = AV@y-lam[0]*(V@y)
        history.append((lam[0],np.linalg.norm(residual),V@y))
        w = w-V@(V.T@w)
        w -= V@(V.T@w)
        if np.linalg.norm(w)<1e-11:
            break
    return history

seed = np.random.default_rng(42).normal(size=len(g))
hist = ritz(action,seed,len(g))
for k,(lam,res,mode) in enumerate(hist,1):
    print(k,"lowest Ritz value",lam,"residual",res)
```

```text
1 lowest Ritz value 0.4675051141244023 residual 0.37712666322943206
2 lowest Ritz value 0.2163170354556469 residual 0.15107861757698374
3 lowest Ritz value 0.16196584398720176 residual 0.07662057602430113
4 lowest Ritz value 0.14490712519477578 residual 0.09679223443225116
5 lowest Ritz value 0.040280786108654584 residual 0.03587176196964142
6 lowest Ritz value 0.030808435170304398 residual 2.2673812016199456e-09
```

## 4 · Audit against dense derivatives

Only here do we assemble the independent dense reference. Check the error of the *vector*, since the scalar $v^THv$ hides errors perpendicular to $v$. Scan displacements over several orders of magnitude. The electronic convergence settings determine where the useful interval ends.

```python
_,H = derivatives(mf)
A = Q.T@H@Q
d,U = np.linalg.eigh(A)
hs = np.logspace(-6,-1,11)
def error(h):
    return np.linalg.norm(Q.T@difference_product(gradient,x,Q@seed,h)-A@seed)
errors = np.array([error(h) for h in hs])
analytic = np.linalg.norm(action(seed)-A@seed)
print("Dense spectrum",d,"response product error",analytic)
assert min(errors)<1e-5 and analytic<1e-6 and abs(hist[-1][0]-d[0])<1e-6
fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
ax.loglog(hs,errors,"o-",color=sea,label="Gradient difference")
ax.axhline(analytic,color=rust,ls="--",label="Response")
ax.set(title="Displacement sweep",xlabel="h / bohr",ylabel="Product error / (Eh per bohr²)")
ax.legend()
k = np.arange(1,len(hist)+1)
bx.semilogy(k,[abs(a-d[0]) for a,b,v in hist],"o-",color=sea,label="Eigenvalue error")
bx.semilogy(k,[b for a,b,v in hist],"s--",color=rust,label="Residual")
bx.set(title="Resolving the soft mode",xlabel="Products",ylabel="Magnitude / (Eh per bohr²)")
bx.legend()
show(fig)
```

```text
Dense spectrum [0.0308084 0.1616994 0.1982164 0.5782995 1.0113257 1.1827582] response product error 2.0869783715400078e-09
```

![Error of two Hessian products and convergence of the lowest projected eigenvalue.](../../figures/20-hessian-products-1.png)

## 5 · Solve a different problem with the same operator

Seek a small step minimizing $g^Ts+s^TAs/2$ inside a ball of radius $\Delta$. For residual $r=g+As$ initialize $p=-r$. Minimizing on $s+\alpha p$ sets $p^Tr+\alpha p^TAp=0$. Conjugacy makes $p^Tr=-r^Tr$ and gives the recurrence

```math
\alpha=\frac{r^Tr}{p^TAp},\quad r_+=r+\alpha Ap,\quad
p_+=-r_++\frac{r_+^Tr_+}{r^Tr}p.
```

For nonpositive curvature there is no finite forward minimum along the ray. The same boundary calculation applies when a positive-curvature step exceeds the radius. Solve $\lVert s+\tau p\rVert^2=\Delta^2$ for its positive root,

```math
\tau=\frac{-s^Tp+\sqrt{(s^Tp)^2+(p^Tp)(\Delta^2-s^Ts)}}{p^Tp}.
```

This is truncated conjugate gradient. It produces an approximate constrained solution. Early termination at the boundary need not minimize over the entire sphere. At a stationary saddle a zero gradient gives no Krylov seed, so run a separate curvature search.

```python
def truncated_cg(action,g,radius,tol=1e-7):
    if radius<=0:
        raise ValueError("Positive radius required")
    x = np.zeros_like(g)
    r = g.copy()
    p = -r
    if np.linalg.norm(r)<=tol:
        return x,"stationary",0
    for k in range(len(g)):
        Ap = action(p)
        c = p@Ap
        if c<=0 or np.linalg.norm(x+(r@r/c)*p)>=radius:
            b = x@p
            tau = (-b+np.sqrt(b*b+(p@p)*(radius**2-x@x)))/(p@p)
            return x+tau*p,("curvature" if c<=0 else "boundary"),k+1
        alpha = (r@r)/c
        x += alpha*p
        new = r+alpha*Ap
        if np.linalg.norm(new)<tol:
            return x,"residual",k+1
        p = -new+(new@new)/(r@r)*p
        r = new
    return x,"dimension",len(g)

radii = np.linspace(.025,.2,15)
runs = [truncated_cg(action,g,r) for r in radii]
newton = np.linalg.solve(A,-g)
print("Newton length",np.linalg.norm(newton))
assert np.linalg.norm(runs[-1][0]-newton)<2e-5
for r,(s,reason,calls) in zip(radii,runs):
    assert np.linalg.norm(s)<=r+1e-9
    assert g@s+.5*s@A@s<0
    print(f"{r:.4f}   {reason:10}   {calls} products")
```

```text
Newton length 0.1403268272583639
0.0250   boundary     1 products
0.0375   boundary     1 products
0.0500   boundary     1 products
0.0625   boundary     1 products
0.0750   boundary     1 products
0.0875   boundary     1 products
0.1000   boundary     2 products
0.1125   boundary     3 products
0.1250   boundary     3 products
0.1375   boundary     5 products
0.1500   dimension    6 products
0.1625   dimension    6 products
0.1750   dimension    6 products
0.1875   dimension    6 products
0.2000   dimension    6 products
```

## 6 · Does the move work on the molecule?

Compute the electronic energy again for each candidate. Divide actual reduction by predicted reduction. A ratio near one means this quadratic predicted that move well. All candidates start at the same peroxide structure. The plot projects steps into the two eigenvectors with the largest Newton components. The three-dimensional molecular structure has six independent vibrational directions.

```python
actual = np.array([mf.e_tot-electronic(x+(Q@s).reshape(4,3),"HOOH").e_tot for s,_,_ in runs])
pred = np.array([-g@s-.5*s@A@s for s,_,_ in runs])
assert actual[-1]>0
def panel(index):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    plane = U[:,np.argsort(abs(U.T@newton))[-2:]]
    z = np.array([s for s,_,_ in runs])@plane
    ax.plot(*z.T,"o-",color=sea,ms=4)
    ax.scatter(*(newton@plane),marker="*",color=ink,s=160,label="Newton",zorder=4)
    ax.scatter(*z[index],color=rust,s=65,zorder=5)
    ax.set(title=f"Radius {radii[index]:.4f} bohr",xlabel="Mode A / bohr",ylabel="Mode B / bohr")
    ax.legend()
    bx.plot(radii,actual/pred,"o-",color=sea)
    bx.axhline(1,ls="--",color=ink,lw=1)
    bx.scatter(radii[index],actual[index]/pred[index],s=70,color=rust,zorder=5)
    bx.set(title=f"{runs[index][1]}  ·  {runs[index][2]} products",xlabel="Radius / bohr",ylabel="Actual / predicted")
    return fig

explore(panel,index=widgets.IntSlider(min=0,max=14,value=6,description="Trial",continuous_update=False))
```

![Radius slider compares the peroxide trial displacement with the full Newton step and actual energy reduction.](../../figures/20-hessian-products-2.png)

## 7 · Worked failure · a converged wrong mode

Give the eigensolver the stiffest eigenvector from the dense audit. Use the dense action here to isolate the invariant-subspace effect from response noise. The residual is essentially zero in one product. The returned eigenvalue is the largest. Repeat with a small admixture of the soft vector to see why overlapping the target is essential.

```python
for mix in [0.,.001]:
    run = ritz(lambda v:A@v,U[:,-1]+mix*U[:,0],2)
    print("Soft admixture",mix,"Ritz estimate and residual",run[-1][:2])
assert abs(run[-1][0]-d[0])<1e-8
```

```text
Soft admixture 0.0 Ritz estimate and residual (np.float64(1.1827582235124345), np.float64(8.44217041395546e-16))
Soft admixture 0.001 Ritz estimate and residual (np.float64(0.030808433869621135), np.float64(2.363974815675965e-13))
```

## 8 · Scaling and sources

For dimension $m$ and $k$ products, the stored Krylov basis and action columns cost order $mk$. The small diagonalization costs order $k^3$ at the last iteration. Keeping only the conjugate-gradient recurrence requires a few arrays of length $m$. This audit deliberately uses a small system where all six modes can be checked. For large molecules even a dense complement $Q$ is expensive. Apply the projector as $v-R(R^Tv)$ using only the few orthonormal rigid columns $R$, and restrict iterates to the projected space.

- [Lanczos (1950)](https://doi.org/10.6028/jres.045.026) and [Steihaug (1983)](https://doi.org/10.1137/0720042) motivate the eigenvalue and trust-region algorithms.
- In [PySCF RHF Hessians](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/hessian/rhf.py) compare `gen_hop` with `hess_elec`. Locate the call to [coupled-perturbed Hartree–Fock](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/scf/cphf.py).
- [Wu et al. (2026)](https://doi.org/10.1021/acs.jctc.6c00554) investigate learned leftmost modes for transition-state searches. Ask how you would validate a proposed mode with one product.

---

[String methods and geodesic interpolation](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/transition-states/19-string-and-geodesics.md) · [Gaussian processes with energies and gradients](https://github.com/Dilawars9/molecular-optimization/blob/main/chapters/modern-methods/21-gaussian-processes.md)