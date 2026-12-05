# Formation of the pressure matrix

How the linear system $A\mathbf{x} = \mathbf{b}$ solved for pressure is built, one
pressure corrector at a time. The emphasis is on **$A$**: what each coefficient
is made of, which parts of the case decide it, what changes it between correctors
and between time steps, and what that means for the multigrid solve.

The specific worked application is **`pimpleFoam`**. The first time step is
treated separately, because that is where $A$ is assembled purely from the
contents of the `0/` directory.

Details, default values and code excerpts are taken from the OpenFOAM **v2406**
source tree. Log output and coefficient values are from a real run of the
`incompressible/pimpleFoam/RAS/TJunction` tutorial.

---

## 1. Introduction

### 1.1 What this document covers

| Section | Contents |
|---|---|
| **§2** | **From the governing equation to the assembled matrix — start here** |
| §3 | The three matrices in a `pimpleFoam` step, and which one is expensive |
| §4 | The same derivation in general index notation |
| §5 | What one coefficient contains, factor by factor |
| §6 | Boundary conditions in the code, and the `diag()` / `D()` trap |
| §7 | The first time step: assembly from the `0/` directory alone |
| §8 | Corrector by corrector: measured changes in $A$ and $\mathbf{b}$ |
| §9 | Later time steps, and what carries over |
| §10 | The condition number of $A$, measured over a real run |
| §11 | What GAMG sees, and which properties of $A$ set the iteration count |

**§2 is a self-contained narrative** — it starts from the momentum and continuity
equations, derives the pressure equation, discretizes it, and writes out the
resulting matrix in symbols for a six-cell mesh. Sections §3–§7 revisit the same
material in more depth and with the OpenFOAM implementation alongside; §8 onward
report measurements on real cases.

Notation matches `pressure_velocity_coupling.md`: $\mathbf{U}$ velocity, $p$
kinematic pressure, $V$ cell volume, $\Delta t$ time step, $\mathbf{S}_f$ face
area vector, $F_f$ face flux, $a_P$ and $a_N$ the momentum diagonal and
neighbour coefficients. Subscript $P$ is the cell, $N$ a neighbour, $f$ a face. A
superscript $0$ denotes a field at time zero.

---

## 2. Building the matrix, from the equation down

This section follows one pressure matrix from the governing equation to the
assembled coefficients. It uses a mesh small enough to write out in full, and
keeps everything symbolic — the aim is to see *which* case inputs reach *which*
entries, which numbers would only obscure.

### 2.1 The equation, and why pressure needs solving at all

Incompressible flow gives two equations: momentum, which advances velocity, and
continuity, which constrains it.

$$ \frac{\partial \mathbf{U}}{\partial t} + \nabla\cdot(\mathbf{U}\mathbf{U}) = -\nabla p + \nu\nabla^2\mathbf{U}, \qquad \nabla\cdot\mathbf{U} = 0 $$

There is **no equation for pressure**. Pressure appears in momentum only as a
gradient, and its job is to be whatever field makes the velocity divergence-free.
That is the whole difficulty, and the resolution is standard: solve momentum for a
velocity that ignores continuity, then find the pressure that corrects it.

Discretizing momentum over a cell $P$ and gathering terms leaves one algebraic
relation per cell,

$$ a_P\,\mathbf{U}_P = \underbrace{\sum_N a_N\,\mathbf{U}_N + \mathbf{b}^{U}}_{\mathbf{H}(\mathbf{U})} - V(\nabla p)_P \qquad\Longrightarrow\qquad \mathbf{U}_P = \frac{\mathbf{H}}{a_P} - \frac{1}{a_P}(\nabla p)_P $$

where $a_P$ is the diagonal of the momentum matrix. Substituting this velocity
into $\nabla\cdot\mathbf{U} = 0$ eliminates velocity and leaves an equation in
pressure alone:

$$ \boxed{\;\nabla\cdot\left(\frac{1}{a_P}\,\nabla p\right) \;=\; \nabla\cdot\left(\frac{\mathbf{H}(\mathbf{U})}{a_P}\right)\;} $$

This is a **Poisson equation** — elliptic, diffusion-like, with the diffusivity
being $1/a_P$ rather than a physical constant. Everything that follows is the
discretization of its left-hand side, because *that* is what becomes $A$.

In `pimpleFoam` the correspondence is literal:

```cpp
fvm::laplacian(rAtU(), p) == fvc::div(phiHbyA)
//   ^ becomes A                ^ becomes b
```

`fvm::` builds coefficients that multiply the unknown; `fvc::` evaluates known
fields into numbers. So the question "what is in $A$?" is exactly "what does
`fvm::laplacian(rAtU(), p)` assemble?", and $\mathbf{H}$ — which holds the actual
velocity values — is on the $\mathbf{b}$ side from the outset.

### 2.2 Discretizing the Laplacian

Integrate the left side over cell $P$ and apply Gauss's theorem, turning the
volume integral into a sum over the cell's faces:

$$ \int_V \nabla\cdot\left(\frac{1}{a_P}\nabla p\right) dV \;=\; \oint_S \frac{1}{a_P}\nabla p\cdot d\mathbf{S} \;\approx\; \sum_f \left(\frac{1}{a_P}\right)_f (\nabla p)_f\cdot\mathbf{S}_f $$

The face gradient of $p$ is approximated by the difference between the two cells
sharing the face, divided by the distance between their centres:

$$ (\nabla p)_f\cdot\mathbf{S}_f \;\approx\; \lvert\mathbf{S}_f\rvert\,\frac{p_N - p_P}{d_f} $$

Substituting, the discrete equation for cell $P$ becomes

$$ \sum_f \alpha_f\,(p_N - p_P) \;=\; b_P, \qquad \boxed{\;\alpha_f \;=\; \left(\frac{1}{a_P}\right)_f \frac{\lvert\mathbf{S}_f\rvert}{d_f}\;} $$

**One coefficient per face.** $\alpha_f$ is the entire content of the matrix:
expanding the sum,

$$ \Big(-\sum_f \alpha_f\Big)\,p_P \;+\; \sum_f \alpha_f\,p_N \;=\; b_P $$

which gives the assembly rule that generates every entry:

> Face $f$ joining cells $i$ and $j$ contributes $+\alpha_f$ to $A_{ij}$ and
> $A_{ji}$, and $-\alpha_f$ to both diagonals $A_{ii}$ and $A_{jj}$.

Three properties follow immediately, and they hold for any mesh:

- **The sparsity pattern is the mesh connectivity.** Only cells sharing a face are
  coupled, so $A$'s non-zero pattern is the cell adjacency graph — known before any
  solve, straight from the mesh file.
- **$A$ is symmetric.** $\alpha_f$ is a property of the face — its area, the
  distance across it, the interpolated $1/a_P$ — not of the direction of travel.
  OpenFOAM stores one triangle only.
- **Row sums vanish.** Each diagonal is *defined* as minus the sum of its own
  off-diagonals, so $A\mathbf{1} = \mathbf{0}$. Only pressure *differences* are
  determined, which is physically correct and numerically awkward — see §2.7.

### 2.3 What $\alpha_f$ is made of

$\alpha_f$ has three factors, from three different places in the case:

$$ \alpha_f = \underbrace{\left(\frac{1}{a_P}\right)_f}_{\text{momentum diagonal}} \times \underbrace{\lvert\mathbf{S}_f\rvert \times \frac{1}{d_f}}_{\text{pure geometry}} $$

The geometric part is fixed for the whole run on a static mesh. The momentum
diagonal is where everything else enters. Written out for cell $P$:

$$ a_P \;=\; \underbrace{\frac{V}{\Delta t}}_{\text{time step}} \;+\; \underbrace{\sum_f \nu_{\text{eff}}\frac{\lvert\mathbf{S}_f\rvert}{d_f}}_{\text{diffusion}} \;+\; \underbrace{\sum_f \max(-F_f,\,0)}_{\text{convection — the field}} $$

with $F_f = \mathbf{S}_f\cdot\mathbf{U}$ the volumetric flux through the face.
OpenFOAM works with $r_P \equiv V/a_P$, which it calls `rAU`, and interpolates it
to faces, so in practice

$$ \alpha_f \;=\; \tfrac12\big(r_P + r_N\big)\,\frac{\lvert\mathbf{S}_f\rvert}{d_f} $$

**This is the only route by which the velocity field reaches $A$.** It arrives as
the flux $F_f$, buried in the *denominator* of $\alpha_f$, as a scalar weight. No
row, column or entry of $A$ corresponds to a velocity.

Note what the flux is: $F_f = \mathbf{S}_f\cdot\mathbf{U}$ is the **face-normal
projection** of velocity. A velocity component parallel to a face transports
nothing through it and cannot affect that face's coefficient. So the matrix sees
$\mathbf{U}$ only through these projections, never as a vector — and on a mesh with
no faces oriented in some direction, that direction's velocity is invisible to
$A$ entirely.

### 2.4 The mesh

Take an arbitrary mesh of **five cells**, connected by five internal faces. The
cells need not be in a line, the faces need not be aligned with any axis, and the
cell shapes are left unspecified — all that matters is which cells share a face:

```
                    ┌───────┐
              f₁ ╱  │   2   │  ╲ f₂
               ╱    └───────┘    ╲
        ┌───────┐              ┌───────┐
        │   1   │              │   3   │
        └───────┘              └───────┘
            │ f₀                   │ f₃
        ┌───────┐              ┌───────┐
        │   0   │──────────────│   4   │
        └───────┘      f₄      └───────┘

    cells 0…4,  5 internal faces:
      f₀ : 0–1     f₁ : 1–2     f₂ : 2–3     f₃ : 3–4     f₄ : 0–4
```

Each face $f$ carries its own geometry, all kept symbolic:

| Symbol | Meaning |
|---|---|
| $\mathbf{S}_f$ | face area vector, $\lvert\mathbf{S}_f\rvert\,\mathbf{n}_f$ |
| $\mathbf{n}_f$ | **unit normal — orientation unknown** |
| $d_f$ | distance between the two cell centres |
| $V_P$ | volume of cell $P$ |

Five internal faces means five coefficients $\alpha_0 \dots \alpha_4$, each placed
by the rule of §2.2. Note that this connectivity is *not* a line — cell 0 touches
both cell 1 and cell 4 — so the matrix will not be tridiagonal. The pattern simply
mirrors the face list, whatever that list happens to be.

### 2.5 The initial field enters

Let the initial field be uniform, $\mathbf{U}^{0} = (U_x^{0},\,U_y^{0},\,U_z^{0})$,
with pressure $p^{0}$.

The flux through face $f$ is the **projection of the velocity onto that face's
normal**:

$$ F_f \;=\; \mathbf{S}_f\cdot\mathbf{U}^{0} \;=\; \lvert\mathbf{S}_f\rvert\,\big(\mathbf{n}_f\cdot\mathbf{U}^{0}\big) \;=\; \lvert\mathbf{S}_f\rvert\,\big(n_{f,x}U_x^{0} + n_{f,y}U_y^{0} + n_{f,z}U_z^{0}\big) $$

Because $\mathbf{n}_f$ is unknown, **all three velocity components appear**, each
weighted by how much that face faces in its direction. Two things follow:

- A component contributes to face $f$ in proportion to $n_{f,i}$. It disappears
  from that face only if the face is exactly parallel to it, $n_{f,i} = 0$ — and it
  disappears from $A$ altogether only if that holds on *every* face.
- $p^{0}$ appears nowhere. Pressure is the unknown being solved for, so it can
  never be one of its own coefficients.

So the general statement is that **$A$ sees the initial velocity only through the
scalar projections $\mathbf{n}_f\cdot\mathbf{U}^{0}$, never as a vector.** A
one-dimensional mesh with every $\mathbf{n}_f = (1,0,0)$ collapses this to
$F_f = \lvert\mathbf{S}_f\rvert U_x^{0}$ and makes $A$ look as though it depended
on $U_x^{0}$ alone — but that is the mesh speaking, not the method.

Summing over the faces of cell $P$, the momentum diagonal is

$$ a_P \;=\; \frac{V_P}{\Delta t} \;+\; \sum_{f \in P} \nu_{\text{eff}}\frac{\lvert\mathbf{S}_f\rvert}{d_f} \;+\; \sum_{f \in P} \max\!\big(-\lvert\mathbf{S}_f\rvert\,(\mathbf{n}_f\cdot\mathbf{U}^{0}),\;0\big) $$

The $\max(\cdot,0)$ is upwinding: only faces through which fluid *enters* cell $P$
add to its diagonal. Since the sign of $\mathbf{n}_f\cdot\mathbf{U}^{0}$ decides
that, the initial field determines not just the size of the convective
contribution but which faces contribute at all.

Writing $r_P = V_P/a_P$, each coefficient is then

$$ \alpha_f \;=\; \tfrac12\big(r_P + r_N\big)\,\frac{\lvert\mathbf{S}_f\rvert}{d_f} $$

### 2.6 The matrix

There is one $\alpha_f$ per internal face, so this mesh has five of them. Writing
$\alpha_0$ for the coefficient of face $f_0$, $\alpha_1$ for face $f_1$, and so on:

$$ \alpha_0 = \tfrac12(r_0{+}r_1)\frac{\lvert\mathbf{S}_{0}\rvert}{d_{0}}, \quad \alpha_1 = \tfrac12(r_1{+}r_2)\frac{\lvert\mathbf{S}_{1}\rvert}{d_{1}}, \quad \dots, \quad \alpha_4 = \tfrac12(r_0{+}r_4)\frac{\lvert\mathbf{S}_{4}\rvert}{d_{4}} $$

each using the $r_P$ of the two cells that face joins — $f_4$ joins cells 0 and 4,
hence $r_0$ and $r_4$. Applying the §2.2 rule to all five — $+\alpha_f$ off the
diagonal, $-\alpha_f$ on both of that face's cells' diagonals — and adding one
boundary term $\beta$ on the cell adjoining a fixed-pressure patch (taken here to
be cell 4):

$$
A \;=\;
\begin{pmatrix}
-(\alpha_0{+}\alpha_4) & \alpha_0 & 0 & 0 & \alpha_4 \\[3pt]
\alpha_0 & -(\alpha_0{+}\alpha_1) & \alpha_1 & 0 & 0 \\[3pt]
0 & \alpha_1 & -(\alpha_1{+}\alpha_2) & \alpha_2 & 0 \\[3pt]
0 & 0 & \alpha_2 & -(\alpha_2{+}\alpha_3) & \alpha_3 \\[3pt]
\alpha_4 & 0 & 0 & \alpha_3 & -(\alpha_3{+}\alpha_4{+}\beta)
\end{pmatrix}
$$

Read the rows against the face list. Cell 0 has faces $f_0$ (to cell 1) and $f_4$
(to cell 4), so its diagonal is $-(\alpha_0+\alpha_4)$ and its only off-diagonals
sit in columns 1 and 4. Cell 2 has $f_1$ and $f_2$, giving
$-(\alpha_1+\alpha_2)$ and couplings to 1 and 3. **The matrix is nothing more than
a transcription of the face list** — no ordering, no bandedness, no structure
beyond what the mesh supplies.

Every row sums to zero except the last, which sums to $-\beta$. That single
exception is the entire contribution of the boundary conditions, and §2.7 explains
why the matrix would be singular without it.

Substituting §2.5 gives each coefficient in terms of case inputs:

$$ \alpha_f \;=\; \frac{\lvert\mathbf{S}_f\rvert}{d_f}\cdot\frac{1}{2}\left[ \frac{V_P}{\dfrac{V_P}{\Delta t} + \displaystyle\sum_{f\in P}\nu_{\text{eff}}\frac{\lvert\mathbf{S}_f\rvert}{d_f} + \displaystyle\sum_{f\in P}\max\!\big({-}\lvert\mathbf{S}_f\rvert(\mathbf{n}_f\cdot\mathbf{U}^{0}),0\big)} \;+\; \big(\text{same for } N\big) \right] $$

That expression is the whole story of the matrix. Reading it:

| In the expression | Comes from | Changes when |
|---|---|---|
| $\lvert\mathbf{S}_f\rvert$, $d_f$, $V_P$, $\mathbf{n}_f$ | the mesh | never, on a static mesh |
| $\Delta t$ | `controlDict` | every step, if `adjustTimeStep` |
| $\nu_{\text{eff}} = \nu + \nu_t$ | `constant/`, turbulence fields | as the flow develops |
| $\mathbf{n}_f\cdot\mathbf{U}^{0}$ | the initial field, `0/U` | as the flow develops |
| $\beta$, and which row holds it | pressure BC **type**, not value | never |

Three consequences worth carrying forward:

**The field sits in the denominator.** A faster initial flow makes every
coefficient *smaller*, and $A$ stays bounded as $\lvert\mathbf{U}^{0}\rvert$ grows
rather than diverging. Velocity weakens the pressure coupling; it does not
amplify it.

**Whether the field matters at all is set by the Courant number.** The convective
term competes against the time term, and their ratio is

$$ \frac{\lvert\mathbf{S}_f\rvert\,(\mathbf{n}_f\cdot\mathbf{U}^{0})}{V_P/\Delta t} \;\approx\; \frac{U^{0}\Delta t}{\Delta x} \;=\; \mathrm{Co} $$

At $\mathrm{Co}\ll1$ the time term dominates and $A$ is essentially a geometric
Laplacian scaled by $\Delta t$ — the initial field barely registers. At large
$\mathrm{Co}$, and at steady state where $V_P/\Delta t$ vanishes entirely, the
field determines $A$ almost completely. This is the same competition that governs
$r = (\mathrm{Co}+2d)/(1+\mathrm{Co}+2d)$ in
`pressure_velocity_coupling.md`, seen from the matrix side.

**A quiescent start is the special case.** If $\mathbf{U}^{0} = \mathbf{0}$ then
every $F_f = 0$ regardless of the face orientations, the convective term vanishes,
and $A$ reduces to a purely geometric, $\nu_{\text{eff}}$- and $\Delta t$-weighted
Laplacian containing no flow information whatsoever. This is worth knowing if a
first-step matrix is ever used to characterise a case: it describes the mesh,
$\nu_{\text{eff}}$ and $\Delta t$, and nothing about the flow that has yet to
develop.

### 2.7 Boundary conditions, and the one broken row

A boundary face has only one adjacent cell, so it cannot produce an off-diagonal —
there is no second cell to point at. Each boundary condition therefore resolves
into a diagonal contribution, a source contribution, or neither:

| Pressure BC | Contributes to $A$ | Effect |
|---|---|---|
| `zeroGradient` (walls, inlet) | nothing | row keeps zero sum |
| `fixedValue` (outlet) | $\beta$ on that cell's diagonal | row sum becomes $-\beta$ |

So in the matrix above, **exactly one row of six is altered by a boundary
condition**, and it is altered by the BC's *type*; the prescribed value goes to
$\mathbf{b}$. Rows 0–4 retain zero sums.

That matters because of the near-singularity of §2.2. With every patch
`zeroGradient`, $A\mathbf{1} = \mathbf{0}$ exactly: the constant vector is in the
null space, the matrix is singular, and pressure is determined only up to an
additive constant. OpenFOAM then pins one cell — `setReference` doubles a single
diagonal entry — to make the system solvable. A fixed-pressure patch does the job
physically instead, which is why the row carrying $\beta$ is the row that rescues
the matrix.

This near-singular, zero-row-sum structure is exactly why the pressure equation
needs multigrid rather than a simple smoother, and §11 returns to it.

### 2.8 What changes as the run proceeds

Nothing in the *structure* above changes. The pattern is the mesh; the symmetry is
the face-based definition of $\alpha_f$; the zero row sums are imposed by
construction; and the row carrying $\beta$ is set by BC type. What changes is the
*value* of each $\alpha_f$, through $\Delta t$, $\nu_{\text{eff}}$, and the fluxes
as the field develops.

The rest of this document quantifies that on real cases: §8 measures how much $A$
moves between correctors and between time steps, §10 tracks its condition number,
and §11 connects both to the GAMG iteration count.

---

## 3. The three linear systems in one PIMPLE step

A `pimpleFoam` time step solves three different kinds of system. They have very
different cost, and only one of them is usually worth tuning.

| System | Shape | Solver typically used | Symmetric |
|---|---|---|---|
| Momentum, $\mathbf{U}$ | 3 scalar systems sharing one matrix | `smoothSolver` | no |
| **Pressure, $p$** | **one scalar system** | **`GAMG`** | **yes** |
| Turbulence, $k$, $\varepsilon$ | one scalar system each | `smoothSolver` | no |

The momentum matrix is asymmetric because convection is directional: an upwind
face contributes to the owner and the neighbour by different amounts. The
pressure matrix has no convective term at all — it is a pure diffusion operator —
so the coefficient linking $P$ to $N$ equals the one linking $N$ to $P$, and only
one triangle is stored.

**Why pressure dominates cost.** The momentum system is diagonally dominant and
easy: the time term $V/\Delta t$ sits on the diagonal and the off-diagonals are
comparatively small, so a few sweeps of a smoother converge it. The measured
ratio of off-diagonal to diagonal weight for the momentum matrix in the TJunction
run is $\approx 0.0075$ — overwhelmingly diagonal. The pressure matrix has **no
time term at all**; its diagonal is only the negated sum of its own
off-diagonals, so the same measured ratio is $\approx 0.993$. That is an
elliptic, globally coupled, nearly singular operator — precisely the case where a
single-level smoother stalls and multigrid is needed.

From the instrumented run (§8 describes the instrumentation):

```
  [UEqn] outer=1 minD=7.66857e-05 maxD=7.72693e-05 sumMagUpper=0.0022512 r=0.00754382
  [pEqn] outer=1 inner=1 nRows=3875 symmetric=1 minD=-2.33646e-05 maxD=-1.32615e-05 sumMagUpper=0.0668334 ratio=0.99258
```

Note in passing that the pressure diagonal is **negative**. OpenFOAM assembles
`fvm::laplacian` with positive off-diagonals and a negated diagonal sum
(`negSumDiag()`, §5.2), so the whole system is the negative of the
positive-definite convention used in most textbooks. Multiplying a row by $-1$
changes nothing about the solve.

---

## 4. From the pressure equation to a matrix row

### 4.1 The equation being discretized

The derivation of the pressure equation itself is in
`pressure_velocity_coupling.md`; only the result is needed here. The momentum
equation is written per cell as

$$ a_P\,\mathbf{U}_P = \mathbf{H}(\mathbf{U}) - V(\nabla p)_P, \qquad \mathbf{U}_P = \frac{\mathbf{H}}{a_P} - \frac{1}{a_P}(\nabla p)_P $$

and substituting a Rhie–Chow face interpolation of this into $\sum_f \mathbf{S}_f\cdot\mathbf{U}_f = 0$ gives

$$ \underbrace{\nabla\cdot\left(\frac{1}{a_P}\nabla p\right)}_{\text{becomes } A\mathbf{x}} = \underbrace{\nabla\cdot\left(\frac{\mathbf{H}(\mathbf{U})}{a_P}\right)}_{\text{becomes } \mathbf{b}} $$

In `pEqn.H` this is one line:

```cpp
fvScalarMatrix pEqn
(
    fvm::laplacian(rAtU(), p) == fvc::div(phiHbyA)
);
```

The split is exactly the `fvm::` / `fvc::` distinction. **`fvm::`** (finite
volume *matrix*) makes coefficients that multiply the unknown — these become
$A$. **`fvc::`** (finite volume *calculus*) evaluates an expression from known
fields into a number per cell — this becomes $\mathbf{b}$. Reading any OpenFOAM
equation, `fvm::` terms are the matrix and `fvc::` terms are the source.

So the whole question "what is in $A$?" reduces to "what does
`fvm::laplacian(rAtU(), p)` assemble?", and the whole question "what is in
$\mathbf{b}$?" reduces to "what is `phiHbyA`?".

### 4.2 Integrating the Laplacian over a cell

Integrate the left side over cell $P$ and apply Gauss's theorem:

$$ \int_V \nabla\cdot\left(\frac{1}{a_P}\nabla p\right) dV = \oint_S \frac{1}{a_P}\nabla p \cdot d\mathbf{S} \approx \sum_f \left(\frac{1}{a_P}\right)_f \left(\nabla p\right)_f \cdot \mathbf{S}_f $$

The face-normal gradient on an orthogonal mesh is a two-point difference:

$$ (\nabla p)_f \cdot \mathbf{S}_f \approx |\mathbf{S}_f|\,\frac{p_N - p_P}{d_f} $$

where $d_f$ is the distance between the two cell centres. Substituting:

$$ \sum_f \underbrace{\left(\frac{1}{a_P}\right)_f \frac{|\mathbf{S}_f|}{d_f}}_{\textstyle \equiv\, \alpha_f} \left(p_N - p_P\right) \;=\; \mathbf{b}_P $$

### 4.3 The row

Expanding the sum gives one row of $A$ per cell:

$$ \Big(-\sum_f \alpha_f\Big) p_P + \sum_f \alpha_f\, p_N = \mathbf{b}_P $$

| Position | Value |
|---|---|
| Off-diagonal $A_{PN}$ | $\alpha_f = \left(\dfrac{1}{a_P}\right)_f \dfrac{|\mathbf{S}_f|}{d_f}$ |
| Diagonal $A_{PP}$ | $-\sum_f \alpha_f$ |

Two consequences follow immediately, and both matter in §11:

- **Symmetry.** $\alpha_f$ depends only on the face — its area, the distance
  across it, and the interpolated $1/a_P$ — not on which side you approach from.
  So $A_{PN} = A_{NP}$, and only one triangle needs storing.
- **Zero row sum.** The diagonal is *defined* as minus the sum of the
  off-diagonals, so every interior row sums to exactly zero. $A\mathbf{1} =
  \mathbf{0}$: the constant vector is in the null space. This is the
  near-singularity of §6.3, and it is structural, not a numerical accident.

### 4.4 What is stored

OpenFOAM keeps the matrix in `lduMatrix` form — three arrays, no column indices:

| Array | Length | Contents |
|---|---|---|
| `diag()` | $n_{\text{cells}}$ | one entry per row |
| `upper()` | $n_{\text{internal faces}}$ | one coefficient per face |
| `lower()` | $n_{\text{internal faces}}$ | **not allocated** when symmetric |
| `lduAddr().lowerAddr()` | $n_{\text{faces}}$ | owner cell of each face |
| `lduAddr().upperAddr()` | $n_{\text{faces}}$ | neighbour cell of each face |

The addressing arrays *are* the mesh's `owner`/`neighbour` lists. The sparsity
pattern of $A$ is therefore the mesh connectivity graph, available before any
solve, straight from `constant/polyMesh`.

For the TJunction case: `nRows=3875`, one coefficient per internal face, and
`symmetric=1` on every assembly.

> **A trap when reading the coefficients out.** For a symmetric matrix, the
> non-const `lduMatrix::lower()` does not fail — it **allocates a copy of
> `upper()`** and returns it. Code that calls it to "get the lower triangle"
> silently doubles the memory and fabricates a triangle that was never
> assembled. Gate on `symmetric()` and read `upper()` only.

---

## 5. What one coefficient contains

$\alpha_f$ has three factors, and they come from three different places in the
case. This is the heart of the matter: it says exactly which inputs move $A$.

$$ \alpha_f = \underbrace{\left(\frac{1}{a_P}\right)_f}_{\text{momentum diagonal}} \times \underbrace{|\mathbf{S}_f|}_{\text{mesh}} \times \underbrace{\frac{1}{d_f}}_{\text{mesh}} $$

### 5.1 The two geometric factors

$|\mathbf{S}_f|/d_f$ is `mesh.magSf()*mesh.deltaCoeffs()` — pure geometry, fixed
for the entire run on a static mesh, computed once and cached. It is large for
big faces between close cell centres (thin, flat cells) and small for small faces
between distant centres.

This is where **mesh quality enters $A$ directly**:

| Mesh property | Effect on $\alpha_f$ |
|---|---|
| Cell size | Uniform refinement scales all $\alpha_f$ together — a benign rescaling |
| Aspect ratio | Thin cells give large $\alpha_f$ across the thin direction and small along it — **anisotropy**, which is what actually hurts |
| Grading | Neighbouring rows get systematically different magnitudes |
| Non-orthogonality | The two-point formula is no longer exact; see §5.3 |

Note that uniform refinement and high aspect ratio are *not* equivalent in their
effect. Scaling every coefficient by a constant leaves the conditioning of $A$
essentially unchanged; making the coefficients differ strongly *by direction*
within a row is what produces the slowly converging modes that multigrid has to
work to remove.

### 5.2 The momentum-diagonal factor

$(1/a_P)_f$ is `rAtU` interpolated to the face, and it is the one factor carrying
any information from the flow. From §4.4 of `pressure_velocity_coupling.md`:

$$ a_P = \frac{V}{\Delta t} + \sum_N a_N, \qquad a_N = \nu_{\text{eff}}\frac{|\mathbf{S}_f|}{d_f} + \max(-F_f, 0) $$

So $(1/a_P)_f$ depends on the time step, the effective viscosity — including
$\nu_t$ from the turbulence model — and the fluxes. Because the momentum matrix
is strongly diagonally dominant in a transient run, $a_P \approx V/\Delta t$ and
therefore

$$ \alpha_f \;\approx\; \frac{\Delta t}{V_f}\,\frac{|\mathbf{S}_f|}{d_f} $$

which explains the measured behaviour in §8: **$A$ moves only slightly between
correctors**, because $a_P$ is dominated by a term that does not change within a
time step at all. It also means $A$ scales with $\Delta t$, and that relaxation
of the momentum equation feeds straight into $A$ — `relax()` divides the momentum
diagonal by $\alpha_U$ (`D /= alpha`), which divides $\alpha_f$ by the same
factor.

The assembly itself is two lines of `gaussLaplacianScheme.C`:

```cpp
fvm.upper() = deltaCoeffs.primitiveField()*gammaMagSf.primitiveField();
fvm.negSumDiag();
```

`upper()` is the product of the geometric and diffusivity factors; `negSumDiag()`
sets each diagonal to minus the sum of that row's off-diagonals — the zero row sum
of §4.3, imposed literally by construction.

### 5.3 Non-orthogonality does not enter $A$

On a non-orthogonal mesh the two-point difference is not the full face gradient:
the vector between cell centres is not parallel to the face normal. OpenFOAM
splits the gradient into an **orthogonal part**, kept implicitly, and a
**correction**, which with `corrected` (the TJunction setting) is computed from
the current field and moved to the source:

```cpp
fvm.source() -= mesh.V()*fvc::div(tfaceFluxCorrection())().primitiveField();
```

**So $A$ stays the orthogonal two-point operator regardless of mesh skewness, and
the non-orthogonal part lands in $\mathbf{b}$.** Two consequences:

- The matrix handed to GAMG is always the clean, symmetric, M-matrix-like
  operator. Non-orthogonality does not degrade its conditioning.
- Because the correction is explicit, it needs iteration to converge — that is
  what `nNonOrthogonalCorrectors` is for. Each extra pass re-evaluates the
  correction with the newest $p$ and re-solves **the same $A$ with a new
  $\mathbf{b}$**.

---

## 6. Boundary conditions

### 6.1 Where they go

A boundary face has only one adjacent cell, so its contribution cannot be an
off-diagonal — there is no second cell to point at. Every boundary condition
therefore resolves into some mix of:

- a **diagonal** contribution, held in `internalCoeffs()`, and
- a **source** contribution, held in `boundaryCoeffs()`.

Which mix depends on the patch type, and for the pressure Laplacian it is set by
`gradientInternalCoeffs()` / `gradientBoundaryCoeffs()` on the patch field. The
two basic cases, from the v2406 source:

| Patch type | `gradientInternalCoeffs()` | `gradientBoundaryCoeffs()` | Effect on $A$ |
|---|---|---|---|
| `fixedValue` | $-\Delta_f$ | $\Delta_f\, p_b$ | **adds to the diagonal** |
| `zeroGradient` | $0$ | $0$ | **nothing** |

where $\Delta_f$ is `patch().deltaCoeffs()`, the reciprocal wall distance. In
code, `fixedValueFvPatchField`:

```cpp
gradientInternalCoeffs() { return -pTraits<Type>::one*this->patch().deltaCoeffs(); }
gradientBoundaryCoeffs() { return this->patch().deltaCoeffs()*(*this); }
```

and `zeroGradientFvPatchField` returns zero for both.

This is the mechanism behind a rule of thumb worth stating explicitly: **a
fixed-pressure patch stiffens $A$; a zero-gradient patch leaves it alone.** A
case whose pressure is `zeroGradient` on every single patch has a matrix with
zero row sums everywhere — the singular case of §6.3.

For a velocity BC, the relevant pair is `valueInternalCoeffs` /
`valueBoundaryCoeffs` instead, and `fixedValue` returns `0` for the internal
coefficient and the patch value for the boundary one: a Dirichlet velocity
contributes *entirely* to the momentum source, nothing to its diagonal.

### 6.2 `diag()` is not the diagonal

Because boundary contributions live in `internalCoeffs()` until the solve folds
them in, **`pEqn.diag()` returns only the interior Laplacian diagonal, with no
boundary-condition information at all.** Reading it directly and calling the
result "the matrix" yields a pure geometric Laplacian: row sums identically zero
on every row, and no trace of which patches fix pressure.

The public accessor that does the right thing is `fvMatrix::D()`, which copies
`diag()` and adds the boundary contribution:

```cpp
tAphi.ref().primitiveFieldRef() = D()/psi_.mesh().V();   // fvMatrix::A()
```

`D()` is const, returns a fresh field, and does not mutate the matrix. (The
underlying `addBoundaryDiag()` is protected, so it cannot be called from outside;
`D()` is the sanctioned route.) Every diagonal number quoted in this document
comes from `D()`.

This distinction is easy to get wrong in exactly one direction — silently, with
plausible-looking output — so it is worth checking whenever matrix coefficients
are extracted for analysis: if the row sums of your extracted matrix are zero on
*every* row including those against fixed-pressure patches, the boundary
information was dropped.

### 6.3 The singular case and `setReference`

If no patch fixes a pressure value, then by §4.3 and §6.1 every row of $A$ sums
to zero, and $A\mathbf{1} = \mathbf{0}$. The physics is real: for incompressible
flow only $\nabla p$ appears in the momentum equation, so the absolute level of
$p$ is undetermined. The matrix is singular and the solution is a one-parameter
family.

OpenFOAM detects this with `needReference()` and patches it in `setReference`:

```cpp
if ((forceReference || psi_.needReference()) && celli >= 0)
{
    source()[celli] += diag()[celli]*value;
    diag()[celli] += diag()[celli];
}
```

The chosen cell's diagonal is **doubled** and its source adjusted to hold the
value. This is a rank-one modification to one row out of thousands. It removes
the null space and makes the system uniquely solvable.

Two practical points. First, the entries are `pRefCell` and `pRefValue` in the
`PIMPLE` dictionary — for TJunction, cell 0 and value 0. Second, this matters for
the multigrid solve: the near-null constant mode is what makes a simple smoother
converge slowly on the pressure equation, and pinning one cell does not change
the *conditioning* of the rest of the operator, only its formal invertibility.

---

## 7. The first time step

This is the case where $A$ is determined entirely by what is written in the case
directory, with no history to draw on. Everything below follows from §5: $A$
needs the mesh, $\nu_{\text{eff}}$, $\Delta t$ and the fluxes, and on the first
step each of those comes from a file.

### 7.1 The chain from the `0/` directory

| Ingredient of $\alpha_f$ | On the first step it comes from |
|---|---|
| $\lvert\mathbf{S}_f\rvert$, $1/d_f$ | `constant/polyMesh` — the mesh as generated |
| $V/\Delta t$ in $a_P$ | `system/controlDict`: `deltaT`, or `maxCo` if `adjustTimeStep` |
| $\nu$ in $a_N$ | `constant/transportProperties` |
| $\nu_t$ in $a_N$ | `0/k`, `0/epsilon`, `0/nut` through the turbulence model |
| $F_f$ in $a_N$ | `0/U` — interpolated to faces to initialise `phi` |
| Diagonal additions | pressure BC types in `0/p` (§6.1) |

So the matrix of the very first pressure solve is a function of the initial
field, and `0/U` enters it twice: through the convective part of $a_N$, and
through `phi` in `createFields.H`. In both cases it enters as the *face-normal
projection* $\mathbf{S}_f\cdot\mathbf{U}$, never as the velocity vector itself, and
only through the scalar weight $1/a_P$ — §2.5 works this through symbolically.

**The important special case is a quiescent start.** With `internalField uniform
(0 0 0)`, every flux is zero, so $\max(-F_f, 0) = 0$ and the convective part of
$a_N$ vanishes entirely. The momentum diagonal reduces to

$$ a_P = \frac{V}{\Delta t} + \sum_N \nu_{\text{eff}}\frac{|\mathbf{S}_f|}{d_f} $$

and $A$ is a purely geometric, viscosity-and-timestep-weighted Laplacian. It
contains **no flow information whatsoever**, because there is no flow yet. This is
the cleanest, best-conditioned matrix the case will ever present, and it is worth
being aware of if a first-step matrix is ever used to characterise a case: it
reflects the mesh, $\nu_{\text{eff}}$ and $\Delta t$, and nothing about the
converged flow. That the TJunction matrix measured at this step is nearly uniform
— `minD=-2.33646e-05`, `maxD=-1.32615e-05`, a spread of under 2× across 3875
cells — is a direct consequence.

The narrow diagonal spread also shows the mesh is close to uniform. A graded or
high-aspect-ratio mesh would show a much wider range at this same step, from the
geometry alone.

### 7.2 What the first step looks like in the log

Verbatim, from the instrumented TJunction run:

```
Courant Number mean: 0 max: 0
deltaT = 0.00120482
Time = 0.00120482

PIMPLE: iteration 1
smoothSolver:  Solving for Ux, Initial residual = 1, Final residual = 9.59369e-06, No Iterations 1
smoothSolver:  Solving for Uy, Initial residual = 1, Final residual = 9.59369e-06, No Iterations 1
smoothSolver:  Solving for Uz, Initial residual = 0, Final residual = 0, No Iterations 0
GAMG:  Solving for p, Initial residual = 1, Final residual = 0.00319674, No Iterations 2
time step continuity errors : sum local = 5.19453e-05, global = -1.21838e-05, cumulative = -1.21838e-05
GAMG:  Solving for p, Initial residual = 0.00402153, Final residual = 9.8974e-07, No Iterations 9
```

Four things in this excerpt are specific to the first step:

- **`Courant Number mean: 0 max: 0`.** Computed from `phi`, which is zero. With
  `adjustTimeStep`, $\Delta t$ cannot be chosen from the flow, so the first step
  uses the `deltaT` entry — the Courant control only takes effect from step two.
- **`Initial residual = 1` for every field.** The residual is normalised by a
  factor built from the current field; a uniform-zero field makes the
  normalisation degenerate and the reported value saturates at 1. It signals
  "no information", not "maximally wrong", and there is nothing to read into it.
  Contrast step two in §9, which starts at 0.2498.
- **`Uz` solved in 0 iterations.** The geometry and driving source act in $x$–$y$
  only, so the $z$ row of the momentum system has an exactly zero source. The
  same $A$ is used for all three components; only $\mathbf{b}$ differs.
- **The second pressure solve takes more iterations than the first (9 vs 2).**
  This is the `p`/`pFinal` distinction, not a change in $A$. The TJunction
  `fvSolution` sets `relTol 0.01` for `p` and `relTol 0` for `pFinal`, so the
  final solve of each outer iteration is required to converge to the absolute
  tolerance while earlier ones may stop early. §8 confirms $A$ is bit-identical
  across these two solves.

### 7.3 `ddtCorr` on the first step

`pEqn.H` adds a correction to `phiHbyA`:

```cpp
if (pimple.ddtCorr())
{
    phiHbyA += MRF.zeroFilter(fvc::interpolate(rAU)*fvc::ddtCorr(U, phi, Uf));
}
```

`fvcDdtPhiCorr` builds this from the *old-time* difference between the stored
flux and an interpolation of the stored velocity:

```cpp
fluxFieldType phiCorr(phi.oldTime() - fvc::dotInterpolate(mesh().Sf(), U.oldTime()));
```

On the first step both are built from the same uniform `0/U`, so `phiCorr` is
zero (identically so for a quiescent start) and the term contributes nothing.
It affects $\mathbf{b}$ only in any case, never $A$.

The scaling coefficient is worth noting for a different reason. `ddtPhiCoeff_`
defaults to `-1`, which selects a **flux-dependent** branch rather than a
constant:

```cpp
ddtCouplingCoeff -= min(mag(phiCorr)/(mag(phi) + SMALL), scalar(1));
```

and the coefficient is additionally forced to zero on any patch where the
velocity `fixesValue()`. So the correction is self-limiting where the flux is
small or the boundary is Dirichlet.

---

## 8. Corrector by corrector

### 8.1 The loop structure

`pimpleFoam` nests three loops. Only the innermost assembles a pressure matrix:

```
for each time step:
    for outer = 1 .. nOuterCorrectors:          # pimple.loop()
        assemble UEqn with the latest phi       # A_U rebuilt here
        relax, solve momentum predictor
        for inner = 1 .. nCorrectors:           # pimple.correct()
            rAU  = 1/UEqn.A();  HbyA = rAU*UEqn.H()
            for nonorth = 0 .. nNonOrthogonalCorrectors:
                assemble pEqn                   # A_p assembled here
                solve
            phi = phiHbyA - pEqn.flux()
            U   = HbyA - rAtU*grad(p)
        solve turbulence
```

For TJunction as configured: `nOuterCorrectors 3`, `nCorrectors 2`,
`nNonOrthogonalCorrectors 0` — so six pressure assemblies and six solves per time
step.

Two facts about this nesting decide everything in §8.2. **`UEqn` is assembled in
the outer loop only**, so `rAU` — and hence $\alpha_f$, and hence $A$ — is fixed
for the whole inner loop. And **`HbyA` is recomputed every inner iteration** from
the latest `U`, so $\mathbf{b}$ changes every time.

### 8.2 Measured: $A$ versus $\mathbf{b}$

To separate the two, the assembled `pEqn` was instrumented directly, immediately
after construction and before `solve()`, recording $L_1$ sums of `D()`,
`upper()` and `source()`, and the $L_1$ change in `upper()` and `source()` since
the previous assembly. First time step, verbatim:

```
  [pEqn] outer=1 inner=1 sumD=0.0673330244329 sumUpper=0.033416690729 sumMagB=7.81480107573e-06
GAMG:  Solving for p, Initial residual = 1, Final residual = 0.00319674108234, No Iterations 2
  [pEqn] outer=1 inner=2 sumD=0.0673330244329 sumUpper=0.033416690729 sumMagB=1.02782488635e-07
         change since previous assembly:  |dA|_1=0   |db|_1=7.91758356421e-06
GAMG:  Solving for p, Initial residual = 0.00402153021413, Final residual = 9.89740241374e-07, No Iterations 9
  [pEqn] outer=2 inner=1 sumD=0.0671867453391 sumUpper=0.0333458759757 sumMagB=1.43378048579e-06
         change since previous assembly:  |dA|_1=7.08147891454e-05   |db|_1=1.43406683786e-06
GAMG:  Solving for p, Initial residual = 0.000257344839469, Final residual = 1.44329263962e-06, No Iterations 4
  [pEqn] outer=2 inner=2 sumD=0.0671867453391 sumUpper=0.0333458759757 sumMagB=1.43271137183e-06
         change since previous assembly:  |dA|_1=0   |db|_1=4.09363690065e-09
GAMG:  Solving for p, Initial residual = 2.1411083209e-06, Final residual = 6.90284318532e-07, No Iterations 1
```

Reading it:

| Transition | $\lvert\Delta A\rvert_1$ | Cause |
|---|---|---|
| inner 1 → inner 2, same outer | **exactly 0** | `rAU` not recomputed; same matrix, new source |
| outer 1 → outer 2 | $7.08\times10^{-5}$ on $\sum\lvert A_{PN}\rvert \approx 3.3\times10^{-2}$, i.e. **0.2%** | `UEqn` rebuilt with updated `phi`, so `rAU` shifts slightly |

**Within an outer iteration the solver re-solves a bit-identical matrix with a
different right-hand side.** Across outer iterations $A$ shifts by a fraction of
a percent. This is the single most useful structural fact about the pressure
system in a transient incompressible run, and §11 draws the consequences.

### 8.3 Why iteration counts still vary

The same excerpt shows GAMG taking 2, 9, 4 and 1 iterations on a matrix that is
identical or nearly so. So **$A$ alone does not determine the iteration count.**
The other two inputs are:

- **The convergence criterion.** `p` uses `relTol 0.01`, `pFinal` uses
  `relTol 0`. The 9-iteration solve is the final inner pass of outer iteration 1,
  which must reach the absolute tolerance.
- **The initial guess and the size of $\mathbf{b}$.** Each solve starts from the
  previous $p$. As the outer loop converges, the correction being solved for
  shrinks — `sumMagB` falls from $7.8\times10^{-6}$ to $1.4\times10^{-6}$, and
  the reported initial residual from 1 to $2\times10^{-6}$ — so fewer iterations
  are needed to reduce it by the required factor.

The distinction worth holding onto: **$A$ sets the convergence *rate* — how much
the residual drops per multigrid cycle. $\mathbf{b}$ and the initial guess set
how far it has to drop.** Both enter the iteration count, and only the first is a
property of the matrix.

---

## 9. Later time steps

### 9.1 What changes

At the start of step $n+1$: `phi` and `U` now hold converged values from step
$n$, `k` and `epsilon` have been updated so $\nu_t$ has changed, and with
`adjustTimeStep` the Courant number is now nonzero so $\Delta t$ is recomputed.
All three feed $a_P$, so $A$ changes — but only through $a_P$. The geometric
factor $|\mathbf{S}_f|/d_f$ is identical for the whole run on a static mesh.

The `deltaT` growth is damped, which limits how fast $A$ can move between steps:

```cpp
scalar deltaTFact = min(min(maxDeltaTFact, 1.0 + 0.1*maxDeltaTFact), 1.2);
```

At most 20% growth per step, though it may shrink immediately. In the TJunction
run $\Delta t$ goes 0.00120482 → 0.00145287, a 1.2× step exactly at the cap.

### 9.2 Measured: how much $A$ changes across a time step

§8.2 compared each assembly against the *previous* one, which conflates three
different boundaries. To isolate the time-step change, the instrumentation was
extended to key each assembly by its `(outer, inner)` stage and compare it
against **the same stage of the previous time step**:

| Time step | $\Delta t$ | $\lvert\Delta A\rvert_1 / \sum\lvert A_{PN}\rvert$ vs same stage of previous step |
|---|---|---|
| 1 → 2 | 0.001453 | **15.3%** |
| 2 → 3 | 0.001738 | 17.6% |
| 3 → 4 | 0.002078 | 17.0% |
| 4 → 5 | 0.002461 | 15.2% |
| 5 → 6 | 0.002938 | 15.0% |
| 6 → 7 | 0.003525 | 14.3% |
| 7 → 8 | 0.004230 | 13.0% |

So the answer is **yes, and by two orders of magnitude more than between
correctors**. Putting the three scales side by side:

| Boundary | Relative change in $A$ |
|---|---|
| Between inner correctors | **0** (bit-identical) |
| Between outer correctors | $\approx 0.2\%$ |
| **Between time steps** | **13–18%** |

The dominant cause here is $\Delta t$, not the flow. With `adjustTimeStep` the
step is growing at the 1.2× cap on every one of these steps, and
$\alpha_f \approx (\Delta t / V_f)\,\lvert\mathbf{S}_f\rvert/d_f$ from §5.2, so a
20% rise in $\Delta t$ produces roughly a 15% rise in the coefficients almost by
itself. A run at fixed `deltaT` would show a much smaller cross-step change,
driven only by $\nu_t$ and the fluxes.

This is worth separating from §11.2's point about cost. A 15% change in $A$'s
*values* is large, but it does not trigger a rebuild of the coarse-level
hierarchy, because that hierarchy is keyed to geometry alone. The values are
re-summed onto the existing clusters cheaply.

### 9.3 Step two, for contrast

```
Time = 0.00265769

PIMPLE: iteration 1
smoothSolver:  Solving for Ux, Initial residual = 0.2498, Final residual = 0.000107536, No Iterations 1
smoothSolver:  Solving for Uy, Initial residual = 0.399281, Final residual = 0.000177143, No Iterations 1
smoothSolver:  Solving for Uz, Initial residual = 0.742143, Final residual = 0.000223172, No Iterations 1
GAMG:  Solving for p, Initial residual = 0.00179647, Final residual = 1.12502e-05, No Iterations 2
```

Against §7.2: the initial residuals are now meaningful numbers rather than 1,
`Uz` now has a nonzero source because the flow has become three-dimensional, and
the first pressure solve starts from $1.8\times10^{-3}$ rather than 1 because the
previous step's pressure field is a good initial guess.

That last point is the general pattern. **In a converged transient run the
pressure solve is cheap not because $A$ is easy but because the initial guess is
excellent.** The first step has no such guess, which is why it is the most
expensive pressure solve in a well-behaved run and why its iteration count is a
poor predictor of steady-state cost.

### 9.4 Summary of what changes when

| Quantity | Within inner loop | Across outer loop | Across time step | Across run |
|---|---|---|---|---|
| Sparsity pattern of $A$ | fixed | fixed | fixed | fixed (static mesh) |
| $\lvert\mathbf{S}_f\rvert / d_f$ | fixed | fixed | fixed | fixed (static mesh) |
| $(1/a_P)_f$, so $A$'s values | **fixed** | small change | changes | changes |
| $\mathbf{b}$ | **changes** | changes | changes | changes |
| Initial guess for $p$ | changes | changes | changes | improves |

On a moving or adapting mesh the top two rows stop being fixed, which is why
those cases are substantially more expensive: the coarse-level hierarchy of §11.2
must be rebuilt.

---

## 10. The condition number of $A$

§5 and §9 described $A$ through its coefficients. The coefficients are a proxy;
the quantity that actually governs how fast an iterative solver converges is the
**condition number** $\kappa(A) = |\lambda|_{\max} / |\lambda|_{\min}$. This
section measures it directly over a real run.

### 10.1 What is being measured, and the null space

$A$ is singular when no patch fixes a pressure value (§6.3): the constant vector
satisfies $A\mathbf{1} = \mathbf{0}$, so $\lambda = 0$ is in the spectrum and
$\kappa$ is formally infinite. That trivial mode is not what limits convergence —
it is removed by `setReference` and, in a multigrid solve, handled by the coarse
levels. The meaningful quantity is the condition number **on the subspace
orthogonal to the constant vector**, using the smallest *non-trivial*
eigenvalue.

So the measurement projects the constant mode out of every iterate and reports:

$$ \kappa_{\text{eff}} = \frac{|\lambda|_{\max}}{|\lambda|_{\min,\;\text{nontrivial}}} $$

**Method.** $|\lambda|_{\max}$ by power iteration on the deflated operator;
$|\lambda|_{\min}$ by inverse iteration with a conjugate-gradient inner solve.
Both use only the assembled `D()` and `upper()` (§4.4), applied as a symmetric
matrix–vector product.

> **On trusting these numbers.** An unreorthogonalised Lanczos method was tried
> first and **discarded**: validated against exact dense eigenvalues on the same
> matrix structure, it converged well for $|\lambda|_{\max}$ but badly
> underestimated the smallest non-trivial eigenvalue, giving a $\kappa$ too low
> by a factor of ~270 at $n=3875$. The power/inverse-iteration method reported
> here reproduces exact dense eigenvalues to four significant figures on the
> same structure at the same size ($n = 3875$: exact $\kappa = 6.0856\times10^6$
> vs estimated $6.0833\times10^6$, a ratio of 0.9996, with
> $\lvert\lambda\rvert_{\min}$ matching to 1.0000×). The lesson generalises: a
> Krylov method's extremal estimates
> converge at very different rates from the two ends of the spectrum, and the
> small end is the one that needs checking.

### 10.2 Measured over the run

TJunction, 3875 cells, `adjustTimeStep yes`. Eigenvalues are from the **first
assembly** of each time step (`outer=1, inner=1`); `GAMG its` lists the iteration
counts of all six pressure solves in that step:

| Step | $\Delta t$ | $\lvert\lambda\rvert_{\max}$ | $\lvert\lambda\rvert_{\min}$ | $\kappa_{\text{eff}}$ | GAMG its |
|---|---|---|---|---|---|
| 1 | 0.001205 | 3.769e-05 | 1.204e-08 | **3130** | 2,9,4,1,3,0 |
| 2 | 0.001453 | 4.446e-05 | 1.386e-08 | 3207 | 2,3,4,2,4,1 |
| 3 | 0.001738 | 5.258e-05 | 1.633e-08 | 3220 | 3,3,4,2,4,1 |
| 4 | 0.002078 | 6.201e-05 | 1.912e-08 | 3243 | 3,4,4,3,4,2 |
| 5 | 0.002461 | 7.230e-05 | 2.205e-08 | 3280 | 3,5,4,4,4,3 |
| 6 | 0.002938 | 8.470e-05 | 2.537e-08 | 3339 | 4,5,5,5,4,4 |
| 7 | 0.003525 | 9.935e-05 | 2.895e-08 | 3432 | 4,6,4,6,4,5 |
| 8 | 0.004230 | 1.161e-04 | 3.240e-08 | **3582** | 4,7,4,8,4,6 |

Within a time step $\kappa$ moves much less than it does between steps, as §8.2's
finding about $A$ implies — but the within-step drift is not zero, and it grows as
the run develops. Taking the first and last of the six assemblies in each step:

| Step | $\kappa$ first assembly | $\kappa$ last assembly | within-step drift |
|---|---|---|---|
| 1 | 3130 | 3134 | +0.1% |
| 4 | 3243 | 3275 | +1.0% |
| 8 | 3582 | 3708 | +3.5% |

At step 1 the six values are 3130, 3130, 3135, 3135, 3134, 3134 — flat, and
pairwise identical within each outer iteration exactly as §8.2's
$\lvert\Delta A\rvert_1 = 0$ requires. By step 8 the outer loop is making a
visible difference to the conditioning, because the flow is now developing enough
within a single step that updating `phi` materially changes $1/a_P$. The paired
structure survives throughout: the two inner correctors of an outer iteration
always give bit-identical $\kappa$.

### 10.3 The eigenvalues move a lot; $\kappa$ barely does

The striking result is the contrast between the individual eigenvalues and their
ratio:

| Quantity | Change over the 8 steps |
|---|---|
| $\Delta t$ | **3.51×** |
| $\lvert\lambda\rvert_{\max}$ | 3.08× |
| $\lvert\lambda\rvert_{\min}$ | 2.69× |
| $\kappa_{\text{eff}}$ | **1.14×** (+14%) |

Both eigenvalues grow by roughly the factor by which $\Delta t$ grows, so the
ratio largely cancels. This follows directly from §5.2: with
$\alpha_f \approx (\Delta t / V_f)\lvert\mathbf{S}_f\rvert/d_f$, increasing
$\Delta t$ multiplies *every* coefficient by nearly the same factor, and a
uniform rescaling $A \to cA$ leaves $\kappa$ exactly unchanged. Dividing out the
scaling makes this explicit — $\lvert\lambda\rvert_{\max}/\Delta t$ drifts only
from 0.0313 to 0.0274 across the whole run.

**So $\kappa$ is close to a property of the mesh, not of the flow state.** The
residual 14% drift is the part that is *not* a uniform rescaling: $\nu_t$ and the
fluxes vary from cell to cell, so $1/a_P$ develops spatial structure that the
initial quiescent field did not have. That is real, and it is in the direction of
worse conditioning, but it is a second-order effect next to the 3.5× change in
the coefficients themselves.

This is the quantitative form of a claim §5.1 made qualitatively: uniform scaling
of the coefficients is benign, and only *variation within a row* — anisotropy —
hurts. Here $\Delta t$ supplies the benign kind.

### 10.4 What this says about iteration count

The iteration counts in the §10.2 table do creep up: the worst solve of each step
goes 9 → 3 → 3 → 4 → 5 → 5 → 6 → 8 (ignoring step 1's 9, which is the
no-initial-guess artefact of §7.2). Over the same span $\kappa$ rose only 14%,
so **$\kappa$ alone does not explain the trend.** Two other things are moving:

- **$\Delta t$ is growing**, so each step advances the flow further and the
  physical change the pressure solve must resolve per step is larger. That
  enlarges $\mathbf{b}$ and worsens the initial guess — the §8.3 mechanism.
- **The flow is developing.** At step 1 the field is uniform; by step 8 there is
  genuine structure, so the correction being solved for is less smooth.

The honest summary is that $\kappa$ sets the convergence *rate* per multigrid
cycle and is nearly constant here, while the growth in iteration count comes
mostly from having more to correct. Both are needed to explain the counts, and
neither alone is sufficient — which is the §8.3 conclusion, now with the
matrix-side term quantified rather than inferred.

> **Caveat on generality.** These numbers are one small, near-uniform,
> 3875-cell 3D mesh over eight time steps of a starting transient. The
> mechanisms — uniform scaling cancels in $\kappa$; anisotropy does not — are
> general, but the magnitudes are not. A graded or high-aspect-ratio mesh would
> start from a much larger $\kappa$, and a case with strongly varying $\nu_t$
> would show more than 14% drift.

---

## 11. What GAMG sees

### 11.1 Why the pressure matrix needs multigrid

Collecting the properties established above, the matrix handed to GAMG is:
symmetric; sparse with the mesh connectivity pattern; off-diagonals all of one
sign with the diagonal their negated sum; row sums zero except where a
fixed-pressure patch or `setReference` intervenes; and no time term, so
off-diagonal weight nearly equals diagonal weight (measured ratio 0.993).

That last property is the reason for multigrid. A stationary smoother — Gauss-Seidel,
Jacobi — propagates information one cell per sweep, so the number of sweeps needed
to couple the whole domain scales with the cell count across it. The near-null
constant mode of §6.3 is precisely the mode such a smoother removes most slowly.
Multigrid attacks it by representing the same operator on progressively coarser
grids, where "across the domain" is a few cells.

### 11.2 The coarse hierarchy comes from geometry, not from $A$

This is worth stating carefully, because the name "algebraic multigrid" suggests
otherwise. With the default agglomerator — `faceAreaPair`, used in 35+ v2406
tutorials and by TJunction — the *grouping* of cells into coarse clusters is
computed from **face areas alone**:

```cpp
agglomerate
(
    nCellsInCoarsestLevel_,
    0,
    mag(cmptMultiply(fvmesh.Sf().primitiveField()/sqrt(fvmesh.magSf().primitiveField()),
                     vector(1, 1.01, 1.02))),
    true
);
```

No matrix coefficient appears. The weights are geometric, with the odd
`vector(1, 1.01, 1.02)` factor breaking ties between the coordinate directions so
that agglomeration does not pick an arbitrary direction on a perfectly uniform
mesh. (`algebraicPair`, which does use the matrix coefficients, exists and appears
commented out in a few tutorials.)

The coarse *matrices*, by contrast, are built by summing the fine coefficients of
$A$ over each cluster:

```cpp
coarseUpper[cFace] += fineUpper[fineFacei];
coarseDiag[-1 - cFace] += fineUpper[fineFacei] + fineLower[fineFacei];
```

So the split is: **the hierarchy's *structure* comes from the mesh, its *values*
come from $A$.** Two consequences follow, and they are the practical payoff of
this section:

- **The hierarchy can be cached and reused.** `cacheAgglomeration` defaults to
  `true`. Since the grouping depends only on geometry, it is built once for a
  static mesh and reused for every solve of the entire run. This is why changing
  $A$'s values between time steps costs nothing in setup — only the cheap
  re-summation of coefficients onto the existing clusters.
- **Mesh quality affects GAMG through two separate channels.** It sets how good
  the coarse grouping is *and* how well-conditioned $A$ is. A mesh with extreme
  aspect ratios produces both a poor agglomeration (clusters that do not respect
  the strong-coupling direction) and an anisotropic operator. Tuning
  `nCellsInCoarsestLevel` or the smoother addresses the symptom, not the cause.

### 11.3 Which properties of $A$ set the iteration count

Ordered by how much they matter, with the caveat that the ordering is judgement
informed by the mechanism, not a measured ranking:

1. **Anisotropy of the coefficients within a row.** Strongly graded or
   high-aspect-ratio meshes give $\alpha_f$ varying by orders of magnitude by
   direction. Smoothers damp error poorly along the weakly coupled direction, and
   a geometric agglomeration may group across it. This is the usual reason a
   pressure solve is slow.
2. **Cell count and domain diameter.** Multigrid is designed so iteration count
   is roughly independent of problem size — the reason to use it at all. In
   practice the count creeps up with size, and on a partitioned run the coarse
   levels communicate globally, so cost per iteration grows with rank count.
3. **The near-null constant mode.** Always present (§6.3). Handled by the coarse
   levels, and why a smoother alone is not enough.
4. **The $\Delta t$ and $\nu_{\text{eff}}$ scaling in $(1/a_P)_f$.** A uniform
   rescaling of $A$ does not change conditioning. What matters is *spatial
   variation* in $1/a_P$ — from a locally varying $\nu_t$, or a locally varying
   $V/\Delta t$ across a graded mesh.

And, explicitly, what does **not** enter $A$:

- **Non-orthogonality and skewness** — deferred to the source (§5.3). They make
  the *answer* harder to get right, and cost non-orthogonal correctors, but they
  do not make $A$ harder to solve.
- **Boundary condition *values*** — only the BC *types* touch the diagonal
  (§6.1); the numbers go to $\mathbf{b}$.
- **The velocity solution itself** — only through $(1/a_P)_f$, which in a
  transient run is dominated by $V/\Delta t$.

### 11.4 A practical consequence

Because $A$ is bit-identical across inner correctors and nearly identical across
outer ones (§8.2), while $\mathbf{b}$ and the initial guess change every time,
the pressure solve in a transient run is repeatedly solving the *same* system
from a progressively better starting point. That is why:

- **`cacheAgglomeration yes` is close to free** and should essentially never be
  turned off on a static mesh.
- **The loose/`Final` tolerance split pays off.** Intermediate solves need only
  reduce the residual enough for the next corrector to be meaningful; only the
  last one needs real convergence. The measured 2 / 9 iteration split in §7.2 is
  this working as intended.
- **A first-step matrix characterises the mesh and $\Delta t$, not the flow.**
  On a quiescent start, $A$ contains no flow information at all (§7.1), so its
  properties predict the *mesh's* contribution to solve difficulty and nothing
  about how hard the developed flow will be.
