# Pressure–velocity coupling: SIMPLE, PISO and PIMPLE

How the three pressure–velocity algorithms work, derived from the momentum and
continuity equations. The thread running through it is the term the algorithms
neglect, why the Courant number controls its size, and how that determines
`nCorrectors`, `nOuterCorrectors` and `maxCo`.

Details and default values are taken from the OpenFOAM **v2406** source tree.

---

## 1. Introduction

### 1.1 The problem

For incompressible flow there is no equation for pressure. Momentum gives
velocity, continuity constrains it, and the two are circular: pressure is needed
to compute a velocity that conserves mass, and velocity is needed to form the
pressure equation.

SIMPLE, PISO and PIMPLE are three arrangements of the same resolution — guess,
correct, repeat. They differ in *what* they hold fixed while correcting, and
therefore in what error they leave behind.

The whole subject reduces to one question: **the pressure equation is derived by
neglecting a term. How large is it, and how do you get rid of it?**

### 1.2 What this document covers

| Section | Contents |
|---|---|
| §2 | The governing equations and why convection is written in divergence form |
| §3 | Discretizing momentum: the matrix, and the flux linearisation |
| §4 | The pressure equation, and the checkerboard problem it must avoid |
| §5 | The neglected term |
| §6 | Why its size is governed by the Courant number |
| §7 | The three algorithms as pseudocode |
| §8 | Choosing `nCorrectors`, `nOuterCorrectors` and `maxCo` |
| §9 | Grid dependence |

Notation: $\mathbf{U}$ velocity, $p$ kinematic pressure, $\nu$ kinematic
viscosity, $V$ cell volume, $\Delta t$ time step, $\mathbf{S}_f$ face area
vector, $F_f$ face flux. Subscript $P$ is the cell under consideration, $N$ a
neighbour, $f$ a face.

---

## 2. Governing equations

Incompressible flow with kinematic pressure:

$$ \nabla\cdot\mathbf{U} = 0 $$

$$ \frac{\partial \mathbf{U}}{\partial t} + \nabla\cdot(\mathbf{U}\mathbf{U}) = -\nabla p + \nu\nabla^2\mathbf{U} $$

### 2.1 Why convection is in divergence form

The convective term has two equivalent forms. The **advective** form is
$(\mathbf{U}\cdot\nabla)\mathbf{U}$; the **divergence** form is
$\nabla\cdot(\mathbf{U}\mathbf{U})$. The product rule relates them:

$$ \nabla\cdot(\mathbf{U}\mathbf{U}) = \underbrace{(\nabla\cdot\mathbf{U})\,\mathbf{U}}_{=\,0\ \text{by continuity}} + (\mathbf{U}\cdot\nabla)\mathbf{U} $$

Note that $(\nabla\cdot\mathbf{U})\mathbf{U}$ is not the same object as
$(\mathbf{U}\cdot\nabla)\mathbf{U}$ — the first is a divergence times a vector,
the second a directional derivative. For incompressible flow the first vanishes
and the two forms coincide.

The finite-volume method uses the divergence form because Gauss's theorem turns
it directly into a sum of face fluxes:

$$ \int_V \nabla\cdot(\mathbf{U}\mathbf{U})\,dV = \oint_S \mathbf{U}\,(\mathbf{U}\cdot d\mathbf{S}) \approx \sum_f (\mathbf{S}_f\cdot\mathbf{U}_f)\,\mathbf{U}_f = \sum_f F_f\,\mathbf{U}_f $$

Whatever momentum leaves cell P through a face enters the neighbour through the
same face, so momentum is conserved exactly at the discrete level. The advective
form has no such face-flux structure and gives no such guarantee. This is why
OpenFOAM writes the term as `fvm::div(phi, U)`.

---

## 3. Discretizing momentum

### 3.1 Integrating over a cell

Integrate over the control volume, apply Gauss's theorem, and use implicit Euler
in time. Written exactly, every unknown is at the new time level $n+1$:

$$ V\,\frac{\mathbf{U}_P^{n+1}-\mathbf{U}_P^{n}}{\Delta t} + \sum_f \big(\mathbf{S}_f\cdot\mathbf{U}_f^{n+1}\big)\,\mathbf{U}_f^{n+1} - \sum_f \nu\,\frac{|\mathbf{S}_f|}{d_f}\left(\mathbf{U}_N^{n+1}-\mathbf{U}_P^{n+1}\right) = -V\,(\nabla p)_P $$

### 3.2 Linearising convection: freezing the flux

The convective term is a product of two unknowns — the face flux
$\mathbf{S}_f\cdot\mathbf{U}_f^{n+1}$ and the transported velocity
$\mathbf{U}_f^{n+1}$. It is quadratic in $\mathbf{U}$, so it cannot be written as
a matrix times the unknown, and no linear solver can handle it directly.

The remedy is a **Picard (fixed-point) linearisation**: replace one factor by its
latest known value and leave the other unknown.

$$ \big(\mathbf{S}_f\cdot\mathbf{U}_f^{n+1}\big)\,\mathbf{U}_f^{n+1} \;\approx\; \underbrace{F_f^{\,\text{old}}}_{\text{known}}\;\mathbf{U}_f^{n+1}, \qquad F_f = \mathbf{S}_f\cdot\mathbf{U}_f $$

The term is now linear. The known flux ends up inside the matrix coefficients, so
**the flux value decides the matrix**. In OpenFOAM $F_f$ is the surface field
`phi`; "old" means the previous time step, or in PIMPLE the previous outer
iteration.

The flux used is `phi` rather than a fresh interpolation of `U` to the faces,
because `phi` is what the pressure equation produces. It satisfies
$\sum_f F_f = 0$ in every cell, which is what allows the flux sum to drop out of
the diagonal in §3.4 and keeps momentum consistent with continuity.

The error introduced is the part discarded:

$$ \text{lag error} = \big(F_f^{\,n+1} - F_f^{\,\text{old}}\big)\,\mathbf{U}_f^{n+1} $$

For structures convected past a cell, $\partial U/\partial t \sim U\,\partial U/\partial x$, so the
relative change of face velocity over one step is roughly

$$ \frac{\Delta U}{U} \sim \frac{U\,\Delta t}{\Delta x}\cdot\frac{\delta U}{U} = \mathrm{Co}\cdot\frac{\delta U}{U} $$

with $\delta U$ the velocity variation across one cell. **The linearisation error
grows with the Courant number.** This is one of two independent reasons small Co
keeps a single pass accurate; §6 gives the other.

| Loop | Flux handling |
|---|---|
| PISO (`nOuterCorrectors 1`) | The momentum matrix is built once per step with the old `phi`. Correctors update `phi`, but the coefficients are never rebuilt, so the lag error remains |
| PIMPLE (`nOuterCorrectors > 1`) | Each outer iteration rebuilds the matrix with the latest `phi`. This is the Picard iteration converging: $F^{\text{old}} \to F^{n+1}$ and the lag error vanishes |

### 3.3 Choosing the face interpolation

The cell integral now needs face values $\mathbf{U}_f$, but OpenFOAM stores
values only at cell centres. Each face value must be expressed in terms of the
two adjacent cell values.

**Linear (central) interpolation** averages the two sides,
$\mathbf{U}_e = \tfrac12(\mathbf{U}_P + \mathbf{U}_E)$. It is second-order
accurate, but contributes $-F_e/2$ to the neighbour coefficient. Once convection
dominates diffusion — cell Péclet number above 2 — that coefficient goes
negative, the solution becomes unbounded, and oscillations appear.

**Upwind interpolation** takes the value from the upstream side:

$$ \mathbf{U}_e = \begin{cases} \mathbf{U}_P, & F_e > 0 \quad \text{(flow leaves P; goes to the diagonal)}\\ \mathbf{U}_E, & F_e < 0 \quad \text{(flow enters P; goes to the neighbour)} \end{cases} $$

It is first-order and adds numerical diffusion, but guarantees non-negative
neighbour coefficients and a diagonally dominant matrix. The derivation below
uses upwind for that reason: with all $a_N \ge 0$, the ratio in §6 is a clean
measure of neighbour coupling with no sign complications.

**Higher-order schemes do not change this.** OpenFOAM applies them by deferred
correction: the upwind part enters the matrix implicitly, and the higher-order
remainder is added explicitly to the source. So the coefficients stay upwind-like
and non-negative even with `Gauss linearUpwind grad(U)` selected, and the §6
argument still holds.

### 3.4 The matrix row

Collecting terms for a 1D uniform mesh with $U > 0$ and face area $A$:

| Face | Convective | Diffusive | Contribution |
|---|---|---|---|
| West (inflow) | $UA\,\mathbf{U}_W$ | $\nu A(\mathbf{U}_P-\mathbf{U}_W)/\Delta x$ | $a_W = UA + \nu A/\Delta x$ |
| East (outflow) | $UA\,\mathbf{U}_P$ (diagonal) | $\nu A(\mathbf{U}_E-\mathbf{U}_P)/\Delta x$ | $a_E = \nu A/\Delta x$ |
| Time | $V(\mathbf{U}_P^{n+1}-\mathbf{U}_P^{n})/\Delta t$ | — | $V/\Delta t$ on the diagonal; $\mathbf{U}_P^n$ into the source |

giving one row per cell:

$$ a_P\,\mathbf{U}_P = \sum_N a_N\,\mathbf{U}_N + \mathbf{b} - V\,(\nabla p)_P $$

$$ a_N = \nu\,\frac{|\mathbf{S}_f|}{d_f} + \max(-F_f,\,0), \qquad a_P = \underbrace{\frac{V}{\Delta t}}_{\text{time}} + \sum_N a_N, \qquad \mathbf{b} = \frac{V}{\Delta t}\,\mathbf{U}_P^{n} $$

The flux sum $\sum_f F_f$ vanishes by continuity and drops out of $a_P$.

**Note where $\Delta t$ ended up: only in $a_P$, the diagonal.** That is the whole
argument of this document in miniature.

### 3.5 Writing velocity in terms of pressure

Lump everything except the diagonal and the pressure gradient into $\mathbf{H}$:

$$ \mathbf{H}(\mathbf{U}) = \sum_N a_N\,\mathbf{U}_N + \mathbf{b}, \qquad \mathbf{U}_P = \frac{\mathbf{H}(\mathbf{U})}{a_P} - \frac{1}{a_P}(\nabla p)_P $$

| Derivation | OpenFOAM |
|---|---|
| $a_P/V$ | `UEqn.A()` |
| $1/a_P$ (per volume) | `rAU = 1.0/UEqn.A()` |
| $\mathbf{H}/a_P$ | `HbyA = rAU*UEqn.H()` |

---

## 4. The pressure equation

### 4.1 The checkerboard problem

Continuity requires face velocities: $\sum_f \mathbf{S}_f\cdot\mathbf{U}_f = 0$.
§3.5 gives velocity at cell centres, so a second interpolation to faces is
needed — and how it is done matters.

Interpolating the cell-centre expression directly means using the cell-centre
pressure gradient, which on a uniform 1D mesh is

$$ (\nabla p)_P \approx \frac{p_E - p_W}{2\,\Delta x} $$

This skips $p_P$ entirely and couples only every second cell. A zig-zag pressure
field — high, low, high, low — has zero gradient by this formula everywhere, so
continuity cannot see it. The pressure equation decouples into two independent
sub-grids and the solution oscillates. This is the **checkerboard problem** of
collocated grids.

### 4.2 The Rhie–Chow interpolation

The fix is to interpolate $\mathbf{H}/a_P$ and $1/a_P$ to the face as before, but
evaluate the pressure gradient **directly at the face** from the two cells
sharing it:

$$ \mathbf{U}_f = \left(\frac{\mathbf{H}}{a_P}\right)_f - \left(\frac{1}{a_P}\right)_f \frac{p_E - p_P}{\Delta x} $$

This compact stencil links every neighbouring pressure pair, so the checkerboard
mode is seen and damped. Substituting into continuity gives the pressure
equation:

$$ \nabla\cdot\left(\frac{1}{a_P}\,\nabla p\right) = \nabla\cdot\left(\frac{\mathbf{H}(\mathbf{U})}{a_P}\right) $$

This is a Poisson equation for pressure — elliptic, symmetric, and typically the
most expensive solve in the case.

| Piece | OpenFOAM |
|---|---|
| $(\mathbf{H}/a_P)_f$ | `phiHbyA = fvc::flux(HbyA)` |
| The equation | `fvm::laplacian(rAU, p) == fvc::div(phiHbyA)` |
| $(1/a_P)_f$ × face-normal pressure gradient | `pEqn.flux()`, using `snGrad(p)` on faces |
| Conservative flux | `phi = phiHbyA - pEqn.flux()` |
| Cell-centre velocity | `U = HbyA - rAU*fvc::grad(p)` |

Note that velocity is corrected with the **cell-centre** gradient while the flux
uses the **face** gradient. So `phi` and an interpolation of `U` to faces differ
slightly. `phi` is the one that satisfies continuity exactly, which is why §3.2
builds convection from `phi`.

---

## 5. The neglected term

$\mathbf{H}$ contains the *new* neighbour velocities $\mathbf{U}_N^{n+1}$, which
depend on the new pressure — the circularity has not gone away. Split each
unknown into a predicted value plus a correction:

$$ \mathbf{U} = \mathbf{U}^* + \mathbf{U}', \qquad p = p^* + p' $$

Subtracting the predictor equation from the exact one gives the **exact**
correction equation:

$$ \mathbf{U}'_P = \underbrace{\frac{\sum_N a_N\,\mathbf{U}'_N}{a_P}}_{\text{neglected}} - \frac{1}{a_P}(\nabla p')_P $$

**What the term is.** The correction in cell P caused by corrections in its
neighbours. When pressure adjusts, every cell's velocity changes, and those
changes are convected and diffused into P.

**Why it is dropped.** Keeping it makes every cell's correction depend on every
neighbour's, which depends on theirs, and so on — the fully coupled
velocity–pressure block system. Dropping it leaves a purely local relation,

$$ \mathbf{U}'_P \approx -\frac{1}{a_P}(\nabla p')_P $$

which is exactly what reduces the pressure equation to the scalar Poisson
equation of §4.2.

Every one of SIMPLE, PISO and PIMPLE drops this term. They differ only in how
they recover it.

---

## 6. Why the Courant number controls its size

The neglected term matters in proportion to the weight of the neighbour
coefficients against the diagonal:

$$ r = \frac{\sum_N a_N}{a_P} = \frac{\sum_N a_N}{V/\Delta t + \sum_N a_N} $$

On a 1D uniform mesh with upwinding and $U > 0$:

$$ a_W = UA + \frac{\nu A}{\Delta x}, \qquad a_E = \frac{\nu A}{\Delta x}, \qquad \frac{V}{\Delta t} = \frac{A\,\Delta x}{\Delta t} $$

Dividing the neighbour sum by the time term:

$$ \frac{\sum_N a_N}{V/\Delta t} = \underbrace{\frac{U\,\Delta t}{\Delta x}}_{\mathrm{Co}} + \underbrace{\frac{2\nu\,\Delta t}{\Delta x^2}}_{2d} $$

where $d$ is the diffusion number. Therefore

$$ \boxed{\;r = \frac{\mathrm{Co} + 2d}{1 + \mathrm{Co} + 2d}\;} $$

**The Courant number is not imposed from outside.** It falls out of comparing the
convective neighbour coefficient ($\sim UA$) with the time-term diagonal
($\sim A\Delta x/\Delta t$). For convection-dominated flow, with $d$ small:

| Co | $r$ | Neglected term |
|---|---|---|
| 0.1 | 0.09 | negligible |
| 0.5 | 0.33 | small |
| 1 | 0.50 | moderate |
| 5 | 0.83 | large |
| 10 | 0.91 | dominant |
| steady ($\Delta t\to\infty$) | 1 | total |

**Interpretation.** The diagonal has two anchors. The time term $V/\Delta t$ ties
the cell to its own previous value, which is **known**. The neighbour
coefficients tie it to neighbours' new values, which are **unknown**. Co measures
how far information travels per step — that is, how much the neighbours' unknown
future matters relative to the cell's own known past. At small Co each cell
mostly listens to itself, so ignoring the neighbours' corrections costs little.

At steady state the time term disappears entirely, $r \to 1$, and the neglected
term is everything. That is why SIMPLE cannot work without relaxation (§8.3).

### 6.1 How OpenFOAM computes Co

The reported Courant number is flux-based, not the textbook $U\Delta t/\Delta x$:

```cpp
CoNum = 0.5*gMax(sumPhi/mesh.V().field())*runTime.deltaTValue();
```

where `sumPhi` is $\sum_f |F_f|$ per cell. For a 1D uniform mesh this reduces to
$U\Delta t/\Delta x$, but on a general mesh it accounts for all faces and the
actual cell volume. The factor of one half is because each cell has both inflow
and outflow faces. Both the mean and the maximum are printed each step.

---

## 7. The three algorithms

### 7.1 PISO — transient, no outer loop

```
for each time step:
    build UEqn with phi from the PREVIOUS time step   # coefficients frozen here
    solve UEqn for U*                                 # momentum predictor

    for corrector = 1 .. nCorrectors:
        rAU    = 1/A(UEqn)
        HbyA   = rAU * H(U)                           # H uses the LATEST U
        phiHbyA = flux(HbyA)

        for nonorth = 0 .. nNonOrthogonalCorrectors:
            solve  laplacian(rAU, p) == div(phiHbyA)
        phi = phiHbyA - pEqn.flux()                   # conservative flux
        U   = HbyA - rAU*grad(p)                      # correct velocity

    solve turbulence
```

The matrix coefficients $a_P$, $a_N$ are built **once** and reused by every
corrector. Each corrector recomputes $\mathbf{H}$ with the latest velocity, so
the neighbour term dropped in the previous pass is partly recovered — but the
frozen flux error of §3.2 is never addressed.

### 7.2 PIMPLE — transient, with outer loop

```
for each time step:
    for outer = 1 .. nOuterCorrectors:                # <-- the addition
        build UEqn with the LATEST phi                # coefficients rebuilt
        relax UEqn                                    # if not the final outer iteration
        solve UEqn for U*

        for corrector = 1 .. nCorrectors:
            ... exactly as PISO ...

        if turbOnFinalIterOnly and not final: skip turbulence
        else: solve turbulence

        if residualControl met: break
```

Rebuilding the matrix each outer iteration is the Picard iteration of §3.2
converging. As $F^{\text{old}} \to F^{n+1}$ the lag error vanishes, which is what
permits Co above 1.

**`nOuterCorrectors 1` makes PIMPLE identical to PISO** — the outer loop runs
once and nothing is rebuilt.

### 7.3 SIMPLE — steady

```
for each iteration:                                   # no physical time
    build UEqn with the latest phi
    relax UEqn                                        # ESSENTIAL: no time term
    solve UEqn for U*

    rAU = 1/A(UEqn);  HbyA = rAU*H(U);  phiHbyA = flux(HbyA)
    for nonorth = 0 .. nNonOrthogonalCorrectors:
        solve laplacian(rAU, p) == div(phiHbyA)
    phi = phiHbyA - pEqn.flux()
    p.relax()                                         # ESSENTIAL
    U = HbyA - rAU*grad(p)

    solve turbulence
    if residualControl met: stop
```

With no time derivative there is no $V/\Delta t$ in the diagonal, so $r \to 1$
and the neglected term is at its largest. Relaxation supplies the missing
diagonal (§8.3); without it a steady run diverges.

### 7.4 Comparison

| | SIMPLE | PISO | PIMPLE |
|---|---|---|---|
| Regime | steady | transient | transient |
| Time term in diagonal | no | yes | yes |
| $r$ | $\approx 1$ | $\mathrm{Co}/(1+\mathrm{Co})$ | $\mathrm{Co}/(1+\mathrm{Co})$ |
| Matrix rebuilt per step | once per iteration | once | once per outer iteration |
| Pressure solves per step | 1 | `nCorrectors` | `nOuter × nCorrectors` |
| Relaxation | essential | none | on non-final outer iterations |
| Handles lag error | via iteration to steady state | no | yes |
| Typical Co | — | $\lesssim 1$ | 1–10+ |

---

## 8. Choosing the settings

### 8.1 `nCorrectors` — the inner loop

Each corrector recomputes $\mathbf{H}$ with the latest velocity, recovering part
of the neglected term. With the coefficients frozen this is a Jacobi-type
iteration on the correction equation, whose convergence factor is bounded by $r$
— a Gershgorin bound on the diagonally scaled off-diagonal matrix. After $k$
correctors:

$$ \|e_k\| \lesssim r^k\,\|e_0\| $$

At $\mathrm{Co} \lesssim 1$, $r \le 0.5$, and the initial correction is itself
small because the flow changes little per step. Two or three correctors then
reduce the splitting error to negligible levels — this is the standard PISO
recipe. At $\mathrm{Co} = 10$, $r \approx 0.9$ and dozens would be needed.

More importantly, **inner correctors cannot fix the frozen-flux error at all.**
They reuse the same $a_P$, $a_N$ and $F_f$. Adding correctors at high Co converges
the wrong system more accurately.

### 8.2 `nOuterCorrectors` — the outer loop

Only rebuilding the momentum matrix with an updated `phi` addresses the
linearisation error of §3.2. That is what the outer loop does, and it is why
PIMPLE tolerates Co well above 1 while PISO does not.

A useful way to see the division of labour:

| Error source | Fixed by |
|---|---|
| Neglected neighbour term (§5) | `nCorrectors` |
| Frozen-flux lag (§3.2) | `nOuterCorrectors` |
| Mesh non-orthogonality | `nNonOrthogonalCorrectors` |

### 8.3 Relaxation restores the diagonal

Relaxing the momentum equation divides the diagonal by $\alpha_U$ — literally, in
`fvMatrix::relax()`:

```cpp
D /= alpha;
```

so that

$$ r_{\text{eff}} = \frac{\sum_N a_N}{a_P/\alpha_U} \le \alpha_U $$

**Relaxation artificially restores the diagonal dominance that a large $\Delta t$
removed.** This is precisely the SIMPLE mechanism: at steady state $r \to 1$, and
$\alpha_U$ caps it at a workable value. It also explains why the classic pairing
$\alpha_p \approx 0.3$, $\alpha_U \approx 0.7$ works — the two roughly sum to one.

(`fvMatrix::relax()` also enforces `D = max(|D|, sumOff)` before dividing, so
relaxation additionally guarantees diagonal dominance on rows that lacked it.)

### 8.4 SIMPLEC: `consistent yes`

Instead of assuming neighbour corrections are **zero**, SIMPLEC assumes they
equal the cell's own correction, $\mathbf{U}'_N \approx \mathbf{U}'_P$:

$$ \Big(a_P - \sum_N a_N\Big)\,\mathbf{U}'_P \approx -(\nabla p')_P $$

This moves $\sum_N a_N$ onto the diagonal, removing most of the error at source
rather than damping its consequences. In OpenFOAM the neighbour sum is
`UEqn.H1()`, and the modified coefficient is

```cpp
rAtU = 1.0/max(1.0/rAU - UEqn.H1(), 0.1/rAU);
```

Because the error is smaller, SIMPLEC tolerates much weaker pressure relaxation —
typically $\alpha_p \approx 1$, $\alpha_U \approx 0.9$ — and often converges in
noticeably fewer iterations.

### 8.5 Practical mapping

| Regime | Settings | Reason |
|---|---|---|
| $\mathrm{Co} \lesssim 1$ | `nOuterCorrectors 1` (pure PISO), `nCorrectors 2`–`3`, no relaxation | The neglected term is already small; $r \le 0.5$ |
| $\mathrm{Co} \approx 1$–5 | `nOuterCorrectors 2`–`3`, `nCorrectors 1`–`2`, relaxation on non-final iterations | Inner correctors converge too slowly and the frozen flux is stale |
| $\mathrm{Co} > 5$ | `nOuterCorrectors 3`+, relaxation, `residualControl` to exit early | Strongly coupled; the outer loop is doing the real work |
| Steady | SIMPLE, one corrector, relaxation, or `consistent yes` | Iterates need not be accurate, only convergent |

**On the total cost.** Pressure solves per step is
`nOuterCorrectors × nCorrectors × (1 + nNonOrthogonalCorrectors)`, so raising Co
to reduce the number of steps only pays if the extra outer iterations cost less
than the steps saved. Doubling $\Delta t$ while doubling `nOuterCorrectors` is
break-even at best. The gain comes from raising Co where the flow tolerates it
and keeping the outer count as low as `residualControl` permits.

**Setting `maxCo`.** With `adjustTimeStep yes` the step is chosen to hit `maxCo`:

```cpp
scalar maxDeltaTFact = maxCo/(CoNum + SMALL);
scalar deltaTFact = min(min(maxDeltaTFact, 1.0 + 0.1*maxDeltaTFact), 1.2);
```

Note the damping — the step may grow by at most 20% per iteration, though it can
shrink immediately. Choose `maxCo` from the algorithm, then the physics:

| `maxCo` | Appropriate when |
|---|---|
| 0.5–1 | PISO, or LES/DNS where temporal accuracy is the point |
| 1–5 | PIMPLE with 2–3 outer correctors; typical RANS |
| 5–20 | PIMPLE, slowly varying flow, when only the statistically steady state matters |

Accuracy, not just stability, sets the upper bound. An implicit scheme with
enough outer iterations remains stable at high Co, but first-order Euler in time
has an error proportional to $\Delta t$ regardless of how well each step is
converged.

---

## 9. Grid dependence

Both contributions to $r$ depend on cell size, with different powers:

$$ \mathrm{Co} = \frac{U\,\Delta t}{\Delta x} \propto \frac{1}{\Delta x}, \qquad d = \frac{\nu\,\Delta t}{\Delta x^2} \propto \frac{1}{\Delta x^2} $$

**Same $\Delta t$ on a finer grid.** Both grow, so $r$ and the neglected term
grow. A time step comfortable for PISO on a coarse mesh may need outer correctors
on a fine one.

**Same `maxCo` on both grids.** $\Delta t$ shrinks in proportion to $\Delta x$, so
Co and the convective part of $r$ are roughly preserved. The diffusion number
still grows:

$$ d = \frac{\mathrm{Co}}{\mathrm{Pe}_{\text{cell}}}, \qquad \mathrm{Pe}_{\text{cell}} = \frac{U\,\Delta x}{\nu} $$

In the bulk flow $\mathrm{Pe}_{\text{cell}}$ is large, $d$ is negligible, and $r$
barely changes. **The exception is thin near-wall cells.** Velocity there is low,
so the local Co is small and does not limit $\Delta t$ — but $\Delta y$ is tiny
and $d \propto 1/\Delta y^2$ can be large. In 3D,

$$ d \sim \nu_{\text{eff}}\,\Delta t\left(\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2} + \frac{1}{\Delta z^2}\right) $$

so the smallest cell dimension dominates, and with a turbulence model the
relevant viscosity is $\nu_{\text{eff}} = \nu + \nu_t$, which is much larger than
the molecular value.

**OpenFOAM reports only Co, never $d$.** A case can therefore show max Co below 1
and still contain high-$r$ cells near walls.

A large $d$ is less damaging than a large Co: the diffusion terms are fully
implicit and do not involve the frozen flux, so a large $d$ affects only the
pressure–velocity splitting and not the flux linearisation. Practically, it costs
`nCorrectors` but not `nOuterCorrectors`. If a fine mesh converges poorly under
PISO even at max Co below 1, the usual remedies are one or two extra correctors,
a couple of outer correctors, or `consistent yes`.

> **Caveat.** $r$ is a scaling argument — a Jacobi-type bound on a model problem —
> not an exact measure of the splitting error. Mesh non-orthogonality, skewness
> and an under-converged pressure solve produce similar symptoms and should be
> ruled out separately.
