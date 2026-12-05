# Reading OpenFOAM solver logs

What the numbers in a solver log mean, what to watch for, and how the output
differs between the major applications.

All excerpts in this document are taken verbatim from real runs on OpenFOAM
**v2406**.

---

## 1. Introduction

A running OpenFOAM solver prints a line for every linear solve, every time step,
and a handful of derived diagnostics. That output is the main window into whether
a case is working — it reports convergence, mass conservation, stability and cost
as the run proceeds.

Three questions are usually being asked of a log:

1. **Is it converging?** Residual trends, not individual values.
2. **Is it conserving mass?** Continuity errors.
3. **Is it stable, and what is it costing?** Courant number, bounding warnings,
   iteration counts, execution time.

§2 covers the parts common to every solver. §3 onward take the major applications
in turn, since what appears after the common lines differs considerably between
them.

---

## 2. Common output

### 2.1 The header

Every run begins with a banner identifying the build and the case:

```
Build  : _9bfe8264-20241212 OPENFOAM=2406 patch=241212 version=2406
Arch   : "LSB;label=32;scalar=64"
Exec   : simpleFoam
Date   : Sep 18 2026
Time   : 16:52:58
Host   : A380
PID    : 1286577
I/O    : uncollated
Case   : /path/to/case
nProcs : 1
```

Worth checking before anything else:

| Line | Why it matters |
|---|---|
| `Exec` | The application actually run, and its arguments. A parallel run shows `Exec : pimpleFoam -parallel` |
| `nProcs` | Number of ranks. `nProcs : 1` when a parallel run was intended means `-parallel` was omitted, and every rank is solving the whole case independently |
| `Arch` | `label=32` limits the mesh to about 2 billion cells; `scalar=64` is double precision |
| `Case` | Confirms which directory is being run — useful when several variants exist |

The header also records the selected physics models, which is the cheapest way to
confirm the case is set up as intended:

```
Selecting incompressible transport model Newtonian
Selecting turbulence model type RAS
Selecting RAS turbulence model kEpsilon
```

### 2.2 The solver line

The most frequent line in any log, printed once per linear solve:

```
GAMG:  Solving for p, Initial residual = 0.0124374, Final residual = 0.00097467, No Iterations 5
```

| Field | Meaning |
|---|---|
| `GAMG` | The solver, prefixed by its preconditioner or smoother. `DILUPBiCGStab` means `PBiCGStab` with `DILU`; `DICPCG` means `PCG` with `DIC` |
| `Solving for p` | The field |
| `Initial residual` | The normalised residual **before** this solve, computed from the incoming field against the newly assembled matrix |
| `Final residual` | After the solve. Confirms only that `tolerance`/`relTol` was met |
| `No Iterations` | Linear iterations taken |

**The initial residual is the one that matters.** It measures how wrong the
previous answer is for the *current* system, so its trend is the convergence
history. The final residual only reports that the linear algebra did its job.

`No Iterations 0` is normal, not a failure: the incoming field already satisfied
the convergence criteria, so the solver returned immediately. Initial and final
residual are identical on those lines.

A count pinned at `maxIter` (default 1000) every step is a genuine problem, and a
silent one — reaching `maxIter` produces no warning, and the run continues with an
unconverged field.

### 2.3 Continuity errors

Printed after each pressure solve:

```
time step continuity errors : sum local = 0.00338164, global = -0.000238424, cumulative = 1.00635
```

Continuity requires that the net flux out of every cell is zero. After the
pressure correction it is nearly zero, and these three numbers measure what
remains.

| Term | Definition | Reading it |
|---|---|---|
| `sum local` | Sum of the **magnitude** of the imbalance over all cells, normalised | How much mass conservation is violated anywhere, regardless of sign |
| `global` | **Signed** sum over all cells | Cancellation between cells. Much smaller than `sum local` normally |
| `cumulative` | Running total of `global` over all steps so far | Whether the error is drifting systematically or fluctuating around zero |

What to look for:

- **`sum local` should be small and stable.** Its absolute scale depends on the
  case, so judge it by whether it holds steady or grows.
- **`global` should be near zero and change sign.** A consistently one-signed
  `global` means mass is being systematically created or destroyed, which usually
  points to boundary conditions that do not balance — for instance a fixed-value
  inlet and outlet with no `inletOutlet` or pressure outlet to absorb the
  difference.
- **`cumulative` growing steadily is the warning sign.** Because it accumulates,
  even a small biased error becomes visible here first. A value that fluctuates
  around a constant is fine; one that ramps is not.

A large `sum local` with a tiny `global` means local imbalances that cancel
globally — typically an under-converged pressure equation. Tightening the
pressure `tolerance`, or adding a corrector, is the usual response.

**Note that the cumulative value is not reset between runs from a restart**, and
in the converged `simpleFoam` excerpt above it sits at `1.00635` — a value of
order one that grew during startup and then stopped changing. Its trend matters,
not its magnitude.

### 2.4 Courant number and time step

Printed once per step by transient solvers:

```
Courant Number mean: 0.045769 max: 0.316534
deltaT = 0.0017281521
```

The Courant number measures how far information travels in one time step relative
to the cell size. OpenFOAM computes it from the fluxes:

$$ \mathrm{Co} = \tfrac{1}{2}\,\max_\text{cells}\!\left(\frac{\sum_f |F_f|}{V}\right) \Delta t $$

**The maximum is what constrains stability**, and it usually occurs in the
smallest cell or the fastest region, not where the interesting physics is. A mean
far below the maximum is normal.

`deltaT` appears only with `adjustTimeStep yes`, where the step is set to hit
`maxCo`. The step can shrink immediately but grows by at most 20% per iteration,
so a case that has just survived a disturbance will take several steps to
recover its stride.

### 2.5 Bounding warnings

```
bounding k, min: -0.0021 max: 3.47 average: 0.216
```

A field that must stay positive went negative and was clipped. Occasional
bounding during startup is normal. Persistent bounding means something is wrong —
usually an unbounded convection scheme on a turbulence field, too large a time
step, or poor mesh quality. It is a warning worth acting on, because the clipping
is a non-physical modification of the solution.

### 2.6 Timing and the end of the run

```
ExecutionTime = 7.22 s  ClockTime = 8 s
```

`ExecutionTime` is CPU time spent by the solver; `ClockTime` is wall-clock
elapsed. A `ClockTime` much larger than `ExecutionTime` indicates time lost to
I/O, to waiting on other ranks, or to contention with other jobs on the machine.

A clean run ends with `End`, and a parallel one with `Finalising parallel run`.
The absence of either means the run was killed or crashed.

---

## 3. `log.simpleFoam`

Steady-state incompressible flow. Each `Time` value is an **iteration number**,
not a physical time.

### 3.1 The convergence criteria block

`simpleFoam` prints its `residualControl` settings at startup, which is worth
confirming:

```
SIMPLE: convergence criteria
    field p	 tolerance 0.01
    field U	 tolerance 0.001
    field "(k|epsilon|omega|f|v2)"	 tolerance 0.001
```

If this block is absent, no `residualControl` was set and the run will use the
full `endTime` regardless of whether it converged much earlier.

### 3.2 One iteration

```
Time = 100

smoothSolver:  Solving for Ux, Initial residual = 0.00341688, Final residual = 0.000226105, No Iterations 6
smoothSolver:  Solving for Uy, Initial residual = 0.0246862, Final residual = 0.00184277, No Iterations 6
GAMG:  Solving for p, Initial residual = 0.0124374, Final residual = 0.00097467, No Iterations 5
time step continuity errors : sum local = 0.048922, global = 0.00828754, cumulative = 0.981834
smoothSolver:  Solving for epsilon, Initial residual = 0.00326037, Final residual = 0.000300456, No Iterations 3
smoothSolver:  Solving for k, Initial residual = 0.00506026, Final residual = 0.000446545, No Iterations 4
ExecutionTime = 1.31 s  ClockTime = 2 s
```

The order reflects the SIMPLE algorithm: momentum first, then pressure, then the
continuity check, then turbulence. **One pressure solve per iteration** — there
are no correctors in SIMPLE.

Note there is no Courant number and no `deltaT`. Steady runs have no physical
time step, which is exactly why relaxation is mandatory rather than optional.

### 3.3 Convergence

The sequence of **initial residuals across iterations is the convergence
history**. Unlike a transient run there is no inner structure to confuse it: each
iteration produces one initial residual per field, and those should fall steadily
toward the `residualControl` thresholds.

When they are all met the run stops early and says so:

```
SIMPLE solution converged in 281 iterations
```

This message is the goal. Its absence, with the run ending at `endTime` instead,
means convergence was never reached — the results may still be usable, but the
residual trend should be checked before trusting them.

Typical failure patterns:

| Pattern | Likely cause |
|---|---|
| Residuals fall then plateau well above the criteria | Under-relaxation too aggressive, mesh quality, or a genuinely unsteady flow being forced to a steady solution |
| Residuals oscillate without trend | Relaxation too weak, or vortex shedding the steady solver cannot represent |
| Residuals rise | Diverging — check relaxation factors and scheme boundedness first |
| `p` falls but `U` does not | Often a boundary condition inconsistency |

A steady solver applied to a genuinely unsteady flow will plateau no matter how
it is tuned. That is a modelling problem, not a numerics one.

---

## 4. `log.pimpleFoam`

Transient incompressible flow. Each `Time` is a physical time, and each step
contains an inner structure that the steady log does not have.

### 4.1 One time step

```
Time = 4.0015

PIMPLE: iteration 1
smoothSolver:  Solving for Ux, Initial residual = 0.0012661862, Final residual = 1.2838736e-06, No Iterations 1
smoothSolver:  Solving for Uy, Initial residual = 0.0038571129, Final residual = 3.2101593e-06, No Iterations 1
GAMG:  Solving for p, Initial residual = 0.0048239659, Final residual = 6.0950287e-07, No Iterations 6
time step continuity errors : sum local = 2.2766165e-11, global = 7.8071855e-13, cumulative = 3.0687107e-09
PIMPLE: iteration 2
smoothSolver:  Solving for Ux, Initial residual = 6.1792346e-06, Final residual = 6.1792346e-06, No Iterations 0
smoothSolver:  Solving for Uy, Initial residual = 2.497231e-06, Final residual = 2.497231e-06, No Iterations 0
GAMG:  Solving for p, Initial residual = 0.0016826414, Final residual = 4.1441436e-07, No Iterations 6
...
PIMPLE: iteration 5
GAMG:  Solving for p, Initial residual = 1.8637628e-05, Final residual = 5.2892539e-07, No Iterations 2
PIMPLE: converged in 5 iterations
ExecutionTime = 0.37 s  ClockTime = 0 s

Courant Number mean: 0.045768602 max: 0.31674808
```

The `PIMPLE: iteration n` lines mark **outer iterations**. They appear only when
`nOuterCorrectors > 1`; with the default of 1 the log looks much like a PISO run
and these lines are absent.

### 4.2 Reading residuals along two axes

This is the part that differs most from a steady log, and the part most often
misread. The same quantity means different things depending on direction.

**Within a time step**, the pressure initial residual collapses as the outer
iterations converge:

```
PIMPLE: iteration 1   Initial residual = 0.0048239659   iters 6
PIMPLE: iteration 2   Initial residual = 0.0016826414   iters 6
PIMPLE: iteration 3   Initial residual = 0.00014044507  iters 4
PIMPLE: iteration 4   Initial residual = 4.8810971e-05  iters 3
PIMPLE: iteration 5   Initial residual = 1.8637628e-05  iters 2
```

Each outer iteration starts closer to the answer, so less work is needed —
iteration counts fall from 6 to 2. **This is what a healthy time step looks
like.** If the residual does not fall across outer iterations, the outer loop is
not converging and `nOuterCorrectors` is being wasted.

**Across time steps**, the first solve of each step behaves quite differently:

```
Time = 4.0005   Initial residual = 0.0043460552
Time = 4.0010   Initial residual = 0.0041053556
Time = 4.0015   Initial residual = 0.0048239659
Time = 4.0020   Initial residual = 0.0045839545
Time = 4.0025   Initial residual = 0.0031123693
```

It does not decrease, and it should not be expected to. Each step advances the
flow, so the system genuinely changes and the first solve starts from a
comparable error every time. For a statistically steady flow this value stays
roughly constant indefinitely. **It measures how much one time step changes the
flow, not convergence.**

Judging a transient run by whether this number falls is a common mistake. Use it
instead as a consistency check: a sudden jump means something changed abruptly,
and a steady rise over many steps means the solution is drifting or diverging.

### 4.3 `PIMPLE: converged in n iterations`

Printed when `residualControl` in the `PIMPLE` dict is satisfied, so the outer
loop exited before reaching `nOuterCorrectors`. Seeing this consistently at a
number well below the configured maximum means the maximum is not binding, and
the setting is generous rather than wasteful.

If it never appears and every step uses the full count, either `residualControl`
is unset or the outer loop is not converging within the allowance.

### 4.4 What to watch

| Symptom | Reading |
|---|---|
| `Courant Number max` climbing | Flow accelerating, or the time step growing under `adjustTimeStep` |
| Continuity `cumulative` ramping | Mass not conserved; check the pressure solve and BCs |
| Pressure iterations rising each step | The solve is getting harder — mesh or conditioning |
| Outer residual flat across iterations | The outer loop is not helping; relaxation or Co too high |
| Bounding messages every step | Scheme or time step too aggressive |

---

## 5. `log.chtMultiRegionFoam`

Conjugate heat transfer. The log structure is distinctly different because the
solver loops over **regions** — separate meshes for each fluid and solid — within
each time step.

### 5.1 One time step

From a five-region case (two fluid: `bottomWater`, `topAir`; three solid:
`heater`, `leftSolid`, `rightSolid`):

```
Time = 0.00264017

Solving for fluid region bottomWater
GAMG:  Solving for p_rgh, Initial residual = 0.10249258, Final residual = 0.00087958992, No Iterations 6
diagonal:  Solving for rho, Initial residual = 0, Final residual = 0, No Iterations 0
time step continuity errors (bottomWater): sum local = 3.2880409e-08, global = -1.8434042e-08, cumulative = -2.4456342e-06
GAMG:  Solving for p_rgh, Initial residual = 0.0079410327, Final residual = 7.362424e-08, No Iterations 17
time step continuity errors (bottomWater): sum local = 3.0920756e-13, global = -1.8136563e-13, cumulative = -2.4456344e-06
DILUPBiCGStab:  Solving for Ux, Initial residual = 0.60493814, Final residual = 1.0741292e-11, No Iterations 1
DILUPBiCGStab:  Solving for h, Initial residual = 0.99846368, Final residual = 6.7222269e-11, No Iterations 1
Min/max T:300 300.00003

Solving for fluid region topAir
GAMG:  Solving for p_rgh, Initial residual = 0.039669945, Final residual = 0.00019030699, No Iterations 7
time step continuity errors (topAir): sum local = 3.0639691e-08, global = -2.7451013e-08, cumulative = 4.0940628e-06
...

Solving for solid region heater
DICPCG:  Solving for h, Initial residual = 0.2499389, Final residual = 1.0863263e-07, No Iterations 1
Min/max T:300 500

Solving for solid region leftSolid
DICPCG:  Solving for h, Initial residual = 0.99951934, Final residual = 1.0009088e-07, No Iterations 1
Min/max T:300 300

ExecutionTime = 0.13 s  ClockTime = 0 s

Region: bottomWater Courant Number mean: 0.00022850159 max: 0.00034284762
Region: topAir Courant Number mean: 0.021611699 max: 0.021634923
Region: heater Diffusion Number mean: 0.00052004578 max: 0.0028802538
Region: leftSolid Diffusion Number mean: 0.00052257764 max: 0.0028802532
Region: rightSolid Diffusion Number mean: 0.00052257764 max: 0.0028802532
deltaT = 0.0017281521
```

### 5.2 What is different

**Everything is per region.** Each region is announced by name
(`Solving for fluid region bottomWater`), and its diagnostics are labelled
accordingly — including the continuity errors, which carry the region name in
parentheses and maintain **separate cumulative totals**. A mass conservation
problem must be traced to a specific region.

**Fluid and solid regions produce different output.** A fluid region solves
`p_rgh`, `rho`, velocity components and enthalpy. A solid region solves only
enthalpy — there is no flow in it, so no pressure equation, no velocity, and no
continuity error.

**`Min/max T` appears after each region.** This is the most useful single
diagnostic in a CHT log. It bounds the temperature field per region, so a
non-physical temperature is caught immediately and attributed to a region. In the
excerpt the heater sits at `300 500`, which matches its fixed boundary condition;
the solids are still at the initial 300 K this early in the run.

**Solid regions report a Diffusion Number, not a Courant number.** Nothing is
convected in a solid, so the stability constraint is diffusive:

$$ d = \frac{\alpha\,\Delta t}{\Delta x^2} $$

with $\alpha$ the thermal diffusivity. This is why `chtMultiRegionFoam` reads
`maxDi` alongside `maxCo` in `controlDict` — the time step is limited by whichever
binds first, and for a case with fine solid meshes that is often the solid.

**`p_rgh` is solved, not `p`.** These are buoyancy-driven solvers, so the
variable is pressure minus the hydrostatic component. Total pressure is
reconstructed afterwards and does not appear as a solve.

**`diagonal: Solving for rho ... No Iterations 0`** is normal. Density follows
from the equation of state rather than an implicit solve, so the "solve" is
trivial.

### 5.3 What to watch

| Symptom | Reading |
|---|---|
| `Min/max T` outside physical bounds | The most common CHT failure. Check coupled-boundary setup and solid properties |
| One region's continuity `cumulative` drifting | Localises the problem to that region's BCs |
| Solid `Diffusion Number` at the limit | Solid meshes are controlling `deltaT`; consider coarsening them |
| `h` initial residual near 1 every step | Normal early on — the enthalpy field is far from its equilibrium and the normalisation is small. Should fall as regions thermally equilibrate |
| One region much slower than the others | Its mesh or solver settings dominate cost; tune that region's `fvSolution` |

Note that each region has its **own** `system/<region>/fvSolution` and
`fvSchemes`, so a fix applies to one region at a time.

---

## 6. Quick reference

| Line | Meaning | Watch for |
|---|---|---|
| `Initial residual` | Error before this solve, against the current matrix | The trend, not the value |
| `Final residual` | Error after the solve | Persistently above `tolerance` means `maxIter` is being hit |
| `No Iterations` | Linear iterations | `0` is fine; pinned at 1000 is not |
| `sum local` | Unsigned continuity imbalance | Growth |
| `global` | Signed continuity imbalance | A consistent sign |
| `cumulative` | Running total | A steady ramp |
| `Courant Number max` | Stability measure | Above `maxCo`, or climbing |
| `Diffusion Number` | Solid-region equivalent | Which constraint binds |
| `Min/max T` | Temperature bounds per region | Non-physical values |
| `bounding <field>` | A positive field was clipped | Every step, rather than at startup |
| `ExecutionTime` / `ClockTime` | CPU vs wall time | A large gap means I/O or contention |
| `SIMPLE solution converged` | `residualControl` met | Its absence |
| `PIMPLE: converged in n` | Outer loop exited early | Never appearing |
