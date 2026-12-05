# `system/fvSolution`

A reference for the OpenFOAM dictionary that controls **how the equations are
solved**: which linear solver is used for each field, to what accuracy, how many
times per time step, and with how much under-relaxation.

Details and default values in this document are taken from the OpenFOAM
**v2406** source tree.

---

## 1. Introduction

### 1.1 What this file does

An OpenFOAM case is split across three directories:

| Directory | Contents |
|---|---|
| `0/` | initial and boundary conditions for each field |
| `constant/` | the mesh, physical properties, turbulence model |
| `system/` | run control, discretization, and solution settings |

Inside `system/`, two dictionaries control the numerics, and the division
between them is worth getting straight before anything else:

- **`fvSchemes` decides what the matrix is.** It sets how each derivative is
  discretized, which determines the coefficients `A` and source `b` in the
  linear system `A x = b`. Changing it changes the equations being solved, and
  therefore in general changes the answer.
- **`fvSolution` decides how that system is solved.** Given `A` and `b`, it
  picks the algorithm, the accuracy target, and the iteration structure.
  Changing it changes the *path* to the answer and the cost of getting there.
  To within the convergence tolerance, the converged result should be the same.

One caveat on that last point: "the same answer" holds only while the run
actually converges. Loosen the tolerances or the iteration counts far enough and
an under-converged solution is a genuinely different solution. The invariance is
conditional on convergence being reached, not automatic.

### 1.2 The four components

`fvSolution` has four top-level entries. Everything in this document belongs to
one of them:

| Entry | Purpose | Covered in |
|---|---|---|
| `solvers` | per-field linear solver, accuracy, and algorithm parameters | §5 |
| `SIMPLE` / `PISO` / `PIMPLE` | the iteration structure: how many times each equation is solved per step, and when to stop | §6 |
| `relaxationFactors` | under-relaxation, damping the change applied each iteration | §7 |
| `cache` | fields to compute once per step rather than on each access | §2 |

A minimal but complete example:

```c
solvers
{
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-06;
        relTol          0.01;
    }

    "(U|k|epsilon)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-07;
        relTol          0.1;
    }
}

SIMPLE
{
    nNonOrthogonalCorrectors 0;
    residualControl
    {
        p               1e-4;
        U               1e-4;
        "(k|epsilon)"   1e-4;
    }
}

relaxationFactors
{
    fields    { p 0.3; }
    equations { U 0.7; "(k|epsilon)" 0.7; }
}
```

Reading that: pressure is solved with multigrid to a fairly loose relative
tolerance; velocity and turbulence with a cheaper method; the run stops when all
residuals fall below `1e-4`; and each iteration applies only a fraction of the
computed change to keep the steady-state iteration stable.

### 1.3 How to read the rest

§2 covers the file's syntax. §3 lists the solver applications, since which
entries are needed depends on which one is being run, and §4 explains the loop
structure the whole file is built around — most entries only make sense once it
is clear what is being looped over. §5 onward then go through each component in
turn.

---

## 2. File structure

### 2.1 Layout

```c
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}

solvers                 { ... }
SIMPLE | PISO | PIMPLE  { ... }
relaxationFactors       { ... }
cache                   { ... }
```

Which of `SIMPLE`, `PISO` or `PIMPLE` is read depends on the application:
`simpleFoam` reads `SIMPLE`, `pimpleFoam` reads `PIMPLE`, and so on. An
application reads exactly one of them, and extra blocks are ignored.

### 2.2 Field name matching

Keys inside `solvers` are field names, and **regular expressions are allowed**:

```c
solvers
{
    "(U|k|epsilon|omega)"  { ... }   // one block covering four fields
    "rho.*"                { ... }
    p                      { ... }
    pFinal                 { $p; relTol 0; }
}
```

Two conventions carry real meaning:

- **The `Final` suffix.** In PISO and PIMPLE, the last solve of each time step
  looks for `<field>Final` instead of `<field>`. This lets intermediate solves
  run loose and cheap while only the last one is solved tightly. It is explained
  fully in §5.6.
- **`$p`** is dictionary macro expansion: it copies the entire contents of the
  `p` block, after which individual entries can be overridden. The `pFinal`
  block above inherits everything from `p` and changes only `relTol`.

An exact name takes precedence over a regular expression that also matches, so a
specific block can override a general one.

### 2.3 `cache`

```c
cache
{
    grad(U);
}
```

Names fields that should be computed once per time step and reused, rather than
recomputed each time they are accessed. A small and safe saving; rarely tuned.

---

## 3. Applications

Which entries `fvSolution` needs depends entirely on the application being run,
so it is worth having the landscape in view. The table below lists the standard
OpenFOAM solvers, what each is for, and which solution-control block it reads.

### 3.1 Basic

| Application | Used for | Control block |
|---|---|---|
| `laplacianFoam` | Pure diffusion of a scalar, e.g. heat conduction with no flow | `SIMPLE` |
| `potentialFoam` | Potential (inviscid, irrotational) flow. Mostly used to generate a sensible initial velocity field for a more expensive solver | `potentialFlow` |
| `scalarTransportFoam` | Transport of a passive scalar in a given, fixed velocity field | `SIMPLE` |

`potentialFoam` is the exception to the naming pattern: its block is called
`potentialFlow`, not `PISO` or `SIMPLE`, and it reads only
`nNonOrthogonalCorrectors`.

### 3.2 Incompressible

| Application | Used for | Control block |
|---|---|---|
| `icoFoam` | Laminar, transient, Newtonian flow. The standard teaching solver | `PISO` |
| `nonNewtonianIcoFoam` | As `icoFoam`, with a non-Newtonian viscosity model | `PISO` |
| `simpleFoam` | **Steady-state** turbulent flow. The workhorse for external aerodynamics and steady internal flow | `SIMPLE` |
| `pisoFoam` | Transient turbulent flow, small time steps | `PISO` |
| `pimpleFoam` | **Transient** turbulent flow with large time steps. The general-purpose transient solver | `PIMPLE` |
| `boundaryFoam` | 1-D fully developed turbulent boundary layer | — |
| `shallowWaterFoam` | Shallow-water equations with rotation | `PIMPLE` |
| `adjointShapeOptimizationFoam` | Steady flow with adjoint sensitivities for shape optimisation | `SIMPLE` |

For most work the choice is between `simpleFoam` for a steady answer and
`pimpleFoam` for a time-accurate one. `pimpleFoam` with `nOuterCorrectors 1`
reproduces `pisoFoam`, so `pisoFoam` is rarely needed in new work.

### 3.3 Compressible

| Application | Used for | Control block |
|---|---|---|
| `rhoSimpleFoam` | Steady compressible flow, subsonic or transonic | `SIMPLE` |
| `rhoPimpleFoam` | Transient compressible flow, subsonic to transonic. Heat transfer included | `PIMPLE` |
| `rhoPimpleAdiabaticFoam` | Transient compressible flow with adiabatic assumptions, for acoustics | `PIMPLE` |
| `sonicFoam` | Transient trans/supersonic flow of a compressible gas | `PIMPLE` |
| `rhoCentralFoam` | High-speed compressible flow using a density-based central-upwind scheme | — |

`rhoCentralFoam` stands apart: it is density-based and explicit, so it solves no
implicit pressure equation and has no pressure–velocity coupling loop. Its
`fvSolution` needs solver blocks only for the diffusive terms.

### 3.4 Heat transfer

| Application | Used for | Control block |
|---|---|---|
| `buoyantSimpleFoam` | Steady buoyancy-driven flow with heat transfer | `SIMPLE` |
| `buoyantPimpleFoam` | Transient buoyancy-driven flow with heat transfer | `PIMPLE` |
| `buoyantBoussinesqSimpleFoam` | Steady buoyant flow, Boussinesq approximation (density constant except in the buoyancy term) | `SIMPLE` |
| `buoyantBoussinesqPimpleFoam` | Transient buoyant flow, Boussinesq approximation | `PIMPLE` |
| `chtMultiRegionFoam` | **Conjugate heat transfer**: coupled fluid and solid regions solved together | `PIMPLE`, per region |
| `thermoFoam` | Energy transport in a frozen, previously computed flow field | `SIMPLE` or `PIMPLE` |
| `solidFoam` | Heat conduction in a solid only | `SIMPLE` or `PIMPLE` |

The buoyant solvers use `p_rgh` — pressure minus the hydrostatic component — in
place of `p`, so their solver blocks are named accordingly. Use the Boussinesq
variants when density variation is small enough to be ignored outside the
buoyancy term; they are cheaper and better conditioned.

`thermoFoam` and `solidFoam` choose their control block at runtime by checking
which one is present: if the dictionary contains a `SIMPLE` block they run
steady, otherwise they construct a `PIMPLE` control and run transient. Supplying
the wrong block silently changes the mode of the run.

### 3.5 Multiphase

| Application | Used for | Control block |
|---|---|---|
| `interFoam` | Two incompressible immiscible fluids with a sharp interface (VoF). Free surfaces, dam breaks, sloshing | `PIMPLE` |
| `interIsoFoam` | As `interFoam`, with geometric isoAdvector interface reconstruction | `PIMPLE` |
| `compressibleInterFoam` | As `interFoam`, with compressible phases | `PIMPLE` |
| `interPhaseChangeFoam` | Two phases with phase change, e.g. cavitation | `PIMPLE` |
| `multiphaseInterFoam` | More than two immiscible phases | `PIMPLE` |
| `twoPhaseEulerFoam` | Two interpenetrating phases, Euler–Euler. Bubbly and particulate flow | `PIMPLE` |
| `multiphaseEulerFoam` | Multiple interpenetrating phases | `PIMPLE` |
| `reactingTwoPhaseEulerFoam` | Two Euler–Euler phases with reactions and heat transfer | `PIMPLE` |
| `driftFluxFoam` | Mixture of two phases using the drift-flux approximation, e.g. settling | `PIMPLE` |
| `cavitatingFoam` | Homogeneous-equilibrium cavitation | `PIMPLE` |
| `potentialFreeSurfaceFoam` | Free surface treated as a moving pressure boundary, no interface capture | `PIMPLE` |

The VoF family adds a phase-fraction field, `alpha.<phase>`, which needs its own
solver block. It is not solved as an ordinary matrix: OpenFOAM uses MULES, an
explicit limited-flux scheme, and its block carries its own entries
(`nAlphaCorr`, `nAlphaSubCycles`, `cAlpha`, `MULESCorr`) alongside the usual
solver settings.

### 3.6 Combustion and reacting flow

| Application | Used for | Control block |
|---|---|---|
| `reactingFoam` | Compressible reacting flow with detailed chemistry | `PIMPLE` |
| `XiFoam` | Premixed and partially premixed combustion | `PIMPLE` |
| `fireFoam` | Fire and diffusion flames with radiation | `PIMPLE` |
| `chemFoam` | Single-cell chemistry, for validating a reaction mechanism | — |
| `coldEngineFoam` | In-cylinder flow without combustion | `PIMPLE` |
| `PDRFoam` | Explosion modelling with porosity and drag | `PIMPLE` |

Reacting solvers add a solver block per transported species, usually written as
a regular expression such as `"(Yi|O2|N2|H2O)"` or simply `Yi.*`, plus blocks for
enthalpy and often for radiative intensity.

### 3.7 Choosing an application

The decisions that matter, in order:

1. **Steady or transient?** A steady answer is far cheaper. Use a steady solver
   unless the flow is genuinely unsteady or the transient path is the point.
   Steady solvers read `SIMPLE`; transient ones read `PISO` or `PIMPLE`.
2. **Is density variation significant?** Below roughly Mach 0.3 and without large
   temperature differences, an incompressible solver is adequate and much
   cheaper. Buoyancy alone is often handled by a Boussinesq solver.
3. **How many phases?** One phase, a sharp interface between two, or
   interpenetrating phases each select a different family.
4. **Is there heat transfer into solids?** If solid conduction must be resolved
   together with the flow, conjugate heat transfer is required, with its
   per-region dictionaries.

These choices determine which control block `fvSolution` needs and which fields
require solver blocks — the subject of the two sections that follow.

---

## 4. Solver algorithm background

Most of `fvSolution` is a set of controls on a nest of loops. This section
describes that nest — first for incompressible flow, where it is simplest, then
the ways compressible and heat-transfer solvers differ.

### 4.1 Why loops are needed at all

For incompressible flow there is no equation for pressure. Momentum gives
velocity, continuity is a constraint on it, and the two are circular: you need
pressure to compute a velocity that conserves mass, and you need velocity to
form the pressure equation.

The standard resolution is to guess, correct, and repeat — solve momentum using
the current pressure, derive a pressure equation that forces the resulting flux
to be divergence-free, correct the velocity with the new pressure, and iterate
until both are satisfied at once.

Every loop described below is one layer of that repetition.

### 4.2 Incompressible flow

This structure covers `icoFoam`, `simpleFoam`, `pimpleFoam` and their variants.
Taking `pimpleFoam` as the general case, the full nest is:

```c
while (runTime.run())                    // [1] TIME loop
{
    while (pimple.loop())                // [2] OUTER loop
    {
        solve UEqn;                      //     momentum predictor

        while (pimple.correct())         // [3] INNER (pressure) loop
        {
            while (pimple.correctNonOrthogonal())   // [4] NON-ORTHOGONAL loop
            {
                solve pEqn;              //     the linear solve
            }
            U = HbyA - rAtU*grad(p);     //     velocity correction
        }

        solve turbulence;
    }
}
```

| # | Loop | Controlled by | Corrects |
|---|---|---|---|
| 1 | Time | `controlDict` | — advances physical time |
| 2 | Outer | `nOuterCorrectors` | nonlinearity |
| 3 | Inner (pressure) | `nCorrectors` | pressure–velocity coupling |
| 4 | Non-orthogonal | `nNonOrthogonalCorrectors` | mesh non-orthogonality |

The three inner loops are easy to conflate, but they correct three different
errors, which is why they are separate controls:

**Outer loop — nonlinearity.** The momentum equation is nonlinear: the
convection term transports velocity using a flux built from velocity itself. It
is linearised using the previous iteration's flux, so repeating the loop
re-linearises with an updated one. With `nOuterCorrectors 1` the equations are
solved once per time step with no nonlinear re-convergence, which requires a
small enough time step to be accurate.

**Inner loop — pressure–velocity coupling.** A single pressure solve gives a
velocity that satisfies continuity only approximately, because the operator used
to build the pressure equation was assembled from the velocity before
correction. A second corrector rebuilds and re-solves, tightening mass
conservation. Two is the usual choice.

**Non-orthogonal loop — mesh geometry.** On a non-orthogonal mesh the Laplacian
splits into an implicit part, which enters the matrix, and an explicit
correction, which goes to the source vector using the old pressure gradient.
Because that part lags, each extra corrector re-evaluates it with the updated
field. Zero is correct on an orthogonal mesh; one or two is typical otherwise.
This loop always runs `nNonOrthogonalCorrectors + 1` times.

This last point is the reason the setting is tied to the `snGradSchemes` entry
in `fvSchemes`: that entry decides how much non-orthogonal correction to apply,
and this one decides how many times to iterate it. Both respond to the same mesh
quality measure, and they are set in different files.

#### SIMPLE, PISO and PIMPLE are one algorithm

The three named algorithms are three settings of the same nest:

| Algorithm | Regime | Structure |
|---|---|---|
| **SIMPLE** | steady | no physical time; loop [1] *is* the iteration. One momentum and one pressure solve per iteration, heavily under-relaxed |
| **PISO** | transient | no outer loop; loop [2] runs once. Accuracy relies on a small time step. No relaxation |
| **PIMPLE** | transient | the full nest. Outer iterations allow a time step above the stability limit of PISO; relaxation applies to the outer loop |

In practice: **PIMPLE with `nOuterCorrectors 1` is PISO**, and PIMPLE with a
large `nOuterCorrectors` and strong relaxation behaves like SIMPLE applied
within each time step.

#### Why this dominates cost

The loops multiply. Pressure solves per time step is roughly

```
nOuterCorrectors x nCorrectors x (1 + nNonOrthogonalCorrectors)
```

and pressure is the expensive equation. Going from `1 x 2 x 1` to `3 x 2 x 2` is
a six-fold increase in linear-solve work per step — a far larger swing than any
individual solver parameter produces.

What it buys is stability at a larger time step. More outer correctors allow a
higher Courant number and therefore fewer steps, so the cost-optimal setting is
a genuine trade between work per step and number of steps. It cannot be chosen
from `fvSolution` alone; the time-step policy in `controlDict` is the other half
of the decision.

### 4.3 Compressible flow

`rhoSimpleFoam`, `rhoPimpleFoam` and `sonicFoam` keep the same outer structure
but differ in three ways that matter for what must be set.

**An energy equation joins the loop.** Each outer iteration now solves momentum,
then energy, then pressure:

```c
while (simple.loop())              // rhoSimpleFoam
{
    solve UEqn;
    solve EEqn;                    // <-- new: enthalpy or internal energy
    solve pEqn;                    // (or pcEqn if 'consistent' is set)
    turbulence->correct();
}
```

This means a solver block is needed for `h` or `e`, and the thermodynamic state
is updated from it each iteration. Density follows from pressure and temperature
through the equation of state rather than being solved for directly.

**Pressure and density are coupled, so the pressure equation changes form.** The
`transonic` switch selects between two formulations:

```c
if (transonic)
{
    // pressure is convected: an implicit div(phid, p) term enters the matrix
    ... + fvc::div(phiHbyA) + fvm::div(phid, p)
    pEqn.relax();                  // needed for diagonal dominance
}
else
{
    // subsonic: the same shape as the incompressible pressure equation
    ... + fvc::div(phiHbyA)
}
```

With `transonic yes` the pressure matrix acquires an implicit convection term.
This changes its structure from symmetric to asymmetric, which restricts which
linear solvers may be used for `p` — see §4.2. It also costs diagonal dominance,
which is why the code relaxes the pressure equation explicitly in that branch.

**Pressure limiting becomes available.** Compressible solvers read `pMin`/`pMax`
(or `pMinFactor`/`pMaxFactor`) from the solution dictionary and clip the
pressure field after each solve, as a guard against divergence during startup.
Incompressible solvers ignore these entirely. Covered in §5.6.

Otherwise the outer, inner and non-orthogonal loops behave exactly as in §3.2.

### 4.4 Heat transfer and conjugate heat transfer

**Buoyant flow** (`buoyantPimpleFoam`) is structurally a compressible solver: the
same nest, an energy equation in the loop, and pressure limiting available. The
one difference visible in `fvSolution` is that the pressure variable is `p_rgh`
— pressure minus the hydrostatic component — so solver blocks are named `p_rgh`
and `p_rghFinal` rather than `p` and `pFinal`. The total pressure `p` is
reconstructed afterwards and is not solved for.

**Conjugate heat transfer** (`chtMultiRegionFoam`) is genuinely different, and
is the one case where the structure above does not apply directly. The domain is
split into several mesh regions — fluid and solid — each with its own complete
`system/` directory and therefore its own `fvSolution`. The solver hand-rolls
the outer loop across regions:

```c
while (runTime.run())
{
    for (int oCorr=0; oCorr<nOuterCorr; ++oCorr)   // outer loop over ALL regions
    {
        forAll(fluidRegions, i) { solveFluid; }    // each fluid region in turn
        forAll(solidRegions, i) { solveSolid; }    // then each solid region
    }
}
```

Two consequences for the dictionaries:

- **Each region has its own `fvSolution`**, under
  `system/<regionName>/fvSolution`. There is no single file governing the case.
- **Fluid and solid regions need different entries.** A fluid region reads
  `nCorrectors`, `nNonOrthogonalCorrectors` and `momentumPredictor` from its
  `PIMPLE` dict, exactly as a normal compressible solver would. A solid region
  reads only `nNonOrthogonalCorrectors` — there is no flow in it, so there is
  no pressure–velocity coupling to correct and no momentum predictor to skip.

The per-region requirements are tabulated in §5.5.

---

## 5. `solvers`

The `solvers` dictionary gives each field a linear solver and its settings. This
section covers which blocks are needed, then each entry inside a block.

### 5.1 Which solver blocks are required

A block is required for every field the application solves implicitly. Omitting
one is a fatal error naming the missing field; including a spurious one is
harmless but confusing.

| Application | Required blocks | Notes |
|---|---|---|
| `icoFoam` | `p`, `pFinal`, `U` | laminar, no turbulence fields |
| `simpleFoam` | `p`, `U`, turbulence fields | steady — no `Final` blocks |
| `pimpleFoam` | `p`, `pFinal`, `U`, `UFinal`, turbulence (+`Final`) | transient |
| `potentialFoam` | `Phi` | potential-flow initialisation only |
| `rhoSimpleFoam` | `p`, `U`, `e` or `h`, turbulence | add `rho` if specified |
| `rhoPimpleFoam` | `p`, `pFinal`, `U`, `e`/`h`, turbulence (+`Final`) | |
| `sonicFoam` | `p`, `pFinal`, `U`, `e`, turbulence (+`Final`) | |
| `buoyantPimpleFoam` | `p_rgh`, `p_rghFinal`, `U`, `h`, turbulence (+`Final`) | `p_rgh`, not `p` |
| `chtMultiRegionFoam` (fluid region) | `p_rgh`, `p_rghFinal`, `U`, `h`, turbulence (+`Final`) | one file per region |
| `chtMultiRegionFoam` (solid region) | `h` or `e` | energy only |
| `interFoam` | `p_rgh`, `p_rghFinal`, `pcorr`, `alpha.<phase>`, `U`, turbulence | VoF |

"Turbulence fields" means whichever the chosen model transports: `k` and
`epsilon` for k-epsilon, `k` and `omega` for k-omega SST, `nuTilda` for
Spalart-Allmaras, and nothing for a laminar case.

#### Deciding what to keep

Tutorial files are usually copied and adapted, so the practical question is what
to strip and what to add:

1. **Start from the application.** Every implicitly solved field needs a block.
   If unsure, run the case — the error names the field it could not find
   settings for, so the list can be completed by iteration.
2. **Match the turbulence model.** Switching from k-epsilon to k-omega SST means
   `epsilon` is no longer solved and `omega` is. A regular expression like
   `"(U|k|epsilon|omega|nuTilda)"` covers every model at once and is the usual
   way to sidestep this; unused names in the expression are simply never matched.
3. **Add `Final` blocks only for transient runs.** PISO and PIMPLE look them up;
   steady SIMPLE runs never do, so a `pFinal` block in a `simpleFoam` case is
   dead text.
4. **Keep pressure separate.** Pressure almost always wants different settings
   from everything else, so the common arrangement is a dedicated `p` block plus
   one regular expression covering all remaining fields.
5. **Spurious blocks are harmless.** An unused block is never read. Leaving
   `epsilon` settings in a k-omega case costs nothing but can mislead a reader.

A typical transient arrangement in full:

```c
solvers
{
    p       { solver GAMG; smoother GaussSeidel; tolerance 1e-06; relTol 0.01; }
    pFinal  { $p; relTol 0; }

    "(U|k|omega)"      { solver smoothSolver; smoother symGaussSeidel;
                         tolerance 1e-07; relTol 0.1; }
    "(U|k|omega)Final" { $U; relTol 0; }
}
```

### 5.2 `solver` — choosing the algorithm

The first entry in every block. The available choices:

| Solver | Matrix | Description |
|---|---|---|
| `GAMG` | either | Geometric-agglomerated algebraic multigrid. Solves on a hierarchy of progressively coarser meshes, which makes it very efficient for the elliptic pressure equation on large meshes. Usually the fastest choice for pressure |
| `PCG` | symmetric | Preconditioned conjugate gradient. The classical Krylov method for symmetric systems |
| `PBiCG` | asymmetric | Preconditioned bi-conjugate gradient |
| `PBiCGStab` | either | Stabilised bi-conjugate gradient. Robust and the standard choice for velocity, turbulence and energy |
| `smoothSolver` | either | Applies a smoother repeatedly with a convergence check. Cheap and effective for convection-dominated equations |
| `diagonal` | — | Direct solve for diagonal-only systems, e.g. explicitly assembled equations |
| `PPCG`, `PPCR` | symmetric | Pipelined variants that reduce MPI synchronisation at high core counts |
| `FPCG` | symmetric | Flexible PCG, allowing a varying preconditioner |

**Why pressure is treated differently.** The pressure equation is elliptic: a
change anywhere affects the solution everywhere, so information must propagate
across the whole domain. Methods that work by local updates need many iterations
to achieve that, which is precisely what multigrid avoids by moving the problem
to coarse meshes where the domain is only a few cells across. The other
equations are convection-dominated, their influence is largely local, and
cheaper methods suffice. Pressure also typically dominates total run time, which
is why it receives the most attention.

#### Symmetric and asymmetric matrices

The table above restricts some solvers by matrix type, so it is worth knowing
which is which. OpenFOAM stores a matrix as a diagonal plus off-diagonal
coefficients per face, and calls it symmetric when the two directions of each
face coupling are equal, so only one is stored.

Which one arises follows from the terms in the equation:

| Term | Contributes | Result |
|---|---|---|
| Time derivative `ddt` | diagonal only | symmetric |
| Diffusion `laplacian` | one off-diagonal per face | **symmetric** |
| Convection `div` | both off-diagonals, differing by the face flux | **asymmetric** |

Physically: diffusion has no preferred direction, so cell A influences B exactly
as B influences A. Convection carries information downstream, so the two
directions differ. The practical rule:

> **Pure diffusion gives a symmetric matrix. Any implicit convection gives an
> asymmetric one.**

Applied per field:

| Field | Matrix | Reason |
|---|---|---|
| `p`, `p_rgh`, `pcorr` | **symmetric** | the pressure equation's only implicit term is a Laplacian; its convection term is explicit and goes to the source vector |
| `p` with `transonic yes` | **asymmetric** | an implicit `div(phid, p)` term is added |
| `U` | asymmetric | implicit convection |
| `k`, `epsilon`, `omega`, `nuTilda` | asymmetric | implicit convection |
| `h`, `e`, `T` | asymmetric | implicit convection |

Choosing a solver registered only for the other type is a fatal error.
Specifically, `PCG` and the `DIC` preconditioner and smoother are symmetric-only,
so they are valid for pressure in an incompressible or subsonic case but not for
velocity, and not for pressure in a transonic one. `GAMG`, `PBiCGStab` and the
`GaussSeidel` smoother are registered for both and are always safe. This is why
transonic cases are typically seen using `GAMG` with `GaussSeidel` for pressure
rather than the more usual `PCG` with `DIC`.

### 5.3 Parameters required by each solver

Beyond `solver` itself, which entries are needed depends on which solver was
chosen:

| Solver | Required | Optional | Not applicable |
|---|---|---|---|
| `GAMG` | `smoother` | `nPreSweeps`, `nPostSweeps`, `nFinestSweeps`, `nCellsInCoarsestLevel`, `mergeLevels`, `agglomerator`, `cacheAgglomeration`, `directSolveCoarsest`, `interpolateCorrection`, `scaleCorrection` | `preconditioner` |
| `PCG`, `PBiCG`, `PBiCGStab`, `FPCG`, `PPCG`, `PPCR` | `preconditioner` | — | `smoother` |
| `smoothSolver` | `smoother` | `nSweeps` | `preconditioner` |
| `diagonal` | — | — | both |

`tolerance`, `relTol`, `minIter` and `maxIter` apply to all of them and are
covered in §5.5.

#### Preconditioners

Used by the Krylov solvers. A preconditioner transforms the system into one that
converges in fewer iterations, at the cost of some work per iteration.

| Preconditioner | Matrix | Notes |
|---|---|---|
| `DIC` | symmetric | Diagonal incomplete Cholesky. The standard partner for `PCG` on pressure |
| `DILU` | asymmetric | Diagonal incomplete LU. The standard partner for `PBiCGStab` |
| `FDIC` | symmetric | Faster DIC; caches reciprocals, trading memory for speed |
| `GAMG` | either | Multigrid used as a preconditioner rather than as the solver |
| `diagonal` | either | Jacobi. Very cheap, weak |
| `none` | either | No preconditioning |

#### Smoothers

Used by `GAMG` and by `smoothSolver`. A **smoother** is a cheap iterative scheme
run for a fixed number of sweeps to improve an estimate, with no convergence
test of its own — that is what distinguishes it from a solver.

The name is literal. Simple relaxation schemes remove sharp, cell-to-cell error
very effectively, because each update only consults immediate neighbours, but
they are poor at smooth, long-wavelength error, which would take as many sweeps
as there are cells to propagate across the domain. They therefore do not solve;
they smooth, leaving a smooth error behind.

Multigrid turns that into a strategy: smooth on the fine mesh to remove the
rough error, then transfer what remains to a coarser mesh where it looks rough
again, and repeat. Every error scale is handled on the level where the smoother
is efficient. This is why `GAMG` requires a `smoother` entry.

The second use is `smoothSolver`, where the smoother is applied repeatedly with
a residual check between batches, making it a solver in its own right. This
works well for velocity, turbulence and energy, whose matrices are strongly
diagonally dominant and whose errors are largely local. It is a poor choice for
pressure, whose global coupling produces exactly the long-wavelength error a
smoother cannot clear.

| Smoother | Matrix | Notes |
|---|---|---|
| `GaussSeidel` | either | Robust general-purpose choice |
| `symGaussSeidel` | either | Forward and backward sweep each pass. More effective per sweep at roughly twice the cost; common for velocity |
| `nonBlockingGaussSeidel` | either | Overlaps halo exchange with interior computation in parallel |
| `DIC` | symmetric | Incomplete Cholesky; typically best for pressure with GAMG |
| `DICGaussSeidel` | symmetric | A DIC sweep followed by Gauss-Seidel |
| `FDIC` | symmetric | Faster DIC |
| `DILU` | asymmetric | The asymmetric counterpart of DIC |
| `DILUGaussSeidel` | asymmetric | DILU followed by Gauss-Seidel |

One parallel caveat: Gauss-Seidel is inherently sequential, since each update
uses already-updated neighbours. That cannot hold across processor boundaries,
so OpenFOAM treats them as Jacobi, using values from the previous sweep. Results
are therefore not exactly independent of the decomposition, and iteration counts
can shift slightly with the number of ranks.

#### GAMG parameters

| Entry | Default | Meaning |
|---|---|---|
| `smoother` | *(required)* | The smoother applied at each level |
| `nPreSweeps` | `0` | Smoothing sweeps before moving to a coarser level |
| `preSweepsLevelMultiplier` | `1` | Increase in pre-sweeps per level |
| `maxPreSweeps` | `4` | Cap on pre-sweeps |
| `nPostSweeps` | `2` | Smoothing sweeps after returning to a finer level |
| `postSweepsLevelMultiplier` | `1` | Increase in post-sweeps per level |
| `maxPostSweeps` | `4` | Cap on post-sweeps |
| `nFinestSweeps` | `2` | Sweeps on the finest level |
| `nCellsInCoarsestLevel` | `10` | Coarsening stops here; sets the number of levels |
| `agglomerator` | `faceAreaPair` | The algorithm used to merge cells |
| `mergeLevels` | `1` | Agglomeration levels merged at once |
| `cacheAgglomeration` | `true` | Reuse the cell hierarchy between solves |
| `directSolveCoarsest` | `false` | Solve the coarsest level directly |
| `interpolateCorrection` | `false` | Interpolate the correction from coarse to fine |
| `scaleCorrection` | `true` if symmetric | Scale the coarse correction before applying |

Two of these matter most in practice:

- **`nCellsInCoarsestLevel`** sets how deep the hierarchy goes. Too large and the
  coarsest solve is expensive; too small and there are many levels, each adding
  communication. It is a **per-process** count: coarsening stops when the total
  coarse cells fall below `nProcs × nCellsInCoarsestLevel`, so the same value
  produces a different depth at a different core count. The default of `10` is
  often too small for large parallel runs.
- **`cacheAgglomeration`** is nearly free on a static mesh and should be left on.
  It must be reconsidered for moving or adaptively refined meshes, where the
  hierarchy becomes invalid.

### 5.4 How the residual is calculated

`tolerance` and `relTol` are compared against a normalised residual, so it is
worth knowing what that number is before setting targets for it.

Given the system `A x = b`, the residual field is the usual one:

$$ \mathbf{r} = \mathbf{b} - A\mathbf{x} $$

It is reduced to a scalar by an L1 norm — the sum of magnitudes over all cells,
globally reduced across processors — and divided by a normalisation factor:

$$ \text{res} = \frac{\sum_i \left| b_i - (A\mathbf{x})_i \right|}{n_f} $$

The normalisation factor is what makes the number comparable between different
fields and different cases. Writing $\bar{x}$ for the domain-average solution
and $A\mathbf{1}$ for the row sums of the matrix:

$$ n_f = \sum_i \Big( \big| (A\mathbf{x})_i - (A\mathbf{1})_i\bar{x} \big| + \big| b_i - (A\mathbf{1})_i\bar{x} \big| \Big) + \varepsilon $$

The term $(A\mathbf{1})_i\bar{x}$ is what the operator would produce if the field
were uniform at its mean value, so the factor measures how far the current
solution and the source are from that trivial state. Dividing by it makes the
residual dimensionless.

Two consequences:

- **It is scale-invariant.** Multiplying the whole system by a constant leaves
  the residual unchanged, which is why `1e-6` is a meaningful target for
  pressure in pascals and for a turbulence quantity in entirely different units.
- **A nearly uniform field is ill-conditioned.** As the factor approaches zero
  the small term $\varepsilon$ dominates, which is why fields that are
  identically zero — turbulence quantities before the flow develops, for
  instance — can report meaningless residuals.

#### Where the initial residual comes from

The initial residual is computed **before any iteration**, using the field left
over from the previous solve:

$$ r_\text{initial} = \frac{\sum_i \left| b_i - (A\mathbf{x}_\text{old})_i \right|}{n_f} $$

If `A` and `b` never changed, this would be tiny — the previous solve drove it
below the tolerance, and `x_old` is that converged answer. It is not tiny,
because **`A` and `b` are rebuilt before each solve**. The initial residual is
therefore not a statement about how well the last solve went. It measures
something more useful:

> How wrong is the previous answer for the **new** system?

That is why it is the number to watch for overall convergence, and why
convergence plots use it. When the initial residual stops falling, the system has
stopped changing between solves — which is what convergence means.

#### What changes in the pressure system

The pressure equation is assembled in `pEqn.H` as

```cpp
fvScalarMatrix pEqn
(
    fvm::laplacian(rAtU(), p) == fvc::div(phiHbyA)
);
```

so the two sides come from:

| | Built from | Meaning |
|---|---|---|
| **`A`** | `rAtU`, i.e. `1/UEqn.A()` | the reciprocal of the momentum equation's **diagonal**, divided by cell volume |
| **`b`** | `div(phiHbyA)`, where `phiHbyA = flux(rAU*UEqn.H())` | the divergence of the **provisional flux** — the flux the velocity field would have if pressure did nothing |

Both come from the momentum matrix, which is reassembled every time velocity
changes. Specifically:

- **`A` changes** because `UEqn.A()` is the momentum diagonal, which contains the
  convection coefficients. Those are built from `phi`, which is built from `U`.
  A new velocity field gives new convection coefficients and therefore a
  different pressure Laplacian. The turbulent viscosity `nuEff` feeds in too, so
  the matrix also moves as turbulence develops.
- **`b` changes much more.** `UEqn.H()` is the off-diagonal contributions times
  the *current neighbouring velocities*, plus the source. The right-hand side is
  the divergence of the resulting provisional flux, so it directly measures **how
  much mass the current velocity field fails to conserve**. That is what the
  pressure solve exists to fix.

The source term is the dominant effect. `b` is essentially a continuity error
measure, and it is large whenever the velocity field has just been updated
without a corresponding pressure correction.

#### The cycle, concretely

Within one time step:

1. Momentum is solved with the old pressure, giving a velocity that satisfies
   momentum but **not** continuity.
2. That velocity builds `phiHbyA`, whose divergence is non-zero — the new `b`.
3. The pressure solve finds the `p` that makes it divergence-free.
4. Velocity is corrected: `U = HbyA - rAtU*grad(p)`, and `phi` is updated.
5. If another corrector or outer iteration follows, momentum is reassembled with
   the corrected velocity, and the cycle repeats with a new `A` and `b`.

At the next time step, the time-derivative term also changes, since `ddt`
references the field at the previous time. So even a perfectly converged step
produces a fresh system at the next one.

This is visible in the log. Within a single time step the initial residual for
pressure collapses as the outer iterations converge:

```
PIMPLE: iteration 1   Initial residual = 0.0048239659   iters 6
PIMPLE: iteration 2   Initial residual = 0.0016826414   iters 6
PIMPLE: iteration 3   Initial residual = 0.00014044507  iters 4
PIMPLE: iteration 4   Initial residual = 4.8810971e-05  iters 3
PIMPLE: iteration 5   Initial residual = 1.8637628e-05  iters 2
```

Each solve starts closer than the last because velocity is converging, so `b` —
the continuity error — is shrinking. Iteration counts fall with it.

Across time steps, the *first* solve of each step behaves quite differently:

```
Time = 4.0005   Initial residual = 0.0043460552
Time = 4.0010   Initial residual = 0.0041053556
Time = 4.0015   Initial residual = 0.0048239659
Time = 4.0020   Initial residual = 0.0045839545
Time = 4.0025   Initial residual = 0.0031123693
```

It does not decrease. Each new time step advances the flow, so the momentum
equation changes, the provisional flux is again not divergence-free, and the
first pressure solve of the step starts from a comparable error every time. For a
statistically steady flow this value stays roughly constant indefinitely — it is
the size of the change one time step makes, not a measure of convergence.

The two patterns answer different questions: **within** a step, the initial
residual shows the outer iteration converging; **across** steps, it shows how much
the flow is changing per step. In a **steady** (SIMPLE) run there is no inner
structure, so the across-iteration sequence is the convergence history, and it is
that sequence which should fall steadily toward `residualControl`.

### 5.5 `tolerance`, `relTol`, `minIter`, `maxIter`

These four apply to every solver:

| Entry | Default | Meaning |
|---|---|---|
| `tolerance` | `1e-6` | Absolute target for the residual above |
| `relTol` | `0` | Stop once the residual has fallen by this factor relative to the start of this solve |
| `minIter` | `0` | Force at least this many iterations |
| `maxIter` | `1000` | Stop after this many regardless |

All are optional, so an omitted `relTol` means zero — solve to the absolute
tolerance — which is the strict default rather than a loose one.

A solve stops when **any** of these holds:

$$ r_\text{final} < \texttt{tolerance} \quad\lor\quad r_\text{final} < \texttt{relTol}\cdot r_\text{initial} \quad\lor\quad n_\text{iter} \ge \texttt{maxIter} $$

unless `minIter` has not yet been reached, which overrides all of them. The
criteria are also checked before the first iteration, so a solve that is already
converged on entry exits with zero iterations.

**`tolerance`** is the only criterion that guarantees a given solution quality;
`relTol` guarantees only an improvement. Setting it below solver precision wastes
work — in double precision the practical floor is around `1e-12`, below which the
solver grinds against round-off and hits `maxIter` every step.

**`relTol`** has three properties that are easy to misread:

1. **It resets on every solve.** The reference is the residual at the start of
   *this* solve, not a global target. As the outer iteration converges, each
   linear solve starts closer and does correspondingly less work.
2. **`relTol 0` disables it**, forcing convergence to the absolute tolerance.
3. **The looser criterion wins**, since they are OR-ed. With `tolerance 1e-6` and
   `relTol 0.01`, a solve starting at `1e-3` stops at `1e-5`, not `1e-6`.

**`maxIter`** deserves particular attention because **reaching it is not an error
and produces no warning**. The loop simply exits and the run continues with an
unconverged field. Detecting it means watching for a final residual that stays
above the tolerance, or an iteration count pinned at the maximum, step after
step. This is the mechanism behind a whole class of runs that produce wrong
results without ever crashing.

**`minIter`** is rarely needed. Its legitimate uses are working around a
misleadingly small initial residual and forcing uniform work per solve when
benchmarking.

### 5.6 Loose intermediate solves and the `Final` suffix

The reason `relTol` exists is that intermediate solves should not be
over-solved. Inside an outer iteration the matrix is itself an approximation,
assembled from the previous iteration's fields. Solving it to ten decimal places
when it is only accurate to two is wasted effort: the extra digits are digits of
the wrong system.

The standard arrangement is therefore:

```c
p       { solver GAMG; tolerance 1e-06; relTol 0.01; }   // intermediate: loose
pFinal  { $p; relTol 0; }                                // last solve: tight
```

Intermediate correctors stop after a two-decade reduction, and only the solve
whose result is carried forward is driven to the absolute tolerance.

**When `Final` is used.** The last solve of each outer iteration looks up
`<field>Final`. By default this happens on the last inner iteration of *every*
outer iteration, not only the last one; setting `finalOnLastPimpleIterOnly yes`
restricts it to the final outer iteration alone.

**Steady-state runs have no `Final` blocks.** Every SIMPLE iteration is an
intermediate one, so a loose `relTol` of 0.01 to 0.1 applies throughout, and
overall convergence is governed by `residualControl` rather than by the linear
tolerance.

Typical values, as convention rather than requirement:

| Context | `tolerance` | `relTol` |
|---|---|---|
| `p` intermediate (PISO/PIMPLE) | `1e-6` | `0.01`–`0.05` |
| `pFinal` | `1e-6` | `0` |
| `p` steady (SIMPLE) | `1e-6`–`1e-8` | `0.01`–`0.1` |
| `U`, `k`, `epsilon` intermediate | `1e-7`–`1e-8` | `0.1` |
| `U`, `k`, `epsilon` final | `1e-7`–`1e-8` | `0` |

Momentum and turbulence take a tighter absolute tolerance but a looser `relTol`
than pressure: they are cheap to solve, so the absolute figure costs little,
whereas pressure is expensive and benefits most from stopping early.

### 5.7 Reading the solver output

Every solve prints one line. A real excerpt from a `pimpleFoam` run, showing one
complete time step:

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
smoothSolver:  Solving for Ux, Initial residual = 9.8708156e-10, Final residual = 9.8708156e-10, No Iterations 0
GAMG:  Solving for p, Initial residual = 1.8637628e-05, Final residual = 5.2892539e-07, No Iterations 2
PIMPLE: converged in 5 iterations
ExecutionTime = 0.37 s  ClockTime = 0 s
```

Reading this line by line:

- **The solver name** is the preconditioner or smoother concatenated with the
  solver, so `GAMG` here and `DICPCG` in a `PCG`-with-`DIC` case.
- **Initial residual** is computed before any iteration of this solve, using the
  incoming field. It measures how wrong the previous iteration's answer is for
  the newly assembled matrix, which makes it the number to watch for overall
  convergence — it is what convergence plots show.
- **Final residual** is the value after the solve finished. It only confirms that
  the linear system met its tolerance.
- **No Iterations** is how many iterations that took.

Several things in this excerpt illustrate points made above:

- **`No Iterations 0`** on the velocity solves from iteration 2 onwards. The
  initial residual already satisfies the criteria on entry, so the solver returns
  immediately — note that initial and final residual are identical on those
  lines. This is normal, not a failure.
- **The initial residual for `p` falls across outer iterations** — `4.8e-3`, then
  `1.7e-3`, down to `1.9e-5` — while the final residual stays near `5e-7` each
  time. That is exactly the intended behaviour: each outer iteration starts
  closer to the answer, and the fixed `relTol` therefore asks for less work.
  Pressure iterations correspondingly drop from 6 to 2.
- **`PIMPLE: converged in 5 iterations`** means the `residualControl` criteria in
  the `PIMPLE` dictionary were met, so the outer loop exited early rather than
  running its full `nOuterCorrectors`.
- **Continuity errors** printed after each pressure solve report how well mass is
  conserved. A growing cumulative value indicates a problem.

A run whose final residuals are tiny every step but whose initial residuals stop
falling is converging its linear systems but not its physics.

---

## 6. Solution control

The second block controls the iteration structure. Its name matches the
algorithm the application uses. Entries common to more than one are defined once
in §5.1 and referred to by name afterwards.

### 6.1 Common entries

| Entry | Default | Meaning |
|---|---|---|
| `nNonOrthogonalCorrectors` | `0` | Extra pressure solves per corrector to iterate the explicit non-orthogonality correction. The loop runs this many times plus one. Set from mesh quality: `0` for an orthogonal mesh, `1`–`2` otherwise |
| `momentumPredictor` | `yes` | Whether to solve the momentum equation before the pressure equation. Often disabled for low-Reynolds-number or strongly buoyant flows, where the predictor is a poor guess |
| `consistent` | `no` | Selects the SIMPLEC variant, which allows much more aggressive relaxation and often converges in fewer iterations |
| `transonic` | `no` | Selects the compressible formulation in which pressure is convected. Changes the pressure matrix to asymmetric |
| `residualControl` | *(none)* | Convergence thresholds that stop the iteration early — see below |
| `pMin`, `pMax`, `pMinFactor`, `pMaxFactor` | *(off)* | Pressure limiting, compressible and buoyant solvers only — see §5.6 |

#### `residualControl`

Sets thresholds on the **initial** residuals, which is what makes it a test of
the nonlinear iteration rather than of the linear solve. Its meaning differs
between steady and transient:

**In `SIMPLE`**, it is a set of absolute thresholds. When every listed field's
initial residual falls below its threshold, the run stops — before `endTime` if
convergence comes first:

```c
residualControl
{
    p               1e-4;
    U               1e-4;
    "(k|epsilon)"   1e-4;
}
```

If it is not set, a steady run always uses the full `endTime` regardless of
whether it converged long before. This is a genuine and commonly missed saving.

**In `PIMPLE`**, it terminates the outer loop within each time step, and takes
both an absolute and a relative tolerance:

```c
residualControl
{
    "(U|k|epsilon)" { tolerance 1e-5; relTol 0; }
    p               { tolerance 1e-4; relTol 0; }
}
```

This is what produced the `PIMPLE: converged in 5 iterations` line in §5.7. It
only has effect when `nOuterCorrectors` is greater than one.

### 6.2 `SIMPLE` — steady-state incompressible

Used by `simpleFoam`, `potentialFoam` and similar.

```c
SIMPLE
{
    nNonOrthogonalCorrectors 0;
    consistent               no;
    residualControl
    {
        p               1e-4;
        U               1e-4;
        "(k|epsilon)"   1e-4;
    }
}
```

| Entry | Default | Notes |
|---|---|---|
| `nNonOrthogonalCorrectors` | `0` | as §5.1 |
| `consistent` | `no` | `yes` gives SIMPLEC; see the relaxation note in §6 |
| `residualControl` | *(none)* | absolute thresholds; stops the run |
| `momentumPredictor` | `yes` | rarely changed here |

There are no corrector counts, because a steady iteration solves each equation
once per pass and relies on relaxation for stability. Relaxation factors are
therefore mandatory in practice for SIMPLE — without them it will usually
diverge.

### 6.3 `PISO` — transient, non-iterative

Used by `icoFoam` and older transient solvers.

```c
PISO
{
    nCorrectors              2;
    nNonOrthogonalCorrectors 0;
}
```

| Entry | Default | Notes |
|---|---|---|
| `nCorrectors` | `1` | pressure correctors per time step; `2` is usual |
| `nNonOrthogonalCorrectors` | `0` | as §5.1 |
| `momentumPredictor` | `yes` | as §5.1 |

PISO has no outer loop, so there is no nonlinear re-convergence within a time
step. Accuracy depends on keeping the Courant number below about one, and
relaxation is not used.

### 6.4 `PIMPLE` — transient, iterative

Used by `pimpleFoam`, `rhoPimpleFoam`, `buoyantPimpleFoam`, `interFoam` and most
modern transient solvers.

```c
PIMPLE
{
    nOuterCorrectors         2;
    nCorrectors              1;
    nNonOrthogonalCorrectors 0;
    momentumPredictor        yes;
    turbOnFinalIterOnly      yes;
    residualControl { ... }
}
```

| Entry | Default | Notes |
|---|---|---|
| `nOuterCorrectors` | `1` | outer loops per time step. `1` makes PIMPLE behave exactly as PISO |
| `nCorrectors` | `1` | inner pressure correctors per outer loop |
| `nNonOrthogonalCorrectors` | `0` | as §5.1 |
| `momentumPredictor` | `yes` | as §5.1 |
| `turbOnFinalIterOnly` | `yes` | solve turbulence only on the final outer iteration, saving work |
| `finalOnLastPimpleIterOnly` | `no` | if `yes`, the `Final` solver settings apply only on the last outer iteration rather than on the last inner iteration of each |
| `consistent` | `no` | as §5.1 |
| `residualControl` | *(none)* | relative or absolute; ends the outer loop early |

For compressible applications (`rhoPimpleFoam`, `sonicFoam`) the same entries
apply, with `transonic` added. For buoyant applications
(`buoyantPimpleFoam`) the same entries apply, plus the pressure limiting of §5.6.

### 6.5 `chtMultiRegionFoam` — per-region control

Conjugate heat transfer has **one `fvSolution` per region**, under
`system/<regionName>/`, and the requirements differ between fluid and solid.
The top-level `system/fvSolution` carries only the overall `PIMPLE` block that
sets `nOuterCorrectors` for the coupled loop across regions.

| Location | Block | Entries read |
|---|---|---|
| `system/fvSolution` | `PIMPLE` | `nOuterCorrectors` |
| `system/<fluid>/fvSolution` | `PIMPLE` | `nCorrectors`, `nNonOrthogonalCorrectors`, `momentumPredictor`, `frozenFlow` |
| `system/<solid>/fvSolution` | `PIMPLE` | `nNonOrthogonalCorrectors` only |

A solid region has no flow, so there is no pressure–velocity coupling to correct
and no momentum predictor to control; only the non-orthogonal correction of its
energy equation applies. Setting `nCorrectors` in a solid region's dictionary
has no effect.

`frozenFlow yes` in a fluid region solves energy only, holding the flow fixed.
This is useful when the velocity field has converged and only the thermal
solution is still developing.

### 6.6 Pressure limiting

Read by compressible and buoyant solvers — `rhoSimpleFoam`, `rhoPimpleFoam`,
`buoyantPimpleFoam`, `chtMultiRegionFoam`. Incompressible solvers ignore these
entries entirely, since pressure there is defined only up to a constant.

```c
PIMPLE
{
    ...
    pMinFactor      0.5;
    pMaxFactor      2;
}
```

The purpose is to clip the pressure field after each solve as a guard against
divergence during startup. It is a hard clip, not relaxation, and every time it
fires it prints a line:

```
pressureControl: p max 1.2e+06
```

A log full of those lines means the case is struggling, not that the limits are
working well.

There are two ways to specify the bounds:

| Entry | Meaning |
|---|---|
| `pMin`, `pMax` | absolute bounds, in the units of pressure |
| `pMinFactor`, `pMaxFactor` | multipliers on a reference pressure taken from the boundary conditions |

The reference is the extreme pressure over all patches that fix a value, so
`pMinFactor 0.5` with `pMaxFactor 2` allows pressure between half and twice the
fixed boundary pressure — a deliberately wide bracket that catches only genuine
blow-up.

**The factor forms require a fixed-value pressure patch.** If no boundary fixes
pressure — a fully closed domain, or all-`zeroGradient` pressure conditions — the
reference cannot be computed and the run stops with a fatal error asking for
absolute `pMin`/`pMax` instead. Closed-volume cases must use the absolute form.

Older cases may specify `rhoMin`/`rhoMax`, which infer pressure bounds via
density. These still work but emit a deprecation warning recommending the
pressure forms.

One subtlety for buoyant cases: the equation solved is for `p_rgh`, but the limit
is applied to the reconstructed total pressure `p` after the hydrostatic part is
added back. The bounds are therefore on absolute pressure, and the reference
comes from the `p` boundary field, not `p_rgh`.

Because a clip is a non-physical modification of the field, limits that bind at
convergence rather than only during startup mean the converged result is not the
solution of the original equations. They are a startup aid, and if they are still
firing late in a run the underlying instability is what needs attention.

---

## 7. `relaxationFactors`

Under-relaxation damps the change applied each iteration, trading convergence
rate for stability. There are two kinds, and the distinction is real:

```c
relaxationFactors
{
    fields
    {
        p               0.3;
    }
    equations
    {
        U               0.7;
        "(k|epsilon)"   0.7;
    }
}
```

**`fields`** relaxes the field *after* it is solved, blending the new solution
with the old:

$$ \phi = \phi_\text{old} + \alpha\left(\phi_\text{new} - \phi_\text{old}\right) $$

This is used for pressure.

**`equations`** relaxes the *matrix* before solving, by increasing the diagonal
and moving the balance to the source term. This makes the system more diagonally
dominant, so it also makes the linear solve easier and changes iteration counts,
not only outer convergence. This is used for momentum, turbulence and energy.

A factor of `1` means no relaxation. Smaller is more stable and slower.

#### When relaxation matters

| Algorithm | Role of relaxation |
|---|---|
| **SIMPLE** | **Essential.** A steady iteration has no time derivative to limit the change per step, so relaxation is the only thing preventing divergence. Classic values are `p` 0.3 and `U` 0.7, which should roughly sum to one |
| **SIMPLE with `consistent yes`** (SIMPLEC) | Much higher values are possible, typically `p` around 1 and `U` around 0.9, which is the main reason to enable it |
| **PIMPLE with `nOuterCorrectors > 1`** | Useful. Relaxation applies to the outer iterations and stabilises large time steps. Commonly around 0.7 for the intermediate iterations |
| **PIMPLE with `nOuterCorrectors 1`**, and **PISO** | Should be `1`, i.e. none. There is no outer iteration to converge, so under-relaxing simply corrupts the time accuracy of the result |

For transient runs it is common to write the relaxation so the final outer
iteration is unrelaxed, matching the `Final` convention in the solvers block:

```c
relaxationFactors
{
    equations
    {
        ".*"       0.7;
        ".*Final"  1;
    }
}
```

Relaxation is also the classic place where the cost-optimal setting sits close to
the divergence cliff: too aggressive and the run fails outright, so it is usually
tuned upward cautiously from a known-stable value.
