# Input map: everything that could enter the model

What goes into the classifier, what was considered and deferred, and why.
Mapped in full before narrowing, the same way the whole GAMG parameter
space was mapped before fixing the config menu — see
`gamg_parameter_space.md`.

## A. Graph — node features (nodes = matrix rows = cells)

| feature | source | in this test? |
|---|---|---|
| `alpha/(alpha+1)`, `alpha = |A_ii| / sum_j |A_ij|` | dumped matrix (`diag.txt`, `upper.txt`) | **YES** — the Tang et al. feature |
| `is_boundary`, `is_inlet`, `is_wall`, `is_outlet`, `is_symmetry/empty` | `polyMesh/boundary` + `0/U`, `0/p` BC types | **YES** — see rationale below |
| `U_bc_magnitude` (inlet speed on that cell; 0 for interior cells) | `0/U` boundaryField | **YES** |
| `p_bc_fixed` (0/1) | `0/p` boundaryField | **YES** |
| `A_ii` raw diagonal, normalized | dumped matrix | deferred |
| `cellVolume / mean(cellVolume)` | `checkMesh -writeAllFields` | deferred |
| `aspectRatio`, `nonOrthoAngle`, `skewness`, `cellVolumeRatio` | `checkMesh -writeAllFields` (0.24s on 12k cells) | deferred |
| `wallDistance / domain size` | `checkMesh -writeAllFields` | deferred |
| `cellShapes` (hex/tet/prism) | `checkMesh -writeAllFields` | deferred |
| cell coordinates (x, y, z) | `polyMesh/points` | **NO** — see below |

### Why BC types are node features, not scalars (verified against `pEqn.H`)

`simpleFoam/pEqn.H` assembles:

```cpp
fvScalarMatrix pEqn( fvm::laplacian(rAtU(), p) == fvc::div(phiHbyA) );
```

- `fvm::laplacian(rAtU(), p)` is **implicit** -> this *is* the matrix.
  Coefficients are geometry x `rAtU`, where `rAtU = 1/UEqn.A()` (the
  momentum-equation diagonal).
- `fvc::div(phiHbyA)` is **explicit** -> right-hand side only. All
  velocity/flux information lives here, not in the matrix.

At `t=0` with `internalField = (0 0 0)` (a "dead start" — see below),
`UEqn.A()` still carries viscous and under-relaxation terms but has
near-zero convective contribution, so `rAtU` is close to spatially constant
and the matrix is close to a pure geometric Laplacian.

**Consequently:** pressure boundary conditions *are* encoded in the matrix
(a `fixedValue` patch alters that cell's diagonal; `zeroGradient` drops
out entirely; `setReference` pins a floating reference cell). Velocity
boundary conditions are **not** — the matrix has no way to know where the
inlet is or how fast it is. (There is minor leakage via
`constrainPressure`/`constrainHbyA`, but it only affects `p`'s own boundary
values, not interior matrix coefficients.)

**And scalar aggregates cannot substitute for this.** A summary like
"inlet area = 0.02 m^2" says *how much* boundary of each type exists, not
**where** it sits relative to the rest of the geometry — and position is
what actually drives the physics: an inlet two cells from a wall behaves
nothing like one a hundred cells away, yet both could have the identical
scalar summary. BC *labels attached to boundary nodes* are spatial data
that exist even on a zero field, and message passing is exactly the
mechanism that turns "I am 3 cells from a 10 m/s inlet" into a useful
feature. This matches `CLAUDE.md` §4.2's stated design — *"boundary faces
as typed nodes in the same graph... unifies mesh and BCs into one
object"* — reached independently here from the physics of what's in the
matrix.

### Why one graph, not a second GNN for velocity

A separate GNN over the velocity field was considered and rejected. At
`t=0` the interior `U` field is uniformly zero (see the dead-start note
below), so there is no spatial pattern for a second network to
message-pass over — the only velocity information available at t0 is the
handful of boundary values, which attach naturally as extra node features
on the *existing* pressure graph instead. Reasons to prefer one network:

- Pressure and velocity equations share the **same mesh connectivity**, so
  a second GNN over the identical topology duplicates work.
- A single network can correlate a pressure-BC fact with a nearby
  velocity-BC fact directly; two separate encoders could only combine that
  information *after* pooling has already discarded spatial detail.
- Two 5-layer GNNs trained on ~20 cases will overfit harder than one.

Revisit this only if a future version uses a **non-trivial initial field**
(`potentialFoam`, `mapFields` from a coarse run — `CLAUDE.md` §4.6), which
would give the interior velocity field real spatial structure worth a
dedicated encoder.

### On the "dead start" (zero initial field) — why it doesn't gut the input

A zero-init field (`U = 0`, `p = 0` in the interior) does **not** strip the
matrix of useful content. With `A_ij ~ |Sf|/|d|` and
`A_ii = -sum_j A_ij + BC terms`, a purely geometric Laplacian already
encodes face area, cell-centre distance, non-orthogonality (via the
`Sf . d` projection), grading asymmetry, connectivity, and pressure
boundary-condition structure.

**Correction from Step 0 (measured, see `step0_report.md`):** the claim that
`alpha_i = |A_ii| / sum_j |A_ij|` is "a direct row-conditioning measure" was
tested against a real dump and does not hold. For an interior row of a pure
discrete Laplacian, `A_ii = -sum_j A_ij` exactly, so `alpha_i = 1` identically
regardless of cell size, aspect ratio, or grading — a 3x expansion-ratio
distortion (aspect ratio 8.1 -> 18.3, verified via `checkMesh`) left `alpha`'s
spread unchanged (in fact very slightly smaller). Only a boundary term that
perturbs `A_ii` without a matching off-diagonal (a `fixedValue` BC) breaks the
identity, and only at the rows it directly touches (57 of 12,225 on
pitzDaily). **`alpha` is a boundary-condition-adjacency signal, not a
conditioning signal** — likely close to redundant with the `p_bc_fixed` node
feature above, not a substitute for mesh-quality features. The conditioning
signal that moves with grading was found instead in the **edge** feature
(`A_ij` itself, and a per-row max/min-neighbour-coefficient ratio) — see
`step0_report.md` section 3.

What a zero field *does* lose is the convective/flux contribution (the
developed flow's distortion of the coefficients) and, as established
above, all velocity-BC information from the matrix itself — which is
exactly the gap the node-level BC features close.

**Net effect:** a zero-init matrix graph (+ BC node features) is strictly
*more* informative than a mesh graph alone, and strictly *less*
informative than a matrix taken from a developed flow. It is a sound
input for this test, not a compromise that invalidates it.

## B. Graph — edge features (edges = off-diagonal nonzeros = internal faces)

| feature | source | in this test? |
|---|---|---|
| `A_ij` off-diagonal coefficient | dumped matrix (`upper.txt`) | **YES** — the Tang et al. feature |
| face area, normalized | `polyMesh` geometry | deferred |
| face non-orthogonality angle | computed from `polyMesh` | deferred |
| cell-centre distance, normalized | computed from `polyMesh` | deferred |

`checkMesh` writes `nonOrthoAngle`, `skewness`, `faceWeight` as
**volScalarField** (cell-count sized) — OpenFOAM has already collapsed
per-face values to a per-cell maximum. Genuine per-face edge features must
be computed directly from `points`/`faces`/`owner`/`neighbour`, not read
off a `checkMesh` output field.

## C. Scalar / physics path — in scope

Carries only **genuinely global** quantities: those with no meaningful
"where" to them, so nothing is lost by aggregating them into a single
number. Anything spatial belongs on the graph (section A) instead.

| input | source | verified this session | in this test? |
|---|---|---|---|
| Reynolds number, `Re = U*L/nu` | BC velocity + `nu` + mesh geometry | see note below | **YES** |
| `nu` | `constant/transportProperties` | spans 1e-06 to 1 across `simpleFoam` tutorials (6 orders of magnitude) | **YES** — strongly discriminative |
| 2D vs 3D (`empty` patch present) | `0/p` BC types | `empty` patch present on 3 of 14 surveyed cases | **YES** — changes max node degree 4 vs 6 |
| `nCells`, `nFaces`, `nInternalFaces` | `polyMesh/owner` header `note` line | free, exact, no computation needed | **YES** — explicit scale variable per `CLAUDE.md` §4.1 |
| turbulence model / `simulationType` | `constant/turbulenceProperties` | `RAS` on pitzDaily | logged; near-constant in this corpus |
| core count | `decomposeParDict` | — | **NO** — serial only, held fixed |
| solver application | `controlDict` | — | **NO** — `simpleFoam` only |
| Mach number, phase fraction, species | — | — | **NO** — incompressible only |

### Reynolds number comes from the boundary conditions, not the initial field

Verified on `pitzDaily`: `0/U` has `internalField uniform (0 0 0)` (a true
dead start) while the `inlet` patch's `boundaryField` entry carries
`uniform (10 0 0)`. **The velocity scale exists only in the boundary
condition.** So "physics inputs" and "boundary conditions" turn out not to
be two separate concerns — on a dead-start case, the BCs *are* where the
physics comes from.

**Length scale rule: inlet hydraulic diameter**, `L = 4*A_inlet/P_inlet`,
computed from the inlet patch's face geometry in `polyMesh`. This needs a
documented fallback, because a patch survey of the 16 `incompressible/
simpleFoam` tutorials found not every case has a usable inlet:

| situation | example cases | rule |
|---|---|---|
| named `inlet` patch exists | 12 of 16 (`pitzDaily`, `airFoil2D`, `squareBend`, `T3A`, `windAroundBuildings`, ...) | `L = 4*A_inlet/P_inlet`; `U` from that patch's BC value |
| no inlet, external flow | `motorBike` (patches: `outlet`, `lowerWall`, `motorBikeGroup`) | use the freestream patch supplying `U`; record `L_source = freestream` |
| no through-flow (rotation-driven) | `mixerVessel2D` (rotor/stator), `rotatingCylinders` (innerWall/outerWall) | **excluded from this test** — needs a rotational Reynolds number (tip speed), a different definition entirely |
| no `0/U` present | `bump2D`, `turbulentFlatPlate` | check `0.orig/`; exclude if genuinely absent |

Record `L`, `U_ref`, the source patch, and `L_source` in every dataset row
so a case with a differently-defined Reynolds number can never be silently
mixed in with the rest.

### BC type vocabulary is small — fine, because types live on nodes now

Measured across the `incompressible/simpleFoam` tutorials: `p` has 3
distinct BC types (`zeroGradient` x7, `empty` x3, `fixedValue` x2); `U` has
5 (`noSlip` x6, `empty` x3, `zeroGradient` x2, `fixedValue` x1,
`timeVaryingMappedFixedValue` x1). As a case-level scalar histogram this
would be nearly constant across 20 cases and contribute almost nothing —
one more reason the type information belongs on graph nodes rather than in
the scalar path. As **per-node labels**, the same small vocabulary is
informative, because what actually varies between cases is not *which*
types appear but **where they sit relative to each other and to the
geometry** — exactly what message passing is for. A 5-type one-hot is
ample; no need for a larger vocabulary.

## Scope: incompressible only

Deliberate, and a genuine simplification rather than a shortcut. It buys:
one solver family (`simpleFoam`), no Mach number, no energy equation, no
phase fraction, a single **symmetric** pressure matrix, and one
dimensionless group (`Re`) that actually matters. A general-purpose
version needs a variable-length physics vector spanning
compressible/multiphase/reacting cases (`CLAUDE.md` §4.3) — a
substantially harder representation problem, correctly deferred past a
mechanism test.

## Graph features stay pure-Tang (within the graph path)

Beyond the BC node features above (which are additions to Tang et al., not
present in the paper), mesh-quality features from `checkMesh` are
deliberately **deferred**, not folded in on day one. Reasoning: if mesh
features are added immediately and the model beats the baseline, there is
no way to tell whether the **matrix itself** contributed anything — which
is the entire justification for writing a custom dump solver in the first
place. Mesh-feature enrichment is experiment two, evaluated against this
one.

## Why cell coordinates are excluded

`research/mesh_using_GNN/ideas.md` lists raw coordinates as a starting
point for node features. They are deliberately excluded here: raw
`(x, y, z)` makes the model translation- and scale-dependent, so identical
geometry translated by 10 m would embed differently. Geometry should enter
only through **relative** quantities (face areas, cell-centre distances,
angles), which is what the matrix and BC features above already provide.
This is a deliberate departure from `ideas.md`, recorded here rather than
silently dropped.

## Constants that must be held fixed across the dataset

Per `CLAUDE.md` §8's warning that labels collected without recording the
initial state are confounded: **initial field** (`0/` exactly as shipped
by the tutorial, no `potentialFoam` or other pre-init), **core count**
(serial throughout), **solver** (`simpleFoam` only), **convergence
criterion** (one fixed rule across all runs), and **machine** (this dev
box). Record all five explicitly in every dataset row, even though they
don't vary in this test — so a later test that *does* vary one of them
can tell its data apart from this run's.
