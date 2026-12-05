# Mesh distortion: mechanisms and rules

How the dataset's mesh variants are generated, what each mechanism does and
does not vary, and — importantly — **what disqualifies a mesh** (which is
narrower than it first appears).

## The objective this serves

> Find the best solver settings **for the mesh the user hands you** — not to
> improve the mesh.

That framing drives every rule below. Users routinely hand over meshes that
`checkMesh` complains about. A model trained only on clean meshes would be
useless exactly when it is most needed, so badly-conditioned meshes are
**training targets, not rejects**.

## Three distortion axes

Each preserves the domain geometry and the physics scalars (`Re`, `L`, `nu`),
so any change in the optimal-config label is attributable to the numerics
alone. That is the controlled variation the experiment needs.

| axis | mechanism | geometry | cell count | Re / L | what it varies |
|---|---|---|---|---|---|
| **conditioning (grading)** | multiply the `expansionRatio` (3rd element of `simpleGrading`/`edgeGrading` tuples) in `blockMeshDict`, re-run `blockMesh` | identical | identical | identical | cell-size distribution, aspect ratio, expansion ratio |
| **scale** | edit the `hex (...) (nx ny nz)` division counts, re-run `blockMesh` | identical | **changes** | identical | cell count — the §8 cheap→expensive axis |
| **non-orthogonality (jitter)** | randomly perturb **interior** points in `constant/polyMesh/points`, boundary points frozen | identical | identical | identical | non-orthogonality, skewness (what grading cannot reach) |

### Why point *scaling* was considered and REJECTED

`transformPoints -scale "(1 4 1)"` was the original proposal. It is **not
used**, because it changes the geometry itself — a 4x y-stretch of pitzDaily
is not "pitzDaily with worse cells", it is a different backward-facing step
with a different step height, expansion ratio and recirculation length. Worse,
it changes the inlet hydraulic diameter, so `L` and therefore `Re` change too.
A variant differing from its parent in geometry *and* conditioning *and* Re is
confounded: if a config wins, there is no way to attribute it. Dropped.

### Grading semantics (verified from source)

`gradingDescriptor.H` defines the three grading parameters as:

- `blockFraction` — the fraction of the block the section occupies
- `nDivFraction` — the fraction of the block's divisions allocated to the section
- `expansionRatio` — "the ratio of end-size / start-size for the section"

Only `expansionRatio` is edited. `blockFraction` (domain extent) and
`nDivFraction` (cell allocation) are left untouched, which is what keeps
geometry and cell count fixed.

Practical notes:
- 13 of 16 `incompressible/simpleFoam` tutorials have a `blockMeshDict`; all
  of those already contain `simpleGrading` entries, so the knob exists
  everywhere it matters. `motorBike` (snappyHexMesh) cannot be graded this
  way and can only use the scale and jitter axes.
- Grading entry counts vary from 1 to 17 per case (multi-block). pitzDaily
  mixes `simpleGrading (a b c)`, multi-grading lists, and `edgeGrading`
  (12 entries), with values behind **variables** (`$posY`, `$negY`, `$posYR`).
  For such cases, editing the **variable definitions** is cleaner than editing
  each block entry — one edit propagates to every block referencing it.
- **Limitation:** a graded hex mesh is still orthogonal. Grading varies
  aspect/expansion ratio but *not* non-orthogonality — hence the jitter axis.

### Jitter mechanics

Perturb interior points only; boundary points must not move or the geometry
changes.

Two candidate scalings for the perturbation magnitude, **to be compared
empirically** (see calibration below):

1. **Domain-relative** (as originally proposed): displacement drawn from
   `eps * (Lx, Ly, Lz) * U[-1,1]^3`, where `Lx = max(x) - min(x)` etc.
   Dimensionless and unit-agnostic (pitzDaily is in mm with `scale 0.001`;
   other cases are in metres).
2. **Local-cell-size-relative**: displacement drawn from
   `eps * h_i * U[-1,1]^3`, where `h_i` is the cube root of the mean volume of
   cells touching point `i`.

Why (2) probably matters: what makes a cell degenerate is the perturbation
relative to **local** cell size, not to the whole domain. In a graded mesh,
cell sizes vary by large factors, so one global `eps` can be harmless in the
coarse region and destroy cells in the fine region. Option (2) makes `eps`
uniformly meaningful everywhere.

Implementation notes:
- **No stock utility does this.** `transformPoints` applies a *uniform*
  transform and has no per-point random displacement or freeze mask, so this
  requires a small script that rewrites `constant/polyMesh/points` directly.
- **2D cases need care.** On a 2D case every point lies on the `empty`
  front/back patches, so a naive "freeze all boundary points" rule freezes
  *everything* and the jitter becomes a no-op. For 2D, freeze only the
  out-of-plane component and allow in-plane movement.
- **Reproducibility:** seed per `(case, axis, eps, replicate)` and record the
  seed in the dataset row, so any mesh can be regenerated exactly.

## What disqualifies a mesh — `checkMesh` is NOT the gate

**A `checkMesh` failure does not mean the case cannot run.** `checkMesh` is a
conservative quality *report*: a mesh with some high-aspect or
high-non-orthogonality cells gets flagged, and `simpleFoam` will often solve
it without complaint. Meshes in that band are the **most valuable** training
data, because they are what real users actually bring.

The include/exclude decision is made by **the solver's behaviour**, not by
`checkMesh`:

| outcome | include? | label |
|---|---|---|
| `checkMesh` OK, solver converges | yes | normal cost label |
| **`checkMesh` FAILS, solver converges** | **yes — the valuable band** | normal cost label |
| **solver diverges for _some_ configs, converges for others** | **yes — the most informative case of all** | diverging configs get label 0 |
| solver diverges for *every* config | no — no signal, all configs equally bad | logged, excluded |
| geometrically invalid (inverted / negative-volume cells) | no — OpenFOAM aborts on read | logged, excluded |

The third row is the ideal case for this experiment: a mesh where the config
choice decides between converging and diverging is maximally discriminative,
which is exactly what the classifier should learn. Divergence labels are a
feature here, not a nuisance (cf. `CLAUDE.md` §8's "censored labels").

Negative cell volume is the genuine hard floor — such a mesh is not a valid
discretization at all.

## Calibrating `eps`

The `eps` ladder is chosen from measurement, not guessed. For one case, sweep
`eps` over e.g. `{0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4}` and record, per
`eps`:

- `checkMesh` metrics — max/avg non-orthogonality, max skewness, max aspect
  ratio, min cell volume, and whether any cell is inverted (**recorded as
  distortion metadata, not used as a gate**)
- whether the solver actually runs and converges (**this** is what sets the
  usable upper limit)

Target a spread spanning clean -> realistically bad -> just past where
convergence starts breaking, rather than maximal badness. Per `CLAUDE.md` §8:
*"Distortion should aim toward the target regime, not toward maximal
'badness' — pathologies that never occur in real high-quality meshes waste
capacity and mislead."*

**Cost note:** because the usable upper limit is defined by solver behaviour
rather than by `checkMesh`, `eps` calibration requires solver runs, not just
mesh utilities. Fold it into the Step 3 compute budget; it is not free.

## Known limitation: random != realistic

Jitter produces *statistically random* non-orthogonality. Real bad meshes have
*structured* pathologies — a botched snappyHexMesh boundary layer, slivers
along a curved wall, a bad decomposition of a thin gap. Random jitter is a
reasonable way to get conditioning variety, but it is **not the same
distribution** as real-world bad meshes. Recorded as a limitation rather than
claimed as representative coverage; it bears directly on `CLAUDE.md` §8's
coverage risk.
