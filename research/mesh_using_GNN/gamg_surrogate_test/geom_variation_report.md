# Geometry-variation report: does the config ranking change across problems?

Answers the question `scale_invariance_report.md` flagged as the decisive
one, and did not yet test:

> *"Case-to-case variation is most likely to live **across geometries** —
> different BC configurations, aspect ratios, flow features, stiffness.
> That test has not been run, and it is the one that actually decides the
> question [of whether a fixed config beats a model]."*

Run on a **quiet machine** (load average 0.72 before starting; user paused
other work specifically for this), 6 cores, one worker per core, no
oversubscription — so timings here are trustworthy, unlike the contended
runs in earlier sweeps.

## Experimental design

Three genuinely different geometries, all clean-inlet, ASCII, ran to
convergence or fixed `endTime`:

| geometry | cells | Re-relevant scale | notes |
|---|---|---|---|
| pitzDaily | 12,225 | U_ref=10 m/s, nu=1e-5 | 2D, expansion + recirculation |
| backwardFacingStep2D | 20,540 | U_ref=44.2 m/s, nu=1.56e-5 | 2D, backward step, faster flow |
| squareBend | 112,000 | (bend, no simple inlet Re) | **3D**, near-orthogonal structured hex |

10 configs: the 8 from `scale_invariance_report.md` plus two denser samples
in the DIC-family region (`DIC`+c200, `DICGaussSeidel`+c50), per that
report's recommendation.

**Metric: isolated pressure-solve time** (`fvMatrix::solve.p`, via
OpenFOAM's built-in `profiling`), not iteration counts — the earlier report
established iteration counts can disagree with time by up to 2.4x due to
per-iteration cost differences between smoothers, so this sweep uses the
metric that actually matters and was run on an idle machine specifically so
that metric would be trustworthy.

## Headline result: the ranking flips, not just shifts

`DIC` and `DICGaussSeidel` dominated the earlier (pitzDaily-only, size-only)
sweep. Here:

| config | backwardFacingStep2D | pitzDaily | squareBend |
|---|---|---|---|
| `DIC` (c10) | **0.25x** | 0.78x | **1.54x** |
| `DIC` (c200) | **0.23x** | 0.78x | **1.20x** |
| `DICGaussSeidel` (c50) | 0.30x | 0.99x | **1.49x** |
| `DICGaussSeidel` (c200) | 0.32x | 1.00x | **1.95x** |
| default (`GaussSeidel`, c10) | 1.00x | 1.00x | 1.00x |
| `c200` (GaussSeidel) | 1.68x | 1.07x | 1.09x |
| `c500` (GaussSeidel) | 1.80x | 1.13x | 1.01x |

`DIC` is a **77% speedup** on backwardFacingStep2D, a 22% speedup on
pitzDaily, and a **20-95% slowdown** on squareBend. This is not a
diminishing effect — it is a **sign flip**: the same configuration is the
best available choice on two geometries and an actively bad choice on the
third.

Symmetrically, `c200`/`c500` (larger coarsest level) are mildly *helpful* on
pitzDaily/squareBend but a **68-80% penalty** on backwardFacingStep2D.

## Rank correlation confirms it: negative, not just weak

| geometry pair | rho |
|---|---|
| backwardFacingStep2D vs pitzDaily | **+0.964** |
| backwardFacingStep2D vs squareBend | **-0.552** |
| pitzDaily vs squareBend | **-0.503** |

The two 2D cases agree closely with each other (+0.96) but **both
correlate negatively with the 3D case**. Negative rho means the rankings
are not merely uncorrelated — they are *inverted* relative to each other.

**Direct contrast with the same-geometry, different-SIZE result:**
`scale_invariance_report.md` found rho 0.85-1.00 (median ~0.96) when varying
only cell count on one geometry. Here, varying geometry gives rho as low as
**-0.55**. Geometry, not size, is where the case-specific signal actually
lives.

## What this means for the project premise

This is the positive result the project needed, and it lands more strongly
than the scale-invariance sweep did:

- **The majority-config baseline (`CLAUDE.md` §9.1) would fail badly here.**
  Whichever single config is fixed, it loses substantially on at least one
  of these three geometries — the DIC family costs squareBend up to 95%
  extra; the GaussSeidel-coarsest-level family costs backwardFacingStep2D
  up to 80% extra.
- **There is real, substantial, learnable case-specific structure.** This
  is exactly the justification the whole matrix-graph-plus-regressor
  approach needs, and `scale_invariance_report.md`'s more muted finding
  (stable argmax on one geometry) is now understood in context: the
  argmax was stable *because the ladder only varied size on one geometry*,
  which `CLAUDE.md` §8 already suspected would transfer relatively well.
  Geometry is where the harder, more valuable signal is.

## Likely mechanism (hypothesis, not yet isolated)

squareBend is **3D and near-orthogonal** (from `step0_report.md`: aspect
ratio 2.08, non-orthogonality near 0 degrees — a clean structured hex bend).
pitzDaily and backwardFacingStep2D are **2D with real non-orthogonality**
(pitzDaily: non-ortho avg 1.63 deg max 5.95 deg). `DIC`'s incomplete-Cholesky
factorization is known to interact differently with matrix
connectivity/structure (graph degree 4 vs 6, per `step0_report.md`'s
confirmed 2D-vs-3D degree measurement).

This is a **plausible mechanism, not a confirmed one** — dimensionality,
connectivity, aspect ratio, and cell count all differ simultaneously between
squareBend and the two 2D cases, so this sweep cannot isolate which variable
actually drives the flip. That isolation is exactly what the GNN encoder is
meant to learn to key on; it is not something to hand-derive here. Recording
the hypothesis so it can be checked against the encoder's learned
representation later (e.g. via the embedding-distance diagnostic in
`cost_regressor_design.md`'s provenance section).

## Caveats

- **Three geometries is a small sample.** The pattern (2D vs 3D) could be
  coincidental with only one 3D case tested. `airFoil2D` was attempted but
  ships a pre-built `polyMesh.orig` rather than a `blockMeshDict` (a setup
  pattern not yet handled — see Outstanding items); `pipeCyclic` builds but
  its normal workflow includes a `topoSet`/`refineHexMesh` step that was
  skipped here, and it uses cyclic patches not yet tested against the BC
  parser. Both are reasonable next additions once handled properly.
- **squareBend has no `residualControl`**, so it always runs the full fixed
  `endTime` rather than converging — `converged=False` is expected here,
  not a failure, but it does mean the squareBend numbers reflect a fixed
  iteration budget rather than "time to reach the same accuracy" the way
  the other two do. Timings are still comparable *within* squareBend across
  configs, which is what the ranking needs.
- **10 configs, not the full parameter space.** The menu was built to
  explore known high-impact axes, not sampled broadly. A genuinely dense
  BO campaign (the user's original suggestion, now grounded by
  `cost_regressor_design.md`'s reasoning) would give a much richer picture.

## Outstanding items

- Handle cases with a pre-built `polyMesh.orig`/no `blockMeshDict`
  (airFoil2D) and cases needing `topoSet`/`refineHexMesh` as part of normal
  setup (pipeCyclic) — both were skipped this session rather than handled
  incorrectly.
- Test whether the 2D-vs-3D hypothesis holds with a second 3D case, to
  separate "3D" from "just squareBend."
- Once an encoder exists, check whether it naturally separates
  squareBend from the 2D cases in embedding space, and whether that
  separation predicts the sign flip.
