# Scale-invariance report: does the config ranking transfer across mesh size?

Answers `CLAUDE.md` §8's **first listed risk**, the one it says to *"test
first"*:

> *"Does cost-optimality transfer across the cost/scale gap at all? …the
> **ranking** of settings by cost may not be scale-invariant… If the ranking
> does not hold across scales, transfer fails regardless of descriptor
> quality."*

## Experimental design

The pitzDaily refinement ladder (`refine_mesh.py`): the **same geometry, same
boundary conditions, same Reynolds number**, with only the `blockMeshDict`
division counts scaled. Verified by assertion that `vertices`, `scale`, and
all grading entries are byte-identical across the ladder, so cell count is
the *only* thing that varies. This is a cleaner test than comparing
pitzDaily to squareBend, where geometry and Re would confound the size
effect.

| factor | cells | ratio to baseline |
|---|---|---|
| 0.5 | 3,093 | 0.25x |
| 1.0 | 12,225 | 1.00x (baseline) |
| 1.5 | 27,395 | 2.24x |
| 2.0 | 48,900 | 4.00x |
| 3.0 | 110,025 | 9.00x |

8 GAMG configs, chosen to span the high-impact axes and to include values
suiting *small* meshes (`nCellsInCoarsestLevel` 2, 10) and *large* ones
(200, 500), so a size-dependent ranking would be visible if it existed.

Metric: **total pressure-solve iterations**, which are exact and
deterministic, hence valid to collect on a contended machine. (Timings from
this sweep are not interpreted — see "Why iteration counts are the wrong
target" below.)

## Result 1: the ranking DOES largely transfer across size

Spearman rank correlation of config cost between size pairs:

| sizes | rho |
|---|---|
| 3,093 vs 12,225 | +0.958 |
| 3,093 vs 27,395 | +0.958 |
| 3,093 vs 48,900 | +0.850 |
| 3,093 vs 110,025 | +0.922 |
| 12,225 vs 27,395 | **+1.000** |
| 12,225 vs 48,900 | +0.929 |
| 12,225 vs 110,025 | +0.976 |
| 27,395 vs 48,900 | +0.929 |
| 27,395 vs 110,025 | +0.976 |
| 48,900 vs 110,025 | +0.976 |

**Median rho ~0.96 over a 36x size range** (3,093 -> 110,025 cells, all 5
sizes x 8 configs complete). A cheap 3k-cell case predicts the config
ranking on a 110k-cell case well. This is the **positive** result the
cheap→expensive bet needed, and it de-risks §8's first-listed risk
substantially.

The weakest pair is 3,093 vs 48,900 (0.850); notably 3,093 vs 110,025 is
*higher* (0.922), so this is not a clean monotone decay with size distance —
with only 8 configs, individual rho values carry meaningful sampling noise
and should not be over-read. The honest summary is "uniformly high, ~0.85
and above across a 36x range".

**Caveat on extrapolation:** the stated deployment target is 50M cells,
roughly **450x beyond this ladder's top**. Nothing here tests that gap.

## Result 2: a size x config interaction exists (good — it justifies `nCells` as an input)

Relative cost vs the OpenFOAM default:

| config | 3,093 | 12,225 | 27,395 | 48,900 | 110,025 | spread |
|---|---|---|---|---|---|---|
| `DICGaussSeidel` + `c200` | 0.60 | 0.44 | 0.45 | 0.52 | 0.47 | 0.17 |
| `DIC` (c10) | 0.61 | 0.47 | 0.47 | 0.53 | 0.51 | 0.14 |
| `c500` | 1.00 | 0.95 | 0.96 | **0.91** | 0.93 | 0.09 |
| `nPostSweeps=4` | 0.97 | 0.94 | 0.93 | 0.94 | 0.94 | 0.04 |
| `c200` | 1.01 | 0.99 | 0.96 | **0.92** | 0.96 | 0.08 |
| **default** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| `c2` | 1.04 | 1.01 | 1.04 | 1.04 | 1.02 | 0.04 |
| `nPostSweeps=0` | 1.43 | 1.34 | 1.41 | **1.51** | 1.35 | 0.18 |

**Full cost range: 0.44x to 1.51x — a 3.4x spread between best and worst.**

Trends worth noting, both physically sensible:

- **`c200` and `c500` improve as the mesh grows** (1.01 -> 0.92, 1.00 ->
  0.91): a larger coarsest level is wasteful on a small mesh but pays off on
  a big one, since it avoids over-coarsening.
- **`nPostSweeps=0` gets *worse* with size** (1.43 -> 1.51): skipping
  post-smoothing hurts more when there are more levels to propagate error
  through.

This is exactly the size-dependence `CLAUDE.md` §4.1 requires `nCells` to be
an **explicit scalar input** for — *"the model should learn scale dependence,
not be confused by it."* The effect is real but modest (~10% swings), not
dominant.

## Result 3: the argmax is stable on this ladder — but that is NOT the same as "nothing to learn"

**First, a correction of an earlier reading of this data.** An initial draft
of this report treated "same winner at every size" as near-fatal to the
project premise. That conflated two different questions:

- *Does the **argmax** move across sizes?* — No, not on this one geometry.
- *Is there **structure worth learning**?* — **Yes, substantial.**

The relative-cost spread across the 8 configs runs **0.44 to 1.51, a 3.4x
range**. That is a large, learnable signal regardless of where the argmax
sits. And the ordering is not trivial — configs interleave differently at
different sizes.

`nCellsInCoarsestLevel` in particular behaves exactly as a
size-interacting parameter should, holding the smoother fixed at
`GaussSeidel`:

| `nCellsInCoarsestLevel` | 3,093 | 12,225 | 27,395 | 48,900 | 110,025 |
|---|---|---|---|---|---|
| 2 | 1.04 | 1.01 | 1.04 | 1.04 | 1.02 |
| 10 (default) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 200 | 1.01 | 0.99 | 0.96 | **0.92** | 0.96 |
| 500 | 1.00 | 0.95 | 0.96 | **0.91** | 0.93 |

A larger coarsest level helps progressively more as the mesh grows, and the
ranking *among these four flips* between 3k (where 10 and 500 tie) and 49k
(where 500 clearly wins). `nPostSweeps` is a second independent axis with
real effect (0.94 at 4 sweeps vs 1.35-1.51 at 0 sweeps).

**Consequence for the architecture choice:** a *classifier* would indeed
struggle on this ladder — its label is constant across all five sizes, so
the entire ladder collapses to one training example. The *cost regressor*
gets 40 richly-varying training rows from exactly the same solves. This is
an independent argument for the switch made in
`cost_regressor_design.md`.

### The stable argmax, stated plainly

`DICGaussSeidel` + `c200` is #1 at all five sizes, with `DIC` (c10) a near
tie at every one (0.60/0.61, 0.44/0.47, 0.45/0.47, 0.52/0.53, 0.47/0.51).

So *if* the only thing a model ever had to output were the argmax over this
particular 8-config menu on this particular geometry, a fixed rule would
match it. That is a real caution for the **classifier-with-a-fixed-menu**
framing and for §9.1's majority baseline — but it is a statement about
pitzDaily and about this small menu, not about the method.

### Three reasons the stable argmax is not a verdict on the premise

1. **One geometry.** The entire ladder is pitzDaily. Case-to-case variation
   is most likely to live *across geometries* — different BC configurations,
   aspect ratios, flow features, stiffness. That test has not been run, and
   it is the one that actually decides the question.
2. **Only 8 hand-picked configs.** They were chosen to span axes, not to be
   mutually competitive. A denser sample around the winning DIC-family
   region might well show *which* DIC variant wins varying by case.
3. **These are iteration counts, which have been shown to mislead** — see
   below. The time-based ranking may differ, and could reshuffle the winner.

## Why iteration counts are the wrong optimization target

Measured on pitzDaily (12k) with OpenFOAM's built-in `profiling` isolating
`fvMatrix::solve.p`:

| config | p iterations | p-solve time |
|---|---|---|
| default (`GaussSeidel`, c10) | 1316 | 1.172s |
| `DICGaussSeidel` + `c200` | **573 (-56%)** | **1.025s (-13%)** |

A **56% cut in iterations bought only a 13% cut in pressure-solve time** —
so a `DICGaussSeidel` iteration costs roughly **2.4x** a `GaussSeidel` one.
Optimizing iteration count would have claimed a 2.3x speedup where the real
gain is 1.15x, and could pick an outright wrong winner.

This confirms the concern that different algorithms take different amounts
of time per iteration, and settles the cost-function question: **the target
must be time-based, not iteration-based.**

## Method note: use OpenFOAM's built-in profiling

Adding to `system/controlDict`:

```
profiling
{
    active  true;
    cpuInfo true;
}
```

produces `<time>/uniform/profiling` containing **per-field** solve timers,
because `fvScalarMatrix.C:75` registers the trigger as
`addProfiling(solve, "fvMatrix::solve.", regionName, psi_.name())`:

```
fvMatrix::solve.p        calls 281   totalTime 1.12299
fvMatrix::solve.U        calls 281   totalTime 1.04287
fvMatrix::solve.epsilon  calls 281   totalTime 0.29881
fvMatrix::solve.k        calls 281   totalTime 0.36797
```

This isolates the pressure solve without any custom instrumentation (stock
OpenFOAM; no solver modification needed) and is now wired into
`run_case.py`.

**Why isolating it matters:** at default settings the pressure solve was
only **1.12s of a 3.63s run (31%)** on an idle machine. That dilution is why
a deliberately-bad GAMG config moved *total* wall clock by just 5% while
moving pressure iterations by 36%. Targeting `fvMatrix::solve.p` removes the
dilution and should roughly triple the usable signal.

## Bugs found and fixed during this sweep

1. **Divergence false positive (critical).** The first divergence regex
   matched OpenFOAM's own banner *"trapFpe: Floating point exception
   trapping enabled"*, flagging **every** run as diverged — including
   cleanly converged ones. Would have silently marked the whole dataset
   unusable. Fixed with narrow patterns; regression-tested in both
   directions by `test_parse_log.py`.
2. **Timeout handler crash.** On `subprocess.TimeoutExpired`, stdout/stderr
   come back as **bytes** even with `text=True`, so concatenating raised
   `can't concat str to bytes` — losing **7 of 8 runs at the largest mesh
   size**. Fixed by decoding each part individually.

Both were caught by assertions/smoke tests rather than by runs visibly
failing, which is the pattern worth keeping: a silent data-corruption bug is
far more costly here than a crash.

## Cost data point for campaign sizing

At 110,025 cells under 15-way parallel contention, one run took **538s** —
against ~4s for the 12k baseline run when serial. The 600s timeout was too
tight and caused the failures above. Per-solve cost is highly sensitive to
both mesh size and machine contention, so campaign sizing must be done on a
quiet machine.

## What to do next

1. **Vary geometry, not just size.** This is the decisive test for Result 3.
   If different geometries prefer different configs, the premise holds; if
   `DICGaussSeidel`+`c200` wins everywhere, it does not.
2. **Re-rank by isolated pressure-solve time on an idle machine**, since
   iteration-based rankings are demonstrably not a proxy for time.
3. **Sample the config space more densely** around the DIC-family winners,
   where the interesting discrimination is likely to be.
