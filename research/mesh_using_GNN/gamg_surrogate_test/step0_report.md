# Step 0 report: dump-tool validation and premise check

Run on: pitzDaily (`incompressible/simpleFoam`), 12,225 cells, 24,170 internal
faces, 2D. Resource cap: 6 cores (`taskset -c 0,1,2,3,4,5`), `nice -19`.
`blockMesh` 0.14s, `checkMesh` <0.2s, `simpleFoamDump -dumpPMatrix` ~1s each.

## 1. A real bug found and fixed: `pEqn.diag()` excludes boundary contributions

**First dump attempt used `pEqn.diag()` directly.** Result on pitzDaily:
`alpha_i = |A_ii|/sum|A_ij|` was **exactly 1.0000 for all 12,225 rows**
(std = 0.0000000), and row sums of the assembled matrix were ~0 everywhere
(< 1.4e-10). That is the exact signature of a pure, unweighted geometric
Laplacian with **zero boundary-condition information** — contradicting
`input_map.md`'s claim that "pressure BCs are in the matrix ... `fixedValue`
alters that cell's diagonal."

**Root cause (verified from source, `fvMatrix.C`/`gaussLaplacianScheme.C`):**
`fvMatrix` stores boundary contributions in separate `internalCoeffs()` /
`boundaryCoeffs()` arrays, set up at construction by the discretization
scheme. These are **not** folded into `diag()` automatically — that fold-in
happens later, inside `.solve()`, via the (protected) `addBoundaryDiag()`.
Dumping `pEqn.diag()` right after construction, as the first version of
`dumpPMatrix.H` did, captures the matrix *before* that fold-in.

**Fix:** use the public `fvMatrix::D()` accessor instead of `diag()` directly.
`D()` does exactly what's needed — copies `diag()`, adds the boundary
contribution via `addCmptAvBoundaryDiag()`, returns the result — and it is
OpenFOAM's own sanctioned "give me the real diagonal" call. (An intermediate
attempt called the protected `addBoundaryDiag()` directly from
`dumpPMatrix.H`; this does not compile — protected members are inaccessible
outside the class. `D()` is the correct public route.)

**After the fix:** `alpha` is no longer an exact constant
(std = 0.001068, was 0.0000000), and exactly 57 of 12,225 rows have a
perturbed diagonal — consistent with pitzDaily's `fixedValue` outlet patch
and its immediate neighbours. `dumpPMatrix.H` and `simpleFoamDump.C` in this
folder reflect the fix; both diag.txt and the summary stats now use `D()`,
kept consistent so they cannot silently disagree.

## 2. Matrix structure: confirmed as expected

- `nRows=12225`, `nFaces=24170` — matches the mesh exactly (verified against
  `polyMesh/owner` header `note`, as in earlier session measurements).
- `symmetric=1` — confirmed, as expected for the incompressible pEqn
  (`fvm::laplacian` only, no convective/asymmetric term).
- Degree distribution from the dumped addressing: min 2, max 4, mean 3.954 —
  matches the polyMesh-based measurement from earlier this session exactly.
- `nnz_estimate = nRows + 2*nFaces = 60565`, `avgNonZeroPerRow = 3.954`.

## 3. The premise check: does `alpha` carry mesh-conditioning signal?

This is the finding that matters most, and it is more nuanced than "fixed,
works now."

**Test:** built a second mesh — pitzDaily with every grading `expansionRatio`
scaled 3x via `grade_mesh.py` (geometry and cell count provably unchanged;
see `distortion.md`). `checkMesh` confirms the distortion did something real:
max aspect ratio rose from **8.14 to 18.27**; non-orthogonality barely moved
(5.95 to 5.92, as expected — grading does not touch orthogonality). Dumped
the matrix on this variant the same way.

**Result:** `alpha`'s spread did **not** increase on the more-distorted mesh
— it slightly *decreased* (std 0.001068 -> 0.000615, a 0.6x ratio) — and
**exactly the same 57 rows** deviate from 1.0 in both meshes, same threshold,
same count.

**Conclusion: on this matrix, `alpha` is purely a boundary-condition
indicator, not a mesh-quality/conditioning indicator.** This is expected
once stated algebraically: for an interior row of a pure discrete Laplacian,
`A_ii = -sum_j A_ij` exactly, so `alpha_i = 1` identically regardless of
cell size, aspect ratio, or grading — stretching a cell scales diagonal and
off-diagonals by the same geometric factor, so the *ratio* is invariant.
Only a boundary term that perturbs `A_ii` without a matching off-diagonal
(exactly what a `fixedValue` BC does, via `internalCoeffs`) breaks that
identity, and only at the rows it directly touches.

**Consequence for the input map:** `alpha` is likely close to redundant with
the `p_bc_fixed` node feature already planned (a soft, distance-weighted
version of the same hard 0/1 flag) — not useless, but its unique
contribution beyond BC-adjacency is probably small. `input_map.md`'s claim
that `alpha` is "closer to what governs solver difficulty than skewness"
needs qualifying: true of BC-adjacency, not established for
mesh-conditioning.

**Where the conditioning signal actually lives (checked, not assumed):** the
**edge** feature. Comparing the two dumps: `A_ij` (the off-diagonal
coefficient) roughly doubled at the extremes (max 2.17e-5 -> 4.37e-5,
tracking the 3x grading factor as expected), and a per-row
max/min-neighbour-coefficient ratio — a cheap node-level conditioning proxy,
distinct from `alpha` — shifted from mean 8.4 to mean 11.9 between the two
meshes. So the graph **does** carry the conditioning signal grading changes;
it just lives in the edge weights, not in `alpha`.

## What this changes going forward

- `alpha` stays in the node feature set (still the literal Tang et al.
  feature, still non-degenerate now that the bug is fixed, still a real BC
  signal worth having) but should not be relied on as *the* conditioning
  signal — that job falls to the edge features (`A_ij`) and, if experiment
  two happens, `checkMesh`'s mesh-quality fields.
- The ablation planned for Step 4 (graph-only vs scalars-only vs both) should
  ideally be extended to separate **node** features from **edge** features
  within the graph-only arm, since this result suggests they carry different
  and non-overlapping information (BC-adjacency vs conditioning) rather than
  redundant copies of the same thing.
- This is exactly the kind of premise check Step 0 was meant to catch, and it
  caught a real implementation bug (the `diag()` vs `D()` issue) before any
  label-generation compute was spent on a matrix silently missing all BC
  information.

## Outstanding from the original Step 0 spec

- **3D case repeat** — not yet done. pitzDaily is 2D (max degree 4); a 3D
  case gives degree 6 and different normalization. Still queued.
- **Comparison against a pure geometric Laplacian** (`|Sf|/|d|` from
  `polyMesh` alone) to quantify exactly what the matrix adds over mesh
  geometry — not yet done, though the grading test above is informative in
  the same direction (it shows conditioning lives in edges, not in `alpha`).
- **Jitter-based non-orthogonality check** — `jitter_mesh.py` is built and
  unit-tested but not yet run on a real case; would show whether `alpha`
  or the edge features respond to non-orthogonality the way they responded
  to aspect ratio here.

## 4. Jitter on real pitzDaily: non-orthogonality axis (local mode, eps=0.2)

Ran `jitter_mesh.py` on real pitzDaily (`mode=local`, `eps=0.2`, `seed=1`):
23,892 of 25,012 points moved (rest are frozen non-empty-patch boundary
points), `empty_axis=2` correctly auto-detected. **No `blockMesh` re-run
needed** — jitter edits `constant/polyMesh/points` directly.

`checkMesh` (metadata only, **not a gate** — see `distortion.md`): reported
"Failed 5 mesh checks" (max non-orthogonality 170.4° vs baseline 5.95°,
average 12.2° vs 1.63°; max skewness 22.6 vs 0.26) but its own **process
exit code was 0**. `simpleFoamDump -dumpPMatrix` ran and completed
successfully on this mesh — direct confirmation, not just the documented
rule, that a `checkMesh`-failing mesh is not a run/no-run gate.

**Result vs the aspect-ratio (grading) test:**

| mesh | max non-ortho | alpha std | rows differ from baseline | per-row max/min\|A_ij\| mean |
|---|---|---|---|---|
| uniform (baseline) | 5.95 deg | 0.001068 | -- | 8.42 |
| graded 3x (aspect ratio) | 5.92 deg | 0.000615 | 57/12225 (same set) | 11.87 |
| jitter eps=0.2 local (non-ortho) | 170.4 deg | 0.001082 | 59/12225 | 9.61 |

`alpha` is **still insensitive** — even at 170 degrees max non-orthogonality
(a genuinely severe distortion), std barely moved (0.001068 -> 0.001082).
This reinforces section 3's conclusion from a second, independent distortion
axis: `alpha` on this matrix responds to boundary-adjacency only, not to
mesh conditioning of either kind (aspect ratio or non-orthogonality).

**One genuine, mild pathology found:** a sign-check on `upper()` (correct
convention, confirmed on the baseline: `upper() > 0` for all 24,170 faces,
`diag() < 0` for all rows -- i.e. `-Laplacian`) found **1 of 24,170 faces**
with a sign-flipped coefficient (`-4.87e-09`, between cells 12196/12197) on
the eps=0.2 jittered mesh. Localized, not systemic (0.004% of faces) --
consistent with one highly non-orthogonal face rather than a broken matrix.
Worth using as a ladder calibration point: eps=0.2 local is already
producing isolated sign flips, so it likely belongs at the "severe" end of
the ladder rather than "moderate". A milder eps sweep (e.g. 0.05, 0.1) is
needed to find where non-orthogonality becomes substantial *without* any
sign flips, which is the more useful "moderate" target.

**Where the non-orthogonality signal actually shows up:** the per-row
max/min off-diagonal ratio moved from 8.42 (baseline) to 9.61 (jitter) --
present but noticeably weaker than grading's effect on the same statistic
(8.42 -> 11.87). This is a genuinely open question, not yet resolved: does
non-orthogonality mostly hide in coefficient *sign/geometry* (not captured
by a magnitude-ratio statistic) rather than magnitude spread? Would need a
dedicated feature (e.g. face non-orthogonality angle, computed from
`polyMesh` geometry directly per `input_map.md` section B) to check --
deferred, consistent with the plan's mesh-quality features being
experiment-two material.

## 5. 3D repeat: squareBend (112,000 cells)

**Finding a small ASCII 3D case took three failed attempts, itself worth
recording:** `rotorDisk` and `T3A` both looked 3D by name but ship an
`empty` patch (i.e. are 2D). `turbineSiting` and `squareBend` are genuinely
3D but default to `writeFormat binary` — forced to ASCII via
`sed` on `system/controlDict` (no parser here reads binary polyMesh yet;
**general gap, not fixed**: 3D cases in this corpus lean binary). Both
`turbineSiting` and `squareBend` also ship `0.orig/` rather than `0/`
(the tutorials' own `Allrun` calls `restore0Dir` before running) —
`turbineSiting` additionally needs `snappyHexMesh` + a terrain STL, so it
was abandoned in favour of `squareBend`, whose `0.orig/` only needed a
plain `cp -r 0.orig 0` (not a solver or mesh operation) to proceed.

**squareBend, 112,000 cells (9x pitzDaily), 324,400 internal faces.**
`checkMesh`: 0.75s, clean (aspect ratio 2.08, non-ortho max 0.78 deg avg
0.027 deg — near-perfectly orthogonal structured hex bend). Matrix dump:
0.46s, `symmetric=1` as expected, and momentum now solves for
`Ux, Uy, Uz` (confirms genuine 3D, vs pitzDaily's `Ux, Uy` only).

**Degree-6 confirmed:** max node degree 6 (vs pitzDaily's 4), matching the
theoretical prediction exactly (2D hex -> 4 in-plane neighbours, 3D hex -> 6).
Degree histogram concentrated at 6 (90,072/112,000 rows), as expected for a
mostly-interior structured mesh.

**`alpha` finding holds on real 3D data, independently confirmed a third
time:** 400 of 112,000 rows (0.36%) have `alpha != 1`, and these are
*exactly* the rows with nonzero row-sum (BC-perturbed diagonal) — same
mechanism, same pattern, as the 2D uniform/graded/jittered cases in
sections 3-4. `alpha` is a boundary-condition-adjacency signal in 2D and in
3D; nothing in the 3D geometry (degree-6 connectivity, different aspect
ratios) changes that conclusion.

## Outstanding items, updated

- ~~3D case repeat~~ — **done**, see section 5. Confirms all Step-0
  conclusions (matrix structure, `alpha` behaviour) hold independent of
  dimensionality.
- **Binary polyMesh support** — new, general gap found while searching for
  a 3D case, not yet fixed. `parse_case_bc.py`/`jitter_mesh.py` assume
  ASCII `points`/`faces`/`owner`. Relevant because 3D tutorial cases lean
  binary by default; will need addressing before those parsers can run on
  an un-forced 3D case.
- **`0.orig/` vs `0/`** — new, general gap. Several tutorials (confirmed:
  `turbineSiting`, `squareBend`; likely others) require a `restore0Dir`-
  equivalent copy before a field file exists. The dataset-building scripts
  (not yet written) need to handle this automatically rather than assume
  `0/` is always present.
- Comparison against a pure geometric Laplacian — still not done.
- ETA calibration sweep (needs real solver-convergence attempts, not just
  mesh utilities) — still not done, per the plan's Step 3 budget note.
