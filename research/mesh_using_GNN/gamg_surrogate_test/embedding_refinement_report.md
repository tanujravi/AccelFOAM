# Does mesh refinement move the GNN embedding? (2026-10-03)

**Question.** The refinement study (`../refinement_study/report.md`) found that refinement does not move the GAMG optimum, while mesh type and geometry do. CLAUDE.md §4.1 therefore wants the graph embedding to be resolution-invariant, with cell count carried only by the `log_nCells` scalar. Is the encoder in `scripts/model.py` resolution-invariant?

**Short answer.** For the **16-d output of the trained encoder: mostly yes**. Refinement drift is 0.02–0.40 of the struct-vs-unstruct distance, and L1→L2 is at the noise floor. Underneath, though, the **mean-pooled half is resolution-contaminated**: drift there is up to 3–4× the mesh-type distance. The trained readout happens to suppress it, which nothing in training guarantees. The **max-pooled half is close to invariant** and carries the mesh-type separation. Downstream there are two separate problems, both outside the embedding: the head gives **pitzDaily unstructured the wrong smoother family**, and **`log_nCells` moves the predicted gain in the opposite direction to the measured one**.

## Setup

- **Meshes:** the 9 refinement-study meshes, listed below, plus the 3 training graphs as reference points.

  | geometry | mesh type | levels |
  |---|---|---|
  | pitzDaily | structured | L0, L1, L2 |
  | pitzDaily | unstructured | L1, L2 |
  | squareBend | structured | L0, L1, L2 |
  | squareBend | unstructured | L1 |

- **Matrices:** new t0 pressure-matrix dumps, made with `scripts/dump_refinement_matrices.py` into `data/embed_refine/` (4 s in total, cores 0-3). The matrix row count matches the mesh cell count on all 9.
- **Analysis:** `scripts/embedding_refinement.py`; raw output is in `results/embedding_refinement.json`.
- **Views:**
  - the trained encoder (`deploy/model.pt`): its 16-d output, plus the mean half and the max half of the pooled vector before the readout;
  - 10 randomly initialised encoders with the same architecture (median ratio reported, with the seed range);
  - z-scored raw feature summaries.
- **Metric — the drift ratio:** distance between two levels of the same ladder, divided by the mean struct-vs-unstruct distance at the same level. Values well below 1 mean refinement is small next to a change that actually moves the optimum.
- **Noise floor:** the same mesh, dumped from the refinement-study case and from the training case, is 0.036 apart in the trained embedding (pitzDaily L1). The squareBend L2 pair is 0.090 apart. The small node-feature differences (≤ 0.009) come from setup differences between the two copies of the case.

## Results

### Drift ratio vs mesh type (refinement distance / struct-vs-unstruct distance)

| refinement pair | trained 16-d | trained mean-pool | trained max-pool | random 16-d | random mean-pool | random max-pool |
|---|---|---|---|---|---|---|
| pitzDaily struct L0→L1 | 0.40 | 0.71 | 0.38 | 0.20 | 0.90 | 0.17 |
| pitzDaily struct L1→L2 | **0.02** | 0.38 | 0.02 | 0.07 | 0.46 | 0.03 |
| pitzDaily unstruct L1→L2 | **0.02** | 0.34 | 0.03 | 0.09 | 0.45 | 0.07 |
| squareBend struct L0→L1 | 0.12 | **2.17** | 0.03 | 0.30 | **2.61** | 0.04 |
| squareBend struct L1→L2 | 0.06 | 1.15 | 0.01 | 0.15 | 1.39 | 0.02 |
| squareBend struct L0→L2 | 0.18 | **3.32** | 0.04 | 0.46 | **4.00** | 0.05 |

In absolute terms, the trained 16-d distances are:

| pair | trained 16-d distance |
|---|---|
| refinement L1→L2 | 0.03–0.09 (≈ noise floor) |
| struct vs unstruct | 1.1–1.9 |
| pitzDaily vs backwardFacingStep2D | 12.4 |
| pitzDaily vs squareBend | 5.7 |

The geometry differences are far larger than anything refinement does.

### Why the mean-pooled half moves: boundary fraction

Interior rows are pure Laplacian, so `alpha_mapped = 0.500` on every mesh and carries no signal. The node signal is therefore almost entirely the boundary flags. Their mean falls with refinement as the boundary-cell fraction shrinks:

| mesh | boundary-cell fraction | `mean is_wall` | A_ij q50 | A_ij q99 |
|---|---|---|---|---|
| pitzDaily struct L0 / L1 / L2 | 0.089 / 0.045 / 0.023 | 0.076 / 0.039 / 0.019 | 0.70 / 0.72 / 0.73 | 5.45 / 5.16 / 5.13 |
| pitzDaily unstruct L1 / L2 | 0.044 / 0.022 | 0.041 / 0.021 | 1.23 / 1.17 | 1.42 / 1.36 |
| squareBend struct L0 / L1 / L2 | 0.37 / 0.26 / 0.20 | 0.36 / 0.25 / 0.19 | 1.00 / 0.98 / 0.98 | 1.75 / 1.83 / 1.79 |
| squareBend unstruct L1 | 0.16 | 0.15 | 0.85 | 3.11 |

In 2D the fraction goes as about N^-1/2, as predicted. squareBend is 3D, and most of its cells sit next to a wall (0.37 → 0.20), so the absolute change is largest there. That is where the mean-pool drift exceeds the mesh-type gap.

The **edge-feature distribution (`A_ij` normalised per case) is the opposite**. It barely moves with refinement but differs sharply between mesh types: the pitzDaily q99 is 5.1 structured vs 1.4 unstructured. It is the cleanest mesh-type signal in the inputs, which matches the input_map.md step-0 finding that the conditioning signal sits in `A_ij`.

Raw summaries as a whole are *not* invariant: their refinement drift ratios are 0.28–1.30. So the encoder's invariance comes from max pooling plus the readout, not from the features.

### Why the trained 16-d output is still mostly invariant

Its drift follows the max-pool half closely (0.38 / 0.02 / 0.03 vs 0.40 / 0.02 / 0.02). It does not follow the mean-pool half, so the readout weights the max-pool half much more heavily. That was fitted to 3 graphs. Random readouts with the same architecture let more mean-pool drift through: the random 16-d ratios are up to 0.46, with a seed range reaching 1.04. **The invariance is a property of these weights, not of the architecture.** A retrain could lose it.

The one sizeable trained drift is pitzDaily L0→L1 (0.40 of the mesh-type gap), and it comes from the max pool. The likely reason is that at 3k cells the 3-hop receptive field reaches across distinct boundary patches at corners, giving node states that do not occur on finer meshes. That fits the receptive-field argument in the plan, but I did not isolate it.

### Jitter, for comparison (added 2026-10-03)

The 11 interior-point jitter variants of the L1 meshes come from the refinement study (`minedge` mode, 3 frozen wall layers). They were dumped and embedded the same way. These are the trained 16-d distances to the unjittered L1 mesh. The mesh-type reference is 1.398.

| mesh | ε (fraction of min edge length) | seed | distance | ratio vs mesh type |
|---|---|---|---|---|
| pitzDaily struct L1 | 0.1 | 1 | 0.083 | 0.06 |
| pitzDaily struct L1 | 0.2 | 1 | 0.177 | 0.13 |
| pitzDaily struct L1 | 0.2 | 2 | 0.201 | 0.14 |
| pitzDaily unstruct L1 | 0.1 | 1 | 0.009 | 0.01 |
| pitzDaily unstruct L1 | 0.2 | 1 | 0.133 | 0.09 |
| pitzDaily unstruct L1 | 0.2 | 2 | 0.146 | 0.10 |
| squareBend struct L1 | 0.1 | 1 | 0.012 | 0.01 |
| squareBend struct L1 | 0.2 | 1 | 0.070 | 0.05 |
| squareBend struct L1 | 0.2 | 2 | 0.084 | 0.06 |
| squareBend unstruct L1 | 0.05 | 1 | 0.030 | 0.02 |
| squareBend unstruct L1 | 0.05 | 2 | 0.113 | 0.08 |

- **Jitter moves the embedding slightly, and more as ε grows.** At ε = 0.2 it moves the embedding more than refinement L1→L2 (0.03) does. It stays far below pitzDaily L0→L1 (0.56) and the mesh-type gap (1.1–1.9). Every ratio is ≤ 0.14.
- **It acts through a different route from refinement.** Jitter leaves the cell count and boundary cells unchanged, so the mean-pooled half does not move at all (ratio ≤ 0.05; it is ≤ 0.01 on structured meshes). Everything comes through the max-pooled half, because jitter perturbs individual `A_ij` coefficients and max pooling picks up the extremes. On pitzDaily unstructured, jitter widens the `A_ij` q99 from 1.42 to 1.96. Refinement does the reverse: it moves the mean half and leaves the max half nearly unchanged.
- **Downstream it changes nothing.** The argmin is the same on all 11 variants, Spearman ρ vs the base is ≥ 0.996, and the predicted min rel_cost moves by ≤ 0.02. This agrees with the refinement study's Q6 measurement that jitter does not move the optimum.

### Downstream: the trained head over the 50-config menu

| mesh | predicted argmin (true `log_nCells`) | pred. min rel | ρ vs L1 | pred. min rel, `log_nCells` pinned to L1 | measured confirmed best (refinement study Q8) |
|---|---|---|---|---|---|
| pitzDaily struct L0 | DIC/c10 | 0.59 | 0.98 | 0.62 | DIC, 0.69 |
| pitzDaily struct L1 | DIC/c10 | 0.66 | 1 | 0.66 | DIC, 0.62 |
| pitzDaily struct L2 | DIC/c10 | 0.70 | 0.99 | 0.66 | DIC, 0.72 |
| pitzDaily unstruct L1 | **DIC**/c10 | 0.75 | 1 | 0.75 | **nonBlockingGaussSeidel**, 0.83 |
| pitzDaily unstruct L2 | **DIC**/c10 | 0.82 | 0.99 | 0.75 | **nonBlockingGaussSeidel**, 0.89 |
| squareBend struct L0 | GaussSeidel/c2 | **0.70** | 1.00 | 0.78 | GaussSeidel, **0.86** |
| squareBend struct L1 | GaussSeidel/c2 | 0.79 | 1 | 0.79 | nonBlockingGaussSeidel, 0.79 |
| squareBend struct L2 | GaussSeidel/c2 | **0.86** | 1.00 | 0.79 | GaussSeidel, **0.67** |
| squareBend unstruct L1 | GaussSeidel/c2 | 1.03 | 1 | 1.03 | nonBlockingGaussSeidel, 0.75 |

- **The argmin never moves with refinement.** This holds both with the true `log_nCells` and with it pinned. It is consistent with the measurement, and with `log_nCells` pinned the predictions barely change across levels. So refinement reaches the recommendation almost entirely through the scalar, as §4.1 intends.
- **The mesh-type flip is missed.** The embedding separates pitzDaily struct from unstruct (distance 1.14), but the head still recommends DIC. The measured unstructured optimum is in the GaussSeidel family and loses 0.25–0.36 on the structured mesh. This is a head/training-data gap, not an embedding gap: no unstructured mesh was in training, and `nonBlockingGaussSeidel` is not in the model's smoother vocabulary.
- **`log_nCells` has the wrong sign on squareBend.** The model predicts the gain shrinking with refinement (0.70 → 0.86). The measurement shows it growing (0.86 → 0.67). The scalar was fitted on 3 cases where the largest one (squareBend, 112k) had the smallest gains, so `log_nCells` is acting as a stand-in for case identity. The two pipelines use different objectives and config spaces (§ caveats), so compare trends, not levels.

## Verdict and implications for §4.1

1. **Today's checkpoint:** refinement barely moves its embedding. L1→L2 is within setup noise, and the only notable drift is at the coarsest pitzDaily level. Refinement is not the reason transfer would fail.
2. **The architecture alone does not guarantee this.** Mean pooling of boundary flags tracks the boundary-cell fraction, a resolution artefact larger than the mesh-type signal on squareBend. Options, cheapest first:
   - drop the mean half and keep max only;
   - mean-pool over boundary nodes only, so the boundary fraction stops diluting it;
   - pass the boundary fraction as an explicit scalar, as with `log_nCells`, so the model can learn it rather than absorb it.

   Re-run this script after any retrain. It takes seconds and the dumps are already on disk.
3. **The real downstream problems are in the head and the scalars, not the embedding.** The mesh-type flip needs unstructured meshes in training, plus `nonBlockingGaussSeidel` in the vocabulary. The sign of the `log_nCells` effect needs more than one cell count per geometry in training, i.e. the refinement ladders as labelled data, so size is not confounded with case.

## Caveats

- The trained encoder is fitted to 3 graphs. The random-init view is there to show what the architecture does without those weights.
- The matrices are taken at t0 only. Refinement also changes `rAU` after the first momentum solve, and that is included in what was measured.
- The model's training labels (`run_case.py`, the 14-d `GamgConfig` space) and the refinement study's labels (`FullGamgConfig`, coarsest-level PCG/DIC, `nonBlockingGaussSeidel`) differ, so predicted and measured rel_cost levels are not directly comparable.
- The setup noise floor (0.036–0.090) was measured on 2 pairs only.
- Serial runs, ≤112k cells. Nothing here speaks to 50M-cell meshes.

## Housekeeping

The `data/scale_pitzDaily_f{0.5,1.0,1.5,2.0,3.0}/pMatrixDump/` directories, and their `log.checkMesh` files, are **stale copies** of the base case: 12,225 rows, while the meshes have 3,093–110,025 cells. `build_case_graph` refuses them, so they could not have corrupted a dataset. However, anyone reading the directories would be misled. `data/embed_refine/pitzDaily_struct_L{0,1,2}` now holds valid dumps for f0.5/1.0/2.0. The stale dirs have **not** been deleted or replaced. They are left for the user to decide.
