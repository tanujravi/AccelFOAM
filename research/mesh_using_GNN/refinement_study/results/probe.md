# Timing probe (default GAMG config, one run per mesh)

> **Read this first (added after the run).** The projection at the bottom is
> NOT usable: 16 of 23 meshes did not converge under the study setup, so their
> times are crash times (seconds) or 5000-iteration stalls, and the timings
> were taken under 15-way load. The "HT 4.84x" figure mixes two effects: a
> lone P-core under 15-way load took 133 s vs 41.9 s on the idle machine
> (3.2x, memory bandwidth / turbo), and sharing the hyperthread added a
> further 1.5x (203 s). See the chat report of 2026-10-02 for the diagnosis
> of the non-convergence (tutorial SIMPLEC + relaxation 0.9 + k-epsilon wall
> functions do not converge on tets, jittered meshes, or the 12k triangles).


CPU: i7-12700H hybrid -- P-cores 0-11 (6 cores x 2 hyperthreads), E-cores 12-19.

## The 112k-cell mesh

| run | time (s) |
|---|---|
| squareBend_struct_L2 A_alone_P cpu 0 | 41.9 |
| squareBend_struct_L2 A_alone_E cpu 12 | 73.7 |
| squareBend_unstruct_L2 A_alone_P cpu 0 | 3.0 |
| squareBend_struct_L2 B_ht_pair cpu 0 | 202.9 |
| squareBend_struct_L2 B_ht_pair cpu 1 | 202.5 |

- E-core / P-core time ratio: **1.76**
- both hyperthreads of one P-core busy, under full load, vs P-core alone: **4.84x**

## Every mesh (phase B, under 15-way load)

| mesh | cells | cpu | converged | SIMPLE iters | exec s | P-equiv s | p-solve share | GAMG its/call |
|---|---|---|---|---|---|---|---|---|
| pitzDaily_struct_L0 | 3093 | 12 (E) | True | 166 | 1.5 | 0.9 | 12% | 3.46 |
| pitzDaily_unstruct_L0 | 3097 | 13 (E) | False | 812 | 5.9 | 3.4 | nan% | 3.58 |
| pitzDaily_unstruct_L1 | 12180 | 17 (E) | False | 10 | 0.4 | 0.2 | nan% | 4.20 |
| pitzDaily_unstruct_L1_j0.2s2 | 12180 | 14 (E) | False | 18 | 0.7 | 0.4 | nan% | 2.47 |
| pitzDaily_unstruct_L1_j0.2s1 | 12180 | 15 (E) | False | 12 | 0.5 | 0.3 | nan% | 2.82 |
| pitzDaily_unstruct_L1_j0.1s1 | 12180 | 16 (E) | False | 22 | 0.8 | 0.5 | nan% | 2.43 |
| pitzDaily_struct_L1 | 12225 | 17 (E) | True | 281 | 12.5 | 7.1 | 14% | 4.68 |
| pitzDaily_struct_L1_j0.1s1 | 12225 | 12 (E) | False | 5000 | 182.3 | 103.5 | 10% | 2.11 |
| pitzDaily_struct_L1_j0.2s1 | 12225 | 19 (E) | False | 5000 | 190.8 | 108.4 | 7% | 1.15 |
| pitzDaily_struct_L1_j0.2s2 | 12225 | 18 (E) | False | 5000 | 195.3 | 110.9 | 9% | 1.89 |
| squareBend_struct_L0 | 14000 | 14 (E) | True | 225 | 11.7 | 6.6 | 9% | 2.22 |
| squareBend_unstruct_L0 | 14516 | 15 (E) | False | 23 | 1.1 | 0.6 | nan% | 3.91 |
| squareBend_struct_L1 | 47025 | 2 (P) | True | 346 | 63.1 | 63.1 | 10% | 2.77 |
| squareBend_struct_L1_j0.1s1 | 47025 | 10 (P) | False | 5000 | 434.1 | 434.1 | 10% | 2.09 |
| squareBend_struct_L1_j0.2s2 | 47025 | 16 (E) | False | 5000 | 646.0 | 366.8 | 14% | 3.00 |
| squareBend_struct_L1_j0.2s1 | 47025 | 13 (E) | False | 5000 | 644.3 | 365.9 | 14% | 3.00 |
| pitzDaily_unstruct_L2 | 47408 | 10 (P) | True | 15 | 2.0 | 2.0 | 10% | 3.00 |
| squareBend_unstruct_L1 | 47531 | 8 (P) | False | 13 | 1.9 | 1.9 | nan% | 5.50 |
| squareBend_unstruct_L1_j0.1s1 | 47531 | 10 (P) | False | 21 | 2.8 | 2.8 | nan% | 4.35 |
| squareBend_unstruct_L1_j0.1s2 | 47531 | 8 (P) | False | 1684 | 213.8 | 213.8 | nan% | 3.73 |
| pitzDaily_struct_L2 | 48900 | 6 (P) | True | 667 | 100.7 | 100.7 | 12% | 3.64 |
| squareBend_struct_L2 | 112000 | 4 (P) | True | 329 | 133.0 | 133.0 | 10% | 2.53 |
| squareBend_unstruct_L2 | 112612 | 2 (P) | False | 19 | 7.5 | 7.5 | nan% | 4.33 |

**Not converged / failed:** pitzDaily_unstruct_L1, pitzDaily_unstruct_L1_j0.2s2, pitzDaily_unstruct_L1_j0.2s1, pitzDaily_unstruct_L1_j0.1s1, squareBend_unstruct_L1, squareBend_unstruct_L1_j0.1s1, pitzDaily_unstruct_L0, squareBend_unstruct_L2, squareBend_unstruct_L0, pitzDaily_struct_L1_j0.1s1, pitzDaily_struct_L1_j0.2s1, pitzDaily_struct_L1_j0.2s2, squareBend_unstruct_L1_j0.1s2, squareBend_struct_L1_j0.1s1, squareBend_struct_L1_j0.2s2, squareBend_struct_L1_j0.2s1

## Projected wall time for the full plan

Per mesh: 196 campaign runs (40 for seed replicates) + ~17 cross-evaluation runs, each = that mesh's P-core default time x 0.92 (mean explored-config / default wall time in the earlier 618-run campaign). Scheduled longest-first; one mesh's campaign is sequential, so the largest mesh sets a floor.

| workers | projected wall time |
|---|---|
| 4 P-cores (one per physical core) | 23.7 h |
| 6 P-cores (one per physical core) | 23.7 h |
| 6 P + 8 E (14) | 23.7 h |
| 12 P hyperthreads + 3 E (15) | 41.6 h |

Floor (largest single mesh campaign on a P-core): 23.7 h. Mixing core types means a mesh's campaign must stay on ONE core type: relative config costs can differ between P and E cores.
