# accelfoam_tools

What the system can *do* to an OpenFOAM case. No agent code: this package
imports nothing from `harness/`, so the same tools work from a script, a
notebook, or an MCP server.

```python
from accelfoam_tools.gamg import recommend_gamg
print(recommend_gamg("/path/to/case"))
```

## The tools

| tool | tier | what it does |
|---|---|---|
| `recommend_gamg` | free | Scores a candidate menu against the frozen cost regressor and returns the argmin. Milliseconds, no solver. |
| `case_status` | free | Case state: dump presence and **staleness**, current p solver, prior recommendations. |
| `read_case` | free | Boundary conditions, physics scalars, mesh size. |
| `inspect_fvsolution` | free | The current `p` solver block. |
| `ledger_report` | free | Abstention rate, apply rate, prediction error where loops closed. |
| `prepare_case` | cheap | Runs `simpleFoamDump -dumpPMatrix` (~0.5s, aborts before solving) to produce `pMatrixDump/`, plus a provenance stub. |
| `write_gamg_config` | cheap | Writes the `p` block and verifies by reading it back. |
| `run_case` | **expensive** | One real solver run. A measurement, not a tuning method. |
| `bo_campaign` | **expensive** | One solver run per trial. A training-time mechanism (CLAUDE.md §3). |

Tiers are declared in [registry.py](registry.py) and are **advisory metadata**:
this package does not enforce them. The consumer decides — the harness denies
expensive tools until `/unlock`; a batch script might ignore the tier entirely.

## Two invariants worth knowing

Both caused real, silent wrong answers before they were checked.

**The dump goes stale.** `pMatrixDump/` is assembled from the initial field. If
`0/`, `constant/polyMesh`, `transportProperties` or `fvSchemes` is modified
afterwards, the dump describes a case that no longer exists — but it still
loads, and still produces a confident recommendation. `casestate.dump_status()`
compares mtimes; `recommend_gamg` refuses on a stale dump rather than guessing.

**Tolerance is not a free parameter.** The training corpus was generated at a
single `tolerance`/`relTol`, deliberately: a looser tolerance is "faster" only
because it solves a weaker problem, so costs across tolerances are not
comparable. `GamgConfig`'s defaults are the *corpus* values, which means naively
applying a recommended config to a case shipping `tolerance 1e-10` would rewrite
it to `1e-6` and read as a large speedup. `recommend_gamg` flags the mismatch
and `write_gamg_config` preserves the case's own value unless explicitly told
otherwise.

## The ledger

[ledger.py](ledger.py) appends structured events to `~/.accelfoam/ledger.jsonl`:

```
recommended ──▶ applied ──▶ measured ──▶ residual
```

Written by the tools themselves, not reconstructed from a transcript. Entries
carry a checkpoint SHA (so residuals from different models do not pool) and
machine identity (because `rel_cost` normalizes out uniform machine speed but
not cross-machine reordering of smoothers). This is CLAUDE.md §9.1's evaluation,
collected as a side effect of ordinary use.

## Requirements

- The research scripts at `research/mesh_using_GNN/gamg_surrogate_test/scripts/`.
  They use flat sibling imports, so [paths.py](paths.py) puts them on `sys.path`
  lazily — a wrong `ACCELFOAM_REPO` breaks only the tools that need them.
- `deploy/model.pt`, or `ACCELFOAM_CHECKPOINT`.
- `simpleFoamDump` on `PATH` for `prepare_case` (source your OpenFOAM bashrc).

`paths.problems()` returns these as sentences rather than raising.

## Limits

- The checkpoint is trained on **3 base cases with none held out**. Every
  recommendation carries that warning; do not strip it.
- The candidate menu covers **50 of ~18,000** discrete configs, freezing six
  knobs BO did explore (including `nCellsInCoarsestLevel`, where BO sampled
  168 distinct values and the menu offers 5). It is small because it stands in
  for the missing uncertainty estimate — widen it once a pessimistic bound
  exists, not before. Full reasoning, including why BO over the surrogate is
  the wrong replacement, is in `cost_regressor_design.md` under "How the
  argmin is actually searched".
- `predicted_rel_cost` is a prediction. Only `run_case` measures.
