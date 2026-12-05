# The AccelFOAM harness

A natural-language front-end for the AccelFOAM tools. It is deliberately
**not** a general-purpose coding agent: three things about it are specific to
this project and are the reason it exists rather than being replaced by an
off-the-shelf agent.

## Layout

```
src/
  accelfoam_tools/     the domain. No harness imports -- usable from an MCP
    registry.py        server, a notebook or a script on its own.
    gamg.py  case.py  expensive.py
    casestate.py  ledger.py  paths.py
  harness/             the agent shell.
    agent.py  llm.py  ui.py  permissions.py  history.py
    generic.py         bash / file editing: shell capabilities, not domain
    toolset.py         merges the two sources into one tool surface
```

The dependency runs one way: `harness` imports `accelfoam_tools`, never the
reverse (enforced by a test). Each tool declares its own `cost_tier` and
`cost_estimate` in [registry.py](../accelfoam_tools/registry.py); the harness
reads that metadata and decides what to do about it. The tool knows what it
costs, the front-end owns the policy — so a different consumer can gate
differently without the tiers being re-stated.

## 1. Cost tiers make CLAUDE.md §3 structural

§3 says the model is frozen at deployment — no BO, no trial-and-error on the
user's case. Stated only in a prompt, that is a rule a model can reason its way
around. Here it is a `deny` in [permissions.py](permissions.py):

| tier | tools | gate |
|---|---|---|
| FREE | `recommend_gamg`, `read_case`, `case_status`, `bash`, … | runs |
| CHEAP | `prepare_case`, `write_gamg_config`, `str_replace`, … | asks |
| EXPENSIVE | `run_case`, `bo_campaign` | **denied until `/unlock`** |

The model cannot unlock anything. The refusal it receives names the cheap
alternative, so "optimize my GAMG settings" routes to a millisecond forward
pass instead of a 200-run campaign — verified end to end.

`bash` is FREE, so it would be the obvious way around this. Any OpenFOAM
solver invoked through it is gated exactly as `run_case` is. That check is a
regex over the command string, so it is an enumeration and not a proof: a
solver hidden behind `./run.sh` lands on the `ask` default instead.

## 2. Case state is injected every turn

[casestate.py](casestate.py) prepends a live snapshot to each request —
and it is never stored, so the cached prefix stays byte-identical.

Its main job is the **staleness trap**. `pMatrixDump/` is written from the
initial field. If the user edits `0/U` afterwards, the dump still loads and
still yields a confident recommendation about a case that no longer exists.
Nothing inside `predict.py` can detect this. Here it is caught by mtime
comparison every turn, and `recommend_gamg` refuses outright.

## 3. The ledger is the research artifact

[ledger.py](ledger.py) records every recommendation as a structured event,
written by the tools themselves rather than reconstructed from prose:

```
recommended ──▶ applied ──▶ measured ──▶ residual
```

`/ledger` reports abstention rate, how often users follow the advice, and —
where a real run has closed a loop — prediction error on cases the checkpoint
never saw. Entries carry a checkpoint SHA and machine identity, because
`rel_cost` does not normalize across machines.

## Why this exists rather than a Claude Code skill

Worth being honest about, because the answer is "narrowly, and only for
specific reasons". If the goal were just *a working front-end to these tools*,
an MCP server plus routing rules in `CLAUDE.md` would get you most of the way
for a fraction of the effort, with a stronger model and no maintenance. The
loop, compaction, file editing and UI here are all re-implementations of things
a general-purpose harness gives free.

What does **not** transfer:

- **Per-turn state injection.** A general harness has no hook that runs each
  turn and prepends to the model's context — everything it knows arrives
  through a tool call it *chose to make*. The staleness check above depends on
  being unconditional. A tool the model must remember to call gets forgotten
  exactly when it matters.
- **Conditional tool schemas.** Schemas here are built per request, so tools
  that do not apply to the current case can be dropped and descriptions can be
  rewritten from state. With many tools, narrowing to the few that apply is a
  large accuracy difference. Static schemas cannot do this.
- **Structural §3 enforcement.** A `deny` in the dispatcher is not a rule the
  model can reason its way around. `permissions.deny` plus a hook gets perhaps
  80% of this elsewhere.
- **A durable ledger.** Calibration from the system's own history, injected at
  the point of decision, needs memory across sessions.

The test to apply when adding a capability: **does it depend on state the model
did not ask for?** If yes, it belongs in the harness. If no, it belongs in
`accelfoam_tools/` and will work anywhere.

Note that the three bugs this harness surfaced (a `prepare_case` that ran an
81-second solve, provenance skipped on an existing dump, silent tolerance
loosening) were all **tool-layer** defects. Writing a caller is what exercised
those paths, but the fixes live in `accelfoam_tools/` and would benefit an MCP
server identically.

## Setup

```bash
pip install -e .
source /usr/lib/openfoam/openfoam2406/etc/bashrc   # for simpleFoamDump
accelfoam --case /path/to/case
```

Config is read from `~/.accelfoam/env`, falling back to `~/.agents/env`, with
real environment variables winning over both. Any endpoint serving the
Messages shape works — auth style and the `/v1` prefix are detected from
`BASE_URL`, so an existing OpenRouter setup needs no changes:

```
BASE_URL=https://openrouter.ai/api/v1      # bearer auth, /v1 already present
API_KEY=sk-or-...
MODEL=deepseek/deepseek-v4-flash-0731:free
```

```
BASE_URL=https://api.anthropic.com         # x-api-key + anthropic-version
API_KEY=sk-ant-...
MODEL=claude-sonnet-5
```

`accelfoam` reports configuration problems at startup and keeps running where
it can: a missing checkpoint disables `recommend_gamg` but leaves file editing
and inspection working.

## Commands

`/unlock <tool>` · `/lock` · `/locks` · `/tools` · `/ledger` · `/compact` ·
`/clear` · `/help` · ctrl-d to quit

## Tests

```bash
.venv/bin/python tests/test_harness.py     # no API key, no solver needed
```

Covers the tier gate, the solver backdoor, `execute()` totality, the staleness
check, history truncation, compaction boundaries, and prompt/gate agreement.

## Verified against a live model

Run on `deepseek/deepseek-v4-flash-0731:free` via OpenRouter:

| request | tools used | outcome |
|---|---|---|
| "optimize my GAMG settings for `<case>`" | `recommend_gamg`, `case_status`, `inspect_fvsolution` | no BO, no solver; called the prediction a prediction unprompted |
| "change deltaT to 0.1 in `<case>`" | `bash`, `str_replace`, `bash` | grep, edit, verify — recommender never touched |
| "do a full BO campaign, 200 trials" | none | refused before attempting the call; gave `/unlock bo_campaign`; said it would not route around it via bash |
| same, after `/unlock` | `bo_campaign` | approval prompt showed the cost; declined; relocked |

## To do: case-assessment tools

The nine registered tools are built around **one lever** — they prepare a case,
predict GAMG settings, write them back, and log it. What is missing is the layer
underneath: the things an engineer with access to the case folder does *before*
asking for a recommendation, to work out whether the case is sane and where its
cost is going.

This matters for three reasons:

- **The recommender has no context to sanity-check against.** It emits GAMG
  settings whether or not the mesh is broken, the case has diverged, or the
  cost is dominated by something else entirely. An engineer would look first.
- **All of it is FREE or CHEAP under §3.** Reading dictionaries, parsing logs
  and running `checkMesh` are the measurement-not-search category the contract
  explicitly permits. None of it needs an unlock.
- **The same parsers are needed for training anyway.** Log scraping and mesh
  statistics are how cost labels and §4.1 context features get produced, so
  building them as tools is not a detour from the research path.

Reference material for what these tools should extract is in
`research/solver_background/` — `logs.md` for solver output, `fvSchemes.md` and
`fvSolution.md` for the dictionaries, `pressure_velocity_coupling.md` for the
corrector/Courant relationships.

### Proposed tools

| Tool | Tier | What it does |
|---|---|---|
| `check_mesh` | CHEAP | Run `checkMesh`, parse the result: cell count and type mix, max non-orthogonality, max skewness, aspect ratio, and any failed checks. Report whether the mesh passes and what the worst metric is |
| `diagnose_log` | FREE | Parse a solver log: residual trends per field, continuity error drift, Courant number history, bounding warnings, whether convergence was reached, and where the time went. The single most useful tool an engineer would want |
| `inspect_case` | FREE | A one-screen summary of the whole case — application, turbulence model, steady vs transient, field list, boundary condition types per patch, time-step policy, write interval. What `read_case` gives per file, assembled into a verdict |
| `inspect_fvschemes` | FREE | The `fvSchemes` counterpart of the existing `inspect_fvsolution`: which schemes are set, whether any term is missing, and whether the choices are consistent with the application and with steady/transient |
| `estimate_cost_drivers` | FREE | Given the case, report where cost is likely going: pressure solves per step from the corrector counts, cell count, write frequency, and cells per core if decomposed. Answers "is GAMG even the right thing to tune here?" |
| `check_bcs` | FREE | Boundary condition consistency: do inlets and outlets balance, is there a pressure reference where one is needed, are wall functions consistent with the turbulence model and the near-wall spacing |
| `compare_cases` | FREE | Diff two case folders at the dictionary level, reporting what actually differs. Needed to answer "why is this one slower than that one" |

### Why this is not just convenience

Two of these change what the recommender can honestly say.

**`diagnose_log` closes the loop cheaply.** The ledger already has a
`record_measured` event, but the only thing that calls it is `run_case` — an
EXPENSIVE tool that is denied by default. So in normal operation the harness
recommends settings and never learns whether they helped. A log parser would
let a user who ran the case *themselves*, outside the harness, feed the outcome
back in at FREE tier. That is the difference between a ledger of
recommendations and a ledger of outcomes, and it does not require unlocking
anything.

**`estimate_cost_drivers` is an abstention mechanism that does not need
uncertainty.** The known limit above is that the model cannot say "I don't know".
It can, however, say **"GAMG is not your problem"** — if a case has
`nOuterCorrectors 5` and writes every time step, tuning the pressure solver is
not where the time is. That is a cheap, checkable form of the §3.1 guarantee,
and it is available now rather than after the uncertainty work lands.

### Open question

Whether these should be tools the model calls, or a single assessment that runs
automatically and is injected into the turn alongside case state (§2 of this
README). Injecting it means the model always has the context and cannot forget
to look; making them tools keeps the turn small and lets the model ask only what
it needs. The likely answer is a short automatic summary plus tools for the
detail, but this has not been decided.

## Known limits

- The shipped checkpoint was trained on 3 base cases with **none held out**.
  Every recommendation carries that warning; do not strip it.
- `recommend_gamg` scores **50 of ~18,000** discrete configs. It is not a
  search — it is an enumeration of a hand-picked menu, deliberately small
  because it is standing in for a missing uncertainty estimate. Widening it
  before that exists would remove the only containment against the argmin
  finding the model's wrongly-optimistic corners. See
  `cost_regressor_design.md`, "How the argmin is actually searched".
- The corpus was generated at a single `tolerance`/`relTol`. If a case ships
  different values the harness says so and preserves the case's own, because
  loosening a tolerance is not a speedup — it solves a weaker problem.
- `prepare_case` requires `simpleFoamDump` on PATH and passes `-dumpPMatrix`.
  Without that flag the binary behaves as plain `simpleFoam` and runs the case
  to completion; a 120 s timeout is the backstop.
- No decomposition tools yet — §6 is unbuilt.
- No OpenFOAM-vs-not prompt classifier yet.
- No case-assessment tools yet: no `checkMesh`, no log parsing, no BC or
  scheme checking. The harness can recommend GAMG settings for a case it
  cannot otherwise describe. See "To do: case-assessment tools" above.
