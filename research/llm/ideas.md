# The LLM's role

## The LLM as a natural-language front-end (the current design)

The LLM is a **user interface**, not part of the numerical reasoning.

Concretely: a chat interface, with read access to the user's case directory. The
user describes what they want in their own words. The LLM identifies which
optimizer that request maps onto, assembles whatever inputs that optimizer needs
(parsing `system/`, `constant/`, `0/`; computing the case context; running
`checkMesh` or `decomposePar` where the optimizer calls for it), invokes it,
sanity-checks the result, explains the reasoning back to the user, and writes the
dictionaries.

The two examples that motivated this framing:

- *"optimize my GAMG solver settings"* → the LLM calls the appropriate optimizer.
- *"I don't know if my domain decomposition is right"* → the LLM calls that
  particular optimizer.

The LLM does **no numerical reasoning** and takes no part in choosing
configurations. It routes, collects, invokes, and reports. Every decision about
what settings are actually good is made by the component it dispatches to.

## Why this fits the deployment contract

Dispatch is not search. Each invocation has bounded, known cost, and nothing in
the pattern iterates over configurations on the user's case. CLAUDE.md §3
therefore needs no relaxation to accommodate this — it is the first LLM framing
in this project that is compatible with §3 *as written* rather than in tension
with it.

It is also what §3's own sentence already implies — *"'agent' here means an
expert system with good I/O, not an autonomous searcher"* — made concrete. The
dispatcher pattern is that sentence taken seriously.

## What natural language buys that a CLI does not

This is the actual justification for the LLM layer, and it is worth being
explicit about, since "a chat interface" can otherwise sound like decoration
over a command-line tool.

- **Scoping.** The user names which levers they are willing to have touched.
  "Optimize my GAMG settings" is a query over a *subset* of the decision
  variables `x`, with the rest held at their current values. This is a real
  constraint on the frozen model, not a UI nicety: a scoped request is a
  different question than an unconstrained one, and §3 as written assumes only
  the unconstrained form.

- **Diagnosis-shaped requests.** *"Is my decomposition right?"* is not a request
  for a configuration — it asks for an assessment. §6 notes that partition
  quality is cheap to evaluate without solving (edge cut, imbalance ratio, halo
  faces per rank, neighbour count), so this whole class of question is
  answerable inside the contract, and it is a natural fit for a conversational
  front-end in a way it is not for a tool that only emits configurations.

- **Explanation.** §3.1 makes abstention mandatory. *"This case is unlike
  anything I trained on — use the conservative default"* is far more useful
  delivered as prose with the reason attached than as a flag. The same applies
  to explaining *why* a recommendation looks the way it does, which is what
  makes it trustworthy enough to accept.

## Handling coupled levers (the honest caveat)

§6 establishes that decomposition and solver settings are **not independent** —
GAMG's coarse levels communicate globally, so the partition changes the cost of
the solver settings themselves.

So a scoped request like *"tune GAMG, leave my decomposition alone"* is
legitimate but **constrained**, and its answer may be worse than the joint
recommendation would have been. The dispatcher should surface that rather than
silently honouring the scope: note the coupling, offer the joint option, let the
user decide.

This is recorded as a requirement on the front-end, not an aside. It is
something only a natural-language layer can do gracefully, and it would
otherwise be lost — a user who asks for one lever and gets exactly one lever has
no way of finding out that the answer was compromised by the constraint they
imposed.

## Status: built

The dispatcher described above is implemented as of now.

- `src/accelfoam_tools/` — the domain. Nine tools, each declaring its own cost
  tier. Imports no agent code, so the same tools work from a script, a notebook
  or an MCP server.
- `src/harness/` — the agent shell: loop, transport, UI, and the cost gate.

Three things were learned in the building that this note did not anticipate.

**Dispatch alone was not enough to keep §3.** The prompt says "do not run BO on
the user's case", and a model will mostly comply — but "mostly" is not a
contract. Cost tiers make it structural: `bo_campaign` and `run_case` return a
*denial*, not an approval prompt, until the user unlocks them. The distinction
matters because an approval prompt arriving after a confident model turn gets a
reflexive yes. Tested against a live model: asked for a 200-trial campaign, it
refused before attempting the call, gave the unlock command, and said it would
not route around the lock via bash.

**The front-end needs its own invariants, not just routing.** Two real defects
surfaced that no amount of good routing would have caught, because both are
properties of the *case*, not the request:

- `pMatrixDump/` is generated from the initial field. Edit `0/U` afterwards and
  it still loads and still yields a confident recommendation — about a case that
  no longer exists. Now checked by mtime every turn.
- The training corpus is all `tolerance=1e-6`. A case shipping `1e-10` would have
  had its tolerance silently rewritten to the corpus default, reading as a large
  speedup that was partly just a looser convergence criterion. Now surfaced, and
  the case's own value is preserved.

This is an argument for the front-end owning *state* as well as routing, and it
is the main thing a general-purpose agent harness would not give for free.

**Every recommendation should be recorded as a structured event.** Prose in a
transcript cannot be aggregated. A ledger of `recommended -> applied -> measured`
yields the abstention rate, how often users take the advice, and — where a real
run closes a loop — prediction error on cases the checkpoint never saw. That is
the §9.1 evaluation, collected as a side effect of ordinary use rather than as a
separate experiment.

## What the dispatch targets are — deliberately open

This note does **not** settle what sits behind the dispatcher. The targets could
be heads of a single frozen model sharing one encoder, separate models, cheap
deterministic tools (the `decomposePar` + partition-scoring path §6 already
establishes as solve-free), or a mix of all three.

That is a question for the §9.2 de-risking experiment and the §6 decomposition
work to answer — it should not be decided by a note about the user interface.

The one constraint that does bind regardless: whatever the targets are, each
must be invocable at **bounded, known cost**, per §3. Anything whose cost scales
with a search budget is out, no matter how it is packaged behind the chat
interface.

## Build vs. buy for the LLM

Recommendation: use an existing frontier model rather than training a bespoke
OpenFOAM LLM from scratch. Fine-tuning or RLHF would need a corpus of OpenFOAM
reasoning traces that doesn't currently exist and would be expensive to build
well. Meanwhile the front-end role this project actually needs — parsing case
dictionaries, invoking the encoder, sanity-checking output, writing files,
explaining reasoning (CLAUDE.md §3) — is already within reach of a capable
existing model. The research value in this project is the GNN and the cost model
underneath it; building a dedicated LLM would be a large distraction from both,
for a part of the system that isn't the bottleneck.

The dispatcher framing **strengthens** this conclusion. Routing a request to the
right optimizer and explaining its output sits further inside a frontier model's
existing capability than autonomous numerical reasoning would have.

---

## Rejected alternative: the autonomous optimization loop

This was the original proposal, recorded here in full because it is a real
design that may be worth revisiting, not because it is the current one.

> The proposed approach is to develop an intelligent agent that can automatically
> reduce the computational cost of OpenFOAM simulations while maintaining a
> prescribed level of solution accuracy. Rather than developing a dedicated LLM
> from scratch, the initial implementation would use an existing capable reasoning
> model as the high-level decision-making component. The LLM would interact with an
> OpenFOAM optimization engine that can inspect a case, identify potential
> computational bottlenecks, modify simulation parameters, execute the case, and
> evaluate the resulting accuracy and computational cost. Based on the simulation
> results, the LLM would reason about the next optimization step, while numerical
> optimization methods such as Bayesian optimization could be used to efficiently
> explore parameter spaces. Potential optimization targets could include mesh
> resolution, time-step size, solver tolerances, relaxation factors, linear
> solvers, convergence criteria, and parallelization settings. The agent would
> operate iteratively: **inspect → reason → modify → simulate → evaluate →
> refine**, with each modification validated against a reference solution or
> user-defined quantity of interest. The objective is therefore to minimize
> computational time or resources subject to an accuracy constraint, enabling the
> agent to automatically discover computationally cheaper OpenFOAM configurations
> without requiring the user to manually tune every simulation parameter.

**Why it is not the current design.** This loop iterates on the user's own case.
That conflicts with CLAUDE.md §3, which explicitly rules out "iterative
trial-and-error over configurations" at deployment — the model is meant to be
frozen, one-shot, no search on the user's case. §3 stands as written. If this
loop is ever pursued it would need to be an explicit, argued change to §3 (and to
the zero-shot framing in §2 and the evaluation in §9), not something that quietly
coexists with them.
