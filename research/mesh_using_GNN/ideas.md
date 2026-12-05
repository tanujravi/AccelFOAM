# Ideas for GNN structure

## Node / edge features (starting point)

- **Node features:** coordinates, boundary-node flag.
- **Edge features:** length, skewness or other edge-level mesh quality parameters.

These are a starting point, not final — CLAUDE.md §4.1 already has a richer list
(volume, aspect ratio, non-orthogonality, diagonal dominance / decay on nodes; face
area, non-orthogonality angle, off-diagonal coefficient magnitude on edges) that
should be reconciled with this list rather than duplicated.

## Research to do: how the pressure matrix actually forms

Go through a PIMPLE loop line by line and see how the pressure matrix is built.
From that:

- From the log files, read off how many iterations the pressure solve takes per
  timestep. We already have a lot of this data — every timestep is a data point.
- Work out what that iteration count actually depends on. One candidate: the
  condition number of the matrix — study how a GNN could map to it.
- **Key observation:** the matrix changes even though the mesh stays constant. It
  is influenced by the physics of the problem, not by the mesh alone. Mesh and
  physics are intertwined in this matrix. Question: can the GNN be taught some of
  this physics — i.e. can physics-derived terms be added to the node feature
  vector rather than relying on the GNN to infer them from geometry alone?

This connects directly to the next two ideas below: they are two different
attempts at getting flow-state information into the GNN's inputs.

## Idea: initial field as a GNN input

Can field data be incorporated into the GNN — not the time-varying solution, just
the *initial* field?

This is written up as an open question in CLAUDE.md §4.6 ("Initial field →
context, and possibly a decision"). That section separates it from field
*generation* (having the GNN propose a field, discussed below) and lists the open
questions: whether the initial field measurably moves iteration count at all,
graph-level vs node-level output, and how it interacts with the context/decision
(`c`/`x`) split.

## Idea: low-order flow prediction to inform solver choice

The main bottleneck isn't the mesh — it's not knowing what the actual physics will
look like. We don't know in advance how complicated the wake structures etc. will
be, and that's what actually drives conditioning — it's the reason some timesteps
take longer to converge than others.

Proposal: make a **lower-order prediction** with a GNN. It doesn't need to be
accurate — it only needs to capture the major flow development (wake, separation,
rough gradients). If it can do that, we get a much better mapping from predicted
flow to matrix conditioning to solver choice, without ever running the case.

This is written up in CLAUDE.md §4.7 ("Low-order flow prediction as a cost
feature") as the strongest idea so far, precisely because the accuracy bar is
low: the prediction only has to be good enough to rank configurations correctly,
not to be a correct flow field. §4.7 also records two different things this could
mean, since they were conflated in the original note below and are very different
in cost and difficulty:

- **One-shot prediction** — a single forward pass giving a rough picture of the
  developed flow. No time-stepping, no rollout, no error accumulation. This is
  what "a fair idea of how the simulation would look" (below) actually describes,
  and it's the cheaper of the two to attempt.
- **Time-stepped rollout** — predicting the flow's evolution over timesteps, to
  capture *why* different timesteps have different iteration counts directly.
  Autoregressive, so errors compound, and this is a much harder object — it
  competes directly with published GNN-surrogate-CFD work (MeshGraphNet, FNO)
  rather than sitting alongside it.

Original note, for reference: *"we would also train a new GNN [for] node level
predictions over time"* — this reads as the rollout mode, but it isn't settled
that rollout is what's actually needed. Whether the cost model needs one-shot or
rollout is itself an open question (§4.7) and should probably be answered before
committing to the harder of the two.

## Idea: cost regressor rather than a config classifier

Rather than a network that classifies "which GAMG config is best for this
case", make one that **predicts computation time** (iteration count or
another objective metric) with the GAMG parameters as an *input* alongside
the GNN embedding and the physics details.

Motivation: it uses **all** the trial data, not just the best trial. A
classifier turns a whole BO campaign on one case into a single training
label; a regressor turns each trial into its own training row. It may also
transfer better across cases, since it can learn structure in the
configuration space itself rather than a case-to-index lookup.

Caveat noted at the time: *"if the neural network is made in such a way we
need to be smart during inference"* — recommending a config now means
optimizing over the model, which is cheap but can exploit the model's own
errors.

Written up as a design decision in
`gamg_surrogate_test/cost_regressor_design.md`, including the inference
strategy, the three routes back to a classifier if one is wanted, and why
`(case, config, cost)` is the data format to collect regardless.
