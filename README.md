# AccelFOAM

An agent that reduces the computation time of OpenFOAM simulations.

## Idea

OpenFOAM runtimes depend heavily on choices that are usually made by hand: linear
solver and preconditioner settings, GAMG parameters, discretization schemes, domain
decomposition. Tuning these per case is tedious, needs expertise, and is expensive
because every trial is a solve.

Bayesian optimization can tune these settings for one case, and people have done
that. The problem is that the knowledge dies with the case. A new geometry starts
from zero.

AccelFOAM is an attempt to make that knowledge carry over. The bet is that a case
can be described by a compact descriptor computed from the mesh alone, without
solving it, and that an optimizer conditioned on this descriptor can reuse what it
learned on earlier cases. Cheap cases are affordable to run hundreds of times, so
they can form the training corpus. The expensive case then only needs a handful of
evaluations, or none.

## Objectives

- Reduce wall-clock time of OpenFOAM runs without changing the physics or the
  accuracy of the result.
- Learn across cases rather than per case. Every run should make the next one
  cheaper.
- Train on cheap, small cases and deploy on large, expensive ones.
- Pull more than one lever. Solver settings first, then decomposition, schemes,
  warm starts, and whatever else turns out to matter.
- Keep the whole thing usable on a normal case directory, without the user
  rewriting their setup.

## Design sketch

A mesh encoder produces an embedding of the case. The embedding describes the
case, it does not pick the settings. A surrogate model is fit over the joint space
of settings and embeddings, so a new case only needs its embedding computed before
the surrogate can make a prediction. An orchestration layer decides how much
optimization to spend on a given case, which levers to pull, and what to do when a
configuration diverges. Every run is persisted so the system compounds.

## Open risks

These are assumptions the project rests on, none of them established yet.

- The cost ranking of solver settings may not survive the jump in scale. What is
  fastest at ten thousand cells may not be fastest at fifty million, because
  communication overhead dominates differently. If the ranking does not hold,
  transfer fails no matter how good the descriptor is.
- Meta-learning interpolates, it does not extrapolate. The cheap corpus has to
  bracket the expensive target in whatever space actually governs solver cost.
- Wall-clock time is hardware and decomposition dependent, so training on it risks
  learning the cluster rather than the problem.
- Labels are not free. Each case needs many solves to characterize, and distorted
  meshes will sometimes diverge and produce no label at all.

## To do

The order matters. The GNN comes first, because the BO transfer check needs a
context vector to condition on, and that context is what the GNN produces.

**GNN**

- [ ] Learn what a GNN actually is, what it should output here, and how many
      dimensions that output needs. Everything below depends on settling this.
- [ ] Decide the graph representation of an OpenFOAM case. Cells as nodes and
      internal faces as edges is the obvious starting point.
- [ ] Pick the node and edge features. Cell volume, centroid, aspect ratio and
      orthogonality on nodes, face area and non-orthogonality angle on edges.
- [ ] Write the converter from a `polyMesh` directory to a graph object, and
      confirm it round-trips on a tutorial case.
- [ ] Work out which properties actually drive compute time and make sure they
      reach the embedding. Diagonal dominance, diagonal decay and a cheap condition
      number estimate are the obvious candidates, and message passing will not see
      them on its own, so concatenate them.
- [ ] Check whether the embedding transfers. Train on small meshes only, then
      embed a bigger and more complicated mesh and see whether the predicted
      difficulty still tracks the measured one.
- [ ] Measure embedding time on a large mesh and confirm it is far below one solve.

**BO transfer check**

- [ ] Pick 4 cheap cases and 1 medium case. Same solver stack across all five, so
      the search space is identical.
- [ ] Build a single-case BO loop over GAMG settings that runs a real OpenFOAM
      case and reads the cost from the log.
- [ ] Define the objective in a hardware-portable way. Iterations to convergence,
      or time per timestep at fixed core count, not raw wall clock.
- [ ] Run the BO on all 4 cheap cases and keep every evaluation, not just the
      optimum.
- [ ] Fit a contextual surrogate over the joint space of settings and case
      embedding, pretrained on those 4 cheap runs.
- [ ] Test it on the medium case. Compare its zero-shot recommendation and its
      warm-started BO against a cold-start BO on the same case, on equal budget.

**Data generation**

- [ ] Design a data generation pipeline once the two checks above have reported.
      Their results say what has to be recorded per case, so designing it earlier
      means designing it twice.
- [ ] Work out what each per-case BO run has to emit to train the contextual
      surrogate across cases. Every evaluation and its cost, not just the optimum.
- [ ] Aim for automation. A case in, a set of evaluations out, no manual steps
      between.
- [ ] For the first attempt use the OpenFOAM tutorials as the corpus. They are
      already varied, already validated, and already there.

**Later**

- [ ] Domain decomposition. Extend the search space beyond the linear solver to the
      decomposition method and the core count.

## Status

Early and exploratory. The core transfer assumption has not been tested yet. That
is the next thing.
