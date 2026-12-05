"""
bo_campaign.py

Bayesian-optimization campaign over the GAMG configuration space, run
per case, emitting `(case, config, cost)` triples for the cost regressor.

Why BO rather than a hand-picked grid
-------------------------------------
This was argued out explicitly. A grid concentrated on the regions that
won on the three geometries tested so far (DIC-family on 2D cases,
GaussSeidel-family on the 3D case -- see geom_variation_report.md) would be
**fitted to those three cases**. A fourth geometry whose competitive region
sits somewhere the grid never samples would leave the regressor with no
data there, and nothing would flag the gap.

BO does not have that failure mode: pointed at a new case it *finds* that
case's competitive region, whatever it is. That is a property of the
procedure, not of the configs it happened to emit last time -- which is
what makes it a workflow that translates across training regimes rather
than a one-off menu. A grid's best-found config is also bounded by what
the author thought to include; BO can reach corners nobody nominated.

Why TPE specifically, not a vanilla GP
--------------------------------------
The GAMG space is heavily **categorical** (`smoother` 5 values,
`agglomerator` 2, two booleans) with a few integer knobs
(`nCellsInCoarsestLevel`, sweep counts). A plain GP with a
squared-exponential kernel over one-hot categoricals degrades toward random
search -- that concern was raised and is real. Optuna's default TPE sampler
is tree-structured and handles mixed categorical/integer spaces natively,
which is what the AutoML world uses for exactly this problem shape. So the
answer was "BO, but pick the right variant", not "skip BO".

Two roles, one campaign
-----------------------
The trials serve two different purposes, which want different exploration
settings:

  Role 1 -- per-case optimum discovery. Gives the ORACLE needed for
           CLAUDE.md Sec 9.1's ceiling ("what fraction of achievable
           speedup does the model capture?"), which there is currently no
           way to measure.

  Role 2 -- training data for the regressor. Here bad configs are WANTED:
           the regressor fits the whole cost surface, not just its minimum,
           and a purely exploitative search would starve it of contrast.

Both roles are served by keeping EVERY trial (not just the winner) and
tilting the sampler toward exploration. `n_startup_trials` is set high for
this reason: TPE samples randomly until that many trials exist, giving broad
coverage before it starts concentrating.

The anchor set
--------------
BO gives each case a different set of sampled configs, so the
(case x config) matrix is ragged. That is fine for a regressor, which trains
on rows. But it breaks two things:

  - the majority-config baseline (Sec 9.1) needs some configs measured on
    EVERY case, and
  - relative cost needs the DEFAULT config on every case, since that is the
    normalization denominator (see cost_regressor_design.md, "The label").

So every case runs a small fixed anchor set first -- the OpenFOAM default
plus a few spanning configs -- and BO explores on top of that. Costs ~6
extra solves per case and preserves both properties.

TIMING: cost is isolated pressure-solve time (fvMatrix::solve.p), per
geom_variation_report.md. Run this on an IDLE machine or the objective is
noise.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import optuna

from gamg_config import (
    AGGLOMERATORS,
    GamgConfig,
    SMOOTHERS,
)
from gamg_config_full import COARSEST_SPACE, FULL_SPACE, FullGamgConfig
from run_case import run_case


# Anchor configs run on EVERY case regardless of what BO explores, so that
# cross-case normalization and the majority baseline remain computable.
# Deliberately spans the two competitive regions found so far plus the
# default, rather than being a random selection.
ANCHOR_CONFIGS = [
    GamgConfig(),                                                    # the default / denominator
    GamgConfig(smoother="DIC"),                                      # won on 2D cases
    GamgConfig(smoother="DIC", nCellsInCoarsestLevel=200),
    GamgConfig(smoother="DICGaussSeidel", nCellsInCoarsestLevel=200),
    GamgConfig(nPostSweeps=0),                                       # won on squareBend (3D)
    GamgConfig(nCellsInCoarsestLevel=500),
]


def suggest_config(trial: optuna.Trial) -> GamgConfig:
    """Sample one GAMG configuration from the search space.

    `tolerance`/`relTol` are deliberately NOT searched: varying them changes
    the convergence criterion, so costs would no longer be comparable
    between configs (a looser tolerance is "faster" only because it solves
    a different problem). See gamg_config.py.
    """
    return GamgConfig(
        smoother=trial.suggest_categorical("smoother", SMOOTHERS),
        agglomerator=trial.suggest_categorical("agglomerator", AGGLOMERATORS),
        # log scale: the interesting range spans 2..500 and the effect is
        # far from linear in the raw value
        nCellsInCoarsestLevel=trial.suggest_int(
            "nCellsInCoarsestLevel", 2, 500, log=True
        ),
        nPreSweeps=trial.suggest_int("nPreSweeps", 0, 2),
        nPostSweeps=trial.suggest_int("nPostSweeps", 0, 4),
        nFinestSweeps=trial.suggest_int("nFinestSweeps", 1, 3),
        mergeLevels=trial.suggest_int("mergeLevels", 1, 2),
        cacheAgglomeration=trial.suggest_categorical(
            "cacheAgglomeration", [True, False]
        ),
        interpolateCorrection=trial.suggest_categorical(
            "interpolateCorrection", [True, False]
        ),
    )


# Anchors for the FULL space (refinement study). Same role as ANCHOR_CONFIGS:
# the default first (it is the denominator), then a few spanning configs --
# the two previous winners' smoothers, a direct coarsest solve with a large
# coarsest level, and one tighter / one looser relTol.
FULL_ANCHOR_CONFIGS = [
    FullGamgConfig(),
    FullGamgConfig(smoother="DIC"),
    FullGamgConfig(smoother="symGaussSeidel"),
    FullGamgConfig(smoother="DIC", nCellsInCoarsestLevel=200, directSolveCoarsest=True),
    # (the earlier relTol 0.01 / 0.3 anchors were dropped with relTol itself)
    FullGamgConfig(smoother="FDIC"),
    FullGamgConfig(nCellsInCoarsestLevel=100),
]


def _suggest(trial: optuna.Trial, name: str, kind: str, spec):
    if kind == "cat":
        return trial.suggest_categorical(name, spec)
    if kind == "bool":
        return trial.suggest_categorical(name, [True, False])
    if kind == "int":
        return trial.suggest_int(name, *spec)
    if kind == "logint":
        return trial.suggest_int(name, *spec, log=True)
    if kind == "logfloat":
        return trial.suggest_float(name, *spec, log=True)
    raise ValueError(kind)


def suggest_full_config(trial: optuna.Trial) -> FullGamgConfig:
    """Sample the full parameter set (gamg_config_full.FULL_SPACE).

    coarsestLevelCorr is conditional: it is only sampled when
    directSolveCoarsest is false, because OpenFOAM ignores it otherwise and
    sampling it anyway would feed TPE parameters with no effect.
    processorAgglomerator is not sampled -- it is inert in a serial run.
    """
    kw = {name: _suggest(trial, name, kind, spec) for name, kind, spec in FULL_SPACE}
    if not kw["directSolveCoarsest"]:
        kw.update({name: _suggest(trial, name, kind, spec)
                   for name, kind, spec in COARSEST_SPACE})
    return FullGamgConfig(**kw)


SPACES = {
    "v1": (ANCHOR_CONFIGS, suggest_config),
    "full": (FULL_ANCHOR_CONFIGS, suggest_full_config),
}


# A failed/diverged trial must not be reported as cost 0 (which would look
# optimal) nor as a small number. Report a large finite penalty so TPE
# learns to avoid that region, while the raw record still marks it as failed
# for the dataset. Expressed as a multiple of the case's default cost.
FAILURE_PENALTY_MULTIPLE = 10.0


def run_campaign(
    case: str | Path,
    out_path: str | Path,
    n_trials: int,
    cores: str | None = None,
    timeout_s: int = 900,
    n_startup_trials: int = 20,
    seed: int = 0,
    work_root: str | Path | None = None,
    noise_repeats: int = 0,
    panel: list | None = None,
    drift_every: int = 0,
    space: str = "v1",
    metric: str = "p_solve_time",
    require_converged: bool = False,
) -> dict:
    """Run the anchor set then `n_trials` BO trials on one case.

    Optional phases for the refinement study (all off by default, so the
    original campaign is reproduced exactly when they are not requested):

      noise_repeats  re-run the DEFAULT this many extra times straight after
                     the anchors (phase "noise"). Gives the timing noise
                     floor, and the denominator becomes the MEDIAN of all
                     default runs rather than a single one.
      panel          a fixed config list run on every mesh (phase "panel"),
                     so rank correlations between meshes are possible --
                     BO alone gives each mesh a different, ragged set.
      drift_every    re-run the default after every N BO trials (phase
                     "drift"), so slow machine drift during a long campaign
                     can be detected and normalized out at analysis time.
      space          "v1" (the original 9-parameter GamgConfig space) or
                     "full" (gamg_config_full, incl. tolerance/relTol).
      metric         RunResult field that is the cost: "p_solve_time"
                     (original) or "execution_time" (whole run). The full
                     space searches relTol/tolerance, which can move work
                     from the pressure solve into extra outer iterations,
                     so it must be scored on total time.
      require_converged  a run that ends without residualControl
                     convergence counts as FAILED. Needed whenever the
                     cost is time-to-converge rather than time for a fixed
                     number of iterations.

    Every trial -- anchors, successes and failures alike -- is appended to
    out_path as JSONL. Returns a summary dict.

    `work_root` defaults to a path made unique per case AND per process.
    This is not cosmetic: an earlier version used one shared
    "/tmp/accelfoam_bo" for every campaign, so running three cases in
    parallel (the only parallelism available, since BO is sequential within
    a case) had them delete and overwrite each other's working directories.
    Two of three campaigns died immediately with
    "Directory not empty" / "No such file or directory: .../system/fvSolution".
    Uniqueness is therefore enforced HERE rather than left to the caller to
    remember.
    """
    case = Path(case)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if work_root is None:
        work_root = Path(f"/tmp/accelfoam_bo_{case.name}_{os.getpid()}")
    work_root = Path(work_root)

    anchors, suggest = SPACES[space]

    def cost_of(r) -> float | None:
        if not r.ok or (require_converged and not r.converged):
            return None
        return getattr(r, metric) or None

    fh = open(out_path, "a")

    def record(result, phase: str, trial_number: int | None = None) -> dict:
        d = dict(result.__dict__)
        d["case_name"] = case.name
        d["phase"] = phase
        d["trial_number"] = trial_number
        fh.write(json.dumps(d) + "\n")
        fh.flush()
        return d

    # ---- anchor set -------------------------------------------------
    # Run first so the default's cost is known before BO starts: it is both
    # the normalization denominator and the basis for the failure penalty.
    default_cost = None
    print(f"[{case.name}] anchor set ({len(anchors)} configs)", flush=True)
    for i, cfg in enumerate(anchors):
        r = run_case(case, work_root / f"anchor{i}", cfg,
                     cores=cores, timeout_s=timeout_s)
        record(r, phase="anchor")
        if i == 0:
            if cost_of(r) is None:
                fh.close()
                raise RuntimeError(
                    f"{case}: the DEFAULT config failed "
                    f"(ok={r.ok} err={r.error}). Everything downstream "
                    f"normalizes against it, so refusing to continue rather "
                    f"than produce un-normalizable data."
                )
            default_cost = cost_of(r)
            default_costs = [default_cost]
        c = cost_of(r)
        status = f"{c:.4f}s" if c else f"FAILED({r.error or 'not converged'})"
        print(f"  anchor {i}: {cfg.label()[:48]:48s} {status}", flush=True)

    # ---- noise floor ---------------------------------------------------
    for k in range(noise_repeats):
        r = run_case(case, work_root / f"noise{k}", anchors[0],
                     cores=cores, timeout_s=timeout_s)
        record(r, phase="noise", trial_number=k)
        if cost_of(r):
            default_costs.append(cost_of(r))
        print(f"  noise {k}: {cost_of(r)}", flush=True)
    if noise_repeats:
        default_cost = sorted(default_costs)[len(default_costs) // 2]
        spread = (max(default_costs) - min(default_costs)) / default_cost
        print(f"[{case.name}] default over {len(default_costs)} runs: "
              f"median {default_cost:.4f}s, range {spread:.1%}", flush=True)

    print(f"[{case.name}] default {metric} = {default_cost:.4f}s", flush=True)

    # ---- common panel ----------------------------------------------------
    for i, cfg in enumerate(panel or []):
        r = run_case(case, work_root / f"panel{i}", cfg,
                     cores=cores, timeout_s=timeout_s)
        record(r, phase="panel", trial_number=i)
        status = (f"rel={cost_of(r) / default_cost:.3f}"
                  if cost_of(r) else f"FAILED({r.error or 'not converged'})")
        print(f"  panel {i:2d}: {cfg.label()[:48]:48s} {status}", flush=True)

    # ---- BO -----------------------------------------------------------
    def objective(trial: optuna.Trial) -> float:
        cfg = suggest(trial)
        r = run_case(case, work_root / f"trial{trial.number}", cfg,
                     cores=cores, timeout_s=timeout_s)
        d = record(r, phase="bo", trial_number=trial.number)

        if drift_every and (trial.number + 1) % drift_every == 0:
            rd = run_case(case, work_root / f"drift{trial.number}",
                          anchors[0], cores=cores, timeout_s=timeout_s)
            record(rd, phase="drift", trial_number=trial.number)
            if cost_of(rd):
                print(f"  drift after trial {trial.number}: default "
                      f"rel={cost_of(rd) / default_cost:.3f}", flush=True)

        if cost_of(r):
            rel = cost_of(r) / default_cost
            print(f"  trial {trial.number:3d}: {cfg.label()[:48]:48s} "
                  f"{cost_of(r):.4f}s  rel={rel:.3f}", flush=True)
            return rel

        # diverged / timed out / crashed -> large finite penalty, so the
        # sampler avoids the region but the run is still recorded as data
        print(f"  trial {trial.number:3d}: {cfg.label()[:48]:48s} "
              f"FAILED ({r.error or r.returncode}) -> penalty", flush=True)
        return FAILURE_PENALTY_MULTIPLE

    # `group=True` is flagged experimental by Optuna but is deliberately
    # kept: it lets TPE model interactions ACROSS categorical parameters,
    # and smoother x nCellsInCoarsestLevel is precisely the interaction that
    # geom_variation_report.md found flipping sign between geometries. The
    # warning is suppressed rather than the feature dropped.
    import warnings
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

    sampler = optuna.samplers.TPESampler(
        seed=seed,
        n_startup_trials=n_startup_trials,  # broad random coverage first
        multivariate=True,                   # model parameter interactions
        group=True,                          # ...including across categoricals
    )
    study = optuna.create_study(direction="minimize", sampler=sampler)
    if n_trials:  # 0 = anchors/noise/panel only (seed-replicate meshes)
        study.optimize(objective, n_trials=n_trials)

    fh.close()
    shutil.rmtree(work_root, ignore_errors=True)

    best = study.best_trial if n_trials else None
    summary = {
        "case": str(case),
        "case_name": case.name,
        "default_p_solve_time": default_cost,  # the chosen metric's value
        "metric": metric,
        "space": space,
        "n_anchor": len(anchors),
        "n_noise": noise_repeats,
        "n_panel": len(panel or []),
        "n_bo_trials": n_trials,
        "best_rel_cost": best.value if best else None,
        "best_params": best.params if best else None,
    }
    if best:
        print(f"\n[{case.name}] BEST rel={best.value:.3f}  {best.params}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--cores", default=None,
                    help="taskset CPU list for each solver run")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--startup", type=int, default=20,
                    help="random trials before TPE starts modelling")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=int, default=0,
                    help="extra default-config repeats (timing noise floor)")
    ap.add_argument("--panel", default=None,
                    help="panel JSON from panel.py, run on every case")
    ap.add_argument("--drift-every", type=int, default=0,
                    help="re-run the default after every N BO trials")
    ap.add_argument("--space", choices=sorted(SPACES), default="v1")
    ap.add_argument("--metric", default="p_solve_time",
                    choices=["p_solve_time", "execution_time", "wall_time"])
    ap.add_argument("--require-converged", action="store_true")
    args = ap.parse_args()

    panel = None
    if args.panel:
        from panel import read_panel
        panel = read_panel(args.panel, space=args.space)

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    summaries = []
    for case in args.cases:
        summaries.append(run_campaign(
            case, args.out, n_trials=args.trials, cores=args.cores,
            timeout_s=args.timeout, n_startup_trials=args.startup,
            seed=args.seed, noise_repeats=args.noise, panel=panel,
            drift_every=args.drift_every, space=args.space,
            metric=args.metric, require_converged=args.require_converged,
        ))

    print("\n" + "=" * 70)
    print("CAMPAIGN SUMMARY")
    print("=" * 70)
    for s in summaries:
        best = f"{s['best_rel_cost']:.3f}" if s["best_rel_cost"] is not None else "-"
        print(f"  {s['case_name']:28s} default={s['default_p_solve_time']:8.4f}s "
              f"best_rel={best}")
    print("\nDo different cases prefer different configs?")
    for s in summaries:
        print(f"  {s['case_name']:28s} {s['best_params']}")


if __name__ == "__main__":
    main()
