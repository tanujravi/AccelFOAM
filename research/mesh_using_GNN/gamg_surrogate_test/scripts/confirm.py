"""
confirm.py

Confirmation runs for the refinement study (Tests 1-3): fresh, repeated
measurements of a fixed candidate set on one mesh, so that comparisons of
optima between meshes are free of the WINNER'S CURSE. A mesh's campaign
"best" is the minimum over ~90 noisy single runs and is biased low by luck;
judged on the same data, every base optimum looked 13-21% worse on every
pitzDaily variant -- a selection artefact, not necessarily a mesh effect.

Candidates (built by build_confirm_sets.py) = union of the top configs of
every mesh in the groups this mesh belongs to, plus the stock default. Each
is run N_REP times; every repetition uses a different seeded shuffle of the
candidate order and starts with the default, so slow machine drift spreads
evenly over candidates. Rows go to results/<mesh>.jsonl with phase "confirm"
(trial_number = repetition). Idempotent: (config, repetition) pairs already
present are skipped, so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

from gamg_config_full import DEFAULT_FULL_CONFIG, FullGamgConfig
from run_case import run_case

STUDY = Path(__file__).resolve().parents[2] / "refinement_study"


def confirm_blocks(rows: list[dict]) -> list[tuple[int, int, dict]]:
    """(pass, repetition, row) for the confirm rows, in run order. A new PASS
    starts whenever the repetition number drops (a later confirm.py run on a
    grown candidate set starts again at repetition 0)."""
    out, pass_no, last = [], 0, -1
    for r in rows:
        if r["phase"] != "confirm":
            continue
        if r["trial_number"] < last:
            pass_no += 1
        last = r["trial_number"]
        out.append((pass_no, r["trial_number"], r))
    return out


def valid_confirm_pairs(rows: list[dict],
                        default: FullGamgConfig = DEFAULT_FULL_CONFIG) -> set[tuple[str, int]]:
    """(config label, repetition) pairs measured in a block that also holds a
    successful default run -- only those can be normalized."""
    blocks = confirm_blocks(rows)
    with_default = {(p, k) for p, k, r in blocks
                    if r["config_label"] == default.label()
                    and r["ok"] and r["converged"] and r["p_solve_time"]}
    return {(r["config_label"], k) for p, k, r in blocks if (p, k) in with_default}


def confirm(mesh: str, candidates: list[dict], cores: str, n_rep: int = 3,
            timeout_s: int = 2400, study: Path = STUDY,
            default: FullGamgConfig = DEFAULT_FULL_CONFIG,
            run_kw: dict | None = None) -> None:
    """`study` holds data/<mesh>, results/, logs/. `default` is the
    normalization denominator; `run_kw` (solver/field/criterion) goes to
    run_case. The defaults reproduce the refinement study."""
    run_kw = run_kw or {}
    out = study / "results" / f"{mesh}.jsonl"
    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()] if out.exists() else []
    have = valid_confirm_pairs([r for r in rows if r.get("case_name") == mesh], default)
    cfgs = {FullGamgConfig(**c).label(): c for c in candidates}
    cfgs.pop(default.label(), None)
    case = study / "data" / mesh
    work = Path(f"/tmp/accelfoam_confirm_{mesh}_{os.getpid()}")
    with open(out, "a") as fh:
        for rep in range(n_rep):
            order = sorted(cfgs)
            random.Random(rep).shuffle(order)
            todo = [lab for lab in order if (lab, rep) not in have]
            if not todo:
                continue
            # the default is ALWAYS re-run at the start of a repetition that
            # runs anything: each block of runs is normalized by its own
            # default (an earlier version skipped it on a second pass, so the
            # new candidates were divided by defaults measured hours earlier
            # under heavier load and looked ~25% faster)
            plan = [default.label()] + todo
            for k, lab in enumerate(plan):
                cfg = default if lab == default.label() else FullGamgConfig(**cfgs[lab])
                r = run_case(case, work / f"c{rep}_{k}", cfg, cores=cores,
                             timeout_s=timeout_s, **run_kw)
                d = dict(r.__dict__)
                d.update(case_name=mesh, phase="confirm", trial_number=rep, repeat=k,
                         ax_params=None)
                fh.write(json.dumps(d) + "\n")
                fh.flush()
                print(f"  rep {rep} {k:3d}/{len(plan)} {lab[:60]} {r.p_solve_time}", flush=True)
    shutil.rmtree(work, ignore_errors=True)
    (study / "logs").mkdir(exist_ok=True)
    (study / "logs" / f"{mesh}.confirm.done").write_text(str(len(cfgs) + 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("--cores", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--study", default=str(STUDY),
                    help="study dir with data/, confirm/, results/ (default: refinement study)")
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--solver", default="simpleFoam")
    ap.add_argument("--field", default="p")
    ap.add_argument("--criterion", default="residualControl",
                    choices=["residualControl", "endTime"])
    ap.add_argument("--default-smoother", default="GaussSeidel")
    a = ap.parse_args()
    study = Path(a.study)
    cand = json.loads((study / "confirm" / f"{a.mesh}.json").read_text())
    confirm(a.mesh, cand, a.cores, a.reps, a.timeout, study,
            FullGamgConfig(smoother=a.default_smoother),
            {"solver": a.solver, "field": a.field, "criterion": a.criterion})


if __name__ == "__main__":
    main()
