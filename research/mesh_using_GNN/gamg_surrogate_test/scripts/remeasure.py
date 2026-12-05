"""
remeasure.py

Re-runs, under clean conditions, every configuration of a mesh that was
measured BEFORE that mesh's campaign was restarted on the first night
(2026-10-02/03). Those runs were taken while other campaigns' Ax drivers ran
unpinned with ~50 torch threads each, stealing time from solvers on other
cores: the same default config read 20.0-20.8 s there vs 13.6-13.9 s after
the restart (squareBend struct L1), with outliers up to 6x. Comparing a
config measured then with one measured later is biased, so analysis and
cross-evaluation ignore pre-restart rows and use these re-measurements.

The restart boundary of a mesh = the first "RESUME: N prior rows" line in
logs/<mesh>.campaign.log (rows [0, N) of results/<mesh>.jsonl are
pre-restart). Meshes that never resumed have boundary 0 and need nothing.

Each distinct pre-restart config is run once (phase "remeasure"); the stock
default is re-run first and then after every DEFAULT_EVERY configs (phase
"remeasure_default") for time-local normalization. Idempotent: configs
already re-measured are skipped, so it can be interrupted and resumed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

from gamg_config_full import DEFAULT_FULL_CONFIG, FullGamgConfig
from run_case import run_case

STUDY = Path(__file__).resolve().parents[2] / "refinement_study"
DEFAULT_EVERY = 8


# The 14 campaigns whose CURRENT results files contain rows measured in the
# contaminated window (main batch, 22:20-23:48 on 2026-10-02). Campaigns first
# started after the fix (23:48) are clean even if they were later resumed
# (a scheduler restart at 01:08 gave them a RESUME line too -- the first rule,
# "first RESUME = boundary", wrongly flagged them). The two replicates and
# squareBend_unstruct_L2 that failed in the window were archived and their
# current files restarted clean.
CONTAMINATED = {
    "pitzDaily_struct_L1", "pitzDaily_struct_L1_j0.1s1", "pitzDaily_struct_L1_j0.2s1",
    "pitzDaily_struct_L1_vgrade0.33", "pitzDaily_struct_L1_vRe0.5", "pitzDaily_struct_L1_vRe2",
    "pitzDaily_struct_L2", "pitzDaily_unstruct_L2",
    "squareBend_struct_L1", "squareBend_struct_L1_j0.1s1", "squareBend_struct_L1_j0.2s1",
    "squareBend_struct_L2", "squareBend_unstruct_L1", "squareBend_unstruct_L1_j0.05s1",
}


def restart_boundary(mesh: str) -> int:
    if mesh not in CONTAMINATED:
        return 0
    log = STUDY / "logs" / f"{mesh}.campaign.log"
    if not log.exists():
        return 0
    m = re.search(r"\] RESUME: (\d+) prior rows", log.read_text(errors="ignore"))
    return int(m.group(1)) if m else 0


def remeasure(mesh: str, cores: str, timeout_s: int = 2400) -> int:
    out = STUDY / "results" / f"{mesh}.jsonl"
    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("case_name") == mesh]
    b = restart_boundary(mesh)
    if not b:
        print(f"[{mesh}] no restart boundary: nothing to re-measure", flush=True)
        return 0
    todo, seen = [], set()
    for r in rows[:b]:
        lab = r["config_label"]
        if lab not in seen and lab != DEFAULT_FULL_CONFIG.label():
            seen.add(lab)
            todo.append((lab, r["config"], r.get("ax_params")))
    already = {r["config_label"] for r in rows if r["phase"] == "remeasure"}
    todo = [t for t in todo if t[0] not in already]
    print(f"[{mesh}] boundary {b}: {len(seen)} distinct pre-restart configs, "
          f"{len(todo)} still to re-measure", flush=True)
    case = STUDY / "data" / mesh
    work = Path(f"/tmp/accelfoam_remeasure_{mesh}_{os.getpid()}")
    with open(out, "a") as fh:
        def run(cfg, phase, i, params=None):
            r = run_case(case, work / f"{phase}_{i}", cfg, cores=cores, timeout_s=timeout_s)
            d = dict(r.__dict__)
            d.update(case_name=mesh, phase=phase, trial_number=i, repeat=0, ax_params=params)
            fh.write(json.dumps(d) + "\n")
            fh.flush()
            return r
        run(DEFAULT_FULL_CONFIG, "remeasure_default", 0)
        for i, (lab, cfg, params) in enumerate(todo, 1):
            r = run(FullGamgConfig(**cfg), "remeasure", i, params)
            print(f"  remeasure {i:3d}/{len(todo)} {lab[:60]} {r.p_solve_time}", flush=True)
            if i % DEFAULT_EVERY == 0:
                run(DEFAULT_FULL_CONFIG, "remeasure_default", i)
        run(DEFAULT_FULL_CONFIG, "remeasure_default", len(todo) + 1)
    shutil.rmtree(work, ignore_errors=True)
    (STUDY / "logs" / f"{mesh}.remeasure.done").write_text(str(len(todo)))
    return len(todo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("--cores", required=True)
    a = ap.parse_args()
    remeasure(a.mesh, a.cores)


if __name__ == "__main__":
    main()
