#!/usr/bin/env python3
"""
smoke.py

Step 2b of the tutorial corpus: decide, per prepared case, whether and how
it goes into a GAMG campaign. Runs a few configs (the shipped default plus
DIC, FDIC and symGaussSeidel) through run_case and records:

  - runs / converges / diverges with the shipped default
  - the criterion, confirmed: a steady case prepared with residualControl
    whose default reaches End without converging switches to endTime
  - symmetric pressure matrix or not: DIC/FDIC are symmetric-only, and
    OpenFOAM refuses them on an asymmetric matrix ("Unknown asymmetric
    matrix smoother"). An asymmetric case gets the reduced smoother list.
  - wall and p-solve time, and the projected campaign length at the
    planned concurrency

Writes meta/<case_id>/smoke.jsonl (the runs) and meta/<case_id>/smoke.json
(the verdict, read by run_corpus.py). One case at a time; the smoke configs
of a case run concurrently, `--cores` permitting.

CLI (needs the OpenFOAM environment; RUNS THE FLOW SOLVER):
    python smoke.py <case_id> [...] --cores 0-11
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gamg_surrogate_test" / "scripts"))
sys.path.insert(0, str(HERE.parent / "family_study"))

from ax_batch import parse_cores  # noqa: E402
from gamg_config_full import FullGamgConfig  # noqa: E402
from run_case import run_case  # noqa: E402
from shipped_config import ShippedConfig  # noqa: E402

SYMMETRIC_ONLY = {"DIC", "FDIC", "DICGaussSeidel"}
ALL_SMOOTHERS = ["FDIC", "DIC", "DICGaussSeidel", "symGaussSeidel",
                 "nonBlockingGaussSeidel", "GaussSeidel"]
# runs in one ax_batch campaign: 6 anchors, 6 noise, 5 anchor twins,
# 1 Ax default, 8 panel, 7 Sobol, 49 BO (as in the family/BC studies)
CAMPAIGN_RUNS = 90   # v2: 9-10 anchors, 6 noise, ~8 anchor twins, default, 8 panel, shipped, 7 Sobol, 49 BO
LOAD_SLOWDOWN = 2.2   # measured, 8 concurrent serial runs (family_study)


def smoke_case(root: Path, cpus: list[str], timeout: int) -> dict:
    """root = meta/<case_id>; the case itself is data/<case_id>."""
    prep = json.loads((root / "prepare.json").read_text())
    case, field, n_procs = HERE / "data" / root.name, prep["field"], prep["n_procs"]
    default = prep["default_smoother"] or "GaussSeidel"
    configs = [FullGamgConfig(smoother=default)] + [
        FullGamgConfig(smoother=s) for s in ("DIC", "FDIC", "symGaussSeidel") if s != default]
    # the tutorial's own setup (shipped_config.py): checks the anchor works,
    # and gives a first look at GAMG vs a shipped PCG
    configs.append(ShippedConfig(solver=prep.get("shipped_solver", "GAMG"),
                                 smoother=prep.get("shipped_smoother")))
    regions = prep.get("regions") or None
    slots = [",".join(cpus[i:i + n_procs]) for i in range(0, len(cpus) - n_procs + 1, n_procs)]
    if not slots:
        raise SystemExit(f"{root.name}: needs {n_procs} cores, got {len(cpus)}")
    work = Path(f"/tmp/accelfoam_smoke_{root.name}")
    crit = prep["criterion"]

    keep_fn = False

    def run(i_cfg, criterion):
        i, cfg = i_cfg
        # keep_case only long enough to read the log; no field data is kept
        try:
            r = run_case(case, work / f"s{i}", cfg, cores=slots[i % len(slots)],
                         timeout_s=timeout, solver=prep["application"], field=field,
                         criterion=criterion, n_procs=n_procs, regions=regions,
                         strip_functions=not keep_fn, keep_case=True)
            log = (work / f"s{i}" / f"log.{prep['application']}").read_text(errors="ignore")
        finally:
            shutil.rmtree(work / f"s{i}", ignore_errors=True)
        d = dict(r.__dict__)
        d["asym_refused"] = "Unknown asymmetric matrix smoother" in log
        d["log_tail"] = log[-1500:]
        d["criterion"] = criterion
        return d

    # the default alone first: it settles the criterion for the others
    rows = [run((0, configs[0]), crit)]
    if not rows[0]["ok"] and "failed lookup of" in rows[0]["log_tail"]:
        # a BC/source reads a function object's output: keep them, run again
        keep_fn = True
        rows = [run((0, configs[0]), crit)]
    if crit == "residualControl" and not rows[0]["converged"] \
            and rows[0]["returncode"] == 0 and re.search(r"^End\s*$", rows[0]["log_tail"], re.M):
        # ran to endTime without meeting residualControl: judge by endTime
        # (criterion only decides `converged`, so the same run is re-judged)
        crit = "endTime"
        rows[0].update(converged=True, criterion=crit)
    # a default that failed or timed out decides the case: the other configs
    # would only spend up to `timeout` each to say the same (DLR_A_LTS: 5 h)
    d0_ok = rows[0]["ok"] and rows[0]["converged"] and rows[0]["p_solve_time"]
    rest = list(enumerate(configs))[1:] if d0_ok else []
    for start in range(0, len(rest), len(slots)):
        chunk = rest[start:start + len(slots)]
        with ThreadPoolExecutor(max_workers=len(chunk)) as ex:
            rows += list(ex.map(lambda ic: run(ic, crit), chunk))
    shutil.rmtree(work, ignore_errors=True)
    with open(root / "smoke.jsonl", "w") as fh:
        for d in rows:
            fh.write(json.dumps(d) + "\n")

    d0 = rows[0]
    ok0 = d0["ok"] and d0["converged"] and d0["p_solve_time"]
    dic = next((d for d in rows if d["config"]["smoother"] == "DIC"
                and not d["config"].get("shipped")), None)
    asym = bool(dic and dic["asym_refused"])
    smoothers = [s for s in ALL_SMOOTHERS if not (asym and s in SYMMETRIC_ONLY)]
    k = len(slots) if len(slots) >= 2 else 0
    proj_h = None
    if ok0 and k:
        proj_h = math.ceil(CAMPAIGN_RUNS / (k - 1)) * d0["wall_time"] * LOAD_SLOWDOWN / 3600
    verdict = {
        "case_id": root.name, "criterion": crit, "default_smoother": default,
        "n_procs": n_procs, "n_cells": d0["n_cells"],
        "default_ok": bool(ok0), "default_error": d0["error"],
        "default_wall_s": d0["wall_time"], "default_p_solve_s": d0["p_solve_time"],
        "p_solve_share": (d0["p_solve_time"] / d0["execution_time"]
                          if ok0 and d0["execution_time"] else None),
        "asymmetric": asym, "smoothers": smoothers,
        "shipped_ok": (bool(rows[-1]["ok"] and rows[-1]["converged"])
                       if rows[-1]["config"].get("shipped") else None),
        "smoke_rel": {("shipped" if d["config"].get("shipped") else d["config"]["smoother"]):
                      (d["p_solve_time"] / d0["p_solve_time"]
                                                if ok0 and d["ok"] and d["converged"]
                                                and d["p_solve_time"] else None)
                      for d in rows[1:]},
        "slots": len(slots), "projected_campaign_h": proj_h,
        "keep_functions": keep_fn,
    }
    if not ok0 and "timeout" in (d0["error"] or ""):
        verdict["status"] = "too_long"      # the default alone exceeds the smoke timeout
    elif not ok0:
        verdict["status"] = "default_failed"
    elif proj_h is not None and proj_h > 24:
        verdict["status"] = "too_long"
    else:
        verdict["status"] = "campaign"
    (root / "smoke.json").write_text(json.dumps(verdict, indent=1))
    return verdict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--cores", default="0-11")
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()
    cpus = parse_cores(a.cores)
    for c in a.cases:
        root = HERE / "meta" / Path(c).name
        prep = json.loads((root / "prepare.json").read_text())
        if prep["status"] != "ok":
            print(json.dumps({"case_id": root.name, "status": prep["status"]}))
            continue
        v = smoke_case(root, cpus, a.timeout)
        print(json.dumps({k: v[k] for k in ("case_id", "status", "criterion", "default_wall_s",
                                            "default_p_solve_s", "asymmetric",
                                            "projected_campaign_h", "smoke_rel")}), flush=True)


if __name__ == "__main__":
    main()
