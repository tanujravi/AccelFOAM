#!/usr/bin/env python3
"""
campaign.py

Steps 3 and 4 of the tutorial corpus: run the GAMG BO campaign
(../family_study/ax_batch.py) on prepared, smoked cases, ONE CASE AT A TIME.
Each case's settings come from meta/<case_id>/{prepare,smoke}.json:
solver, pressure field, criterion, shipped smoother, ranks per run, and the
smoother list (asymmetric matrices drop DIC/FDIC/DICGaussSeidel).

Concurrency: a batch fills --cores with runs of n_procs cores each
(ax_batch --procs-per-run), the reference run included. The Ax driver is
pinned to --driver-core, outside --cores.

Resumable: ax_batch resumes from results/<case_id>.jsonl; a finished case
is marked by results/<case_id>.done and skipped.

CLI (needs the OpenFOAM environment; RUNS THE FLOW SOLVER):
    python campaign.py CASE_ID [...] --cores 0-11 --driver-core 12
    python campaign.py --all-ready  --cores 0-11 --driver-core 12   # Step 4
    python campaign.py ... --dry-run          # print the commands only
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AX_BATCH = HERE.parent / "family_study" / "ax_batch.py"
PANEL = HERE.parent / "family_study" / "panel_ax.json"
PYTHON = HERE.parents[2] / ".venv" / "bin" / "python"
NOISE, SOBOL, BO = 6, 7, 49     # as in the family and BC studies


def settings(cid: str) -> dict:
    prep = json.loads((HERE / "meta" / cid / "prepare.json").read_text())
    smoke = json.loads((HERE / "meta" / cid / "smoke.json").read_text())
    return {"prep": prep, "smoke": smoke}


def ready_cases() -> list[str]:
    """Smoked cases cleared for a campaign, shortest projected campaign first."""
    out = []
    for f in sorted((HERE / "meta").glob("*/smoke.json")):
        v = json.loads(f.read_text())
        if v["status"] == "campaign":
            out.append((v["projected_campaign_h"] or 0, f.parent.name))
    return [c for _, c in sorted(out)]


def command(cid: str, cores: str, driver_core: str) -> list[str]:
    s = settings(cid)
    prep, smoke = s["prep"], s["smoke"]
    if smoke["status"] != "campaign":
        raise SystemExit(f"{cid}: smoke status {smoke['status']}, not cleared for a campaign")
    timeout = max(600, int(5 * 2.2 * smoke["default_wall_s"]))
    cmd = ["taskset", "-c", driver_core, str(PYTHON), str(AX_BATCH),
            str(HERE / "data" / cid), "--out", str(HERE / "results" / f"{cid}.jsonl"),
            "--cores", cores, "--procs-per-run", str(prep["n_procs"]),
            "--space", "v2", "--noise", str(NOISE), "--sobol", str(SOBOL), "--bo", str(BO),
            "--solver", prep["application"], "--field", prep["field"],
            "--criterion", smoke["criterion"], "--default-smoother", smoke["default_smoother"],
            "--smoothers", ",".join(smoke["smoothers"]), "--timeout", str(timeout),
            "--shipped", f"{prep.get('shipped_solver', 'GAMG')},{prep.get('shipped_smoother') or 'none'}"]
    if prep.get("regions"):
        cmd += ["--regions", ",".join(prep["regions"])]
    if smoke.get("keep_functions"):
        cmd += ["--keep-functions"]
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--all-ready", action="store_true")
    ap.add_argument("--cores", required=True)
    ap.add_argument("--driver-core", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cases = ready_cases() if a.all_ready else a.cases
    (HERE / "results").mkdir(exist_ok=True)
    for cid in cases:
        done = HERE / "results" / f"{cid}.done"
        if done.exists():
            print(f"[{cid}] done, skipped", flush=True)
            continue
        cmd = command(cid, a.cores, a.driver_core)
        print(" ".join(cmd), flush=True)
        if a.dry_run:
            continue
        log = HERE / "results" / f"{cid}.campaign.log"
        with open(log, "a") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                env={**__import__("os").environ, "OMP_NUM_THREADS": "1",
                                     "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}).returncode
        print(f"[{cid}] rc={rc}", flush=True)
        if rc == 0:
            done.write_text("ok\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
