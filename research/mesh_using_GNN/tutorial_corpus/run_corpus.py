#!/usr/bin/env python3
"""
run_corpus.py

Unattended driver for the regenerated tutorial corpus (redesigned
2026-10-05, after ../scale_study/). It is started ONLY on Tanuj's go-ahead.

    systemd-run --user --unit=accelfoam-corpus --working-directory=$PWD bash -c \\
      'source /usr/lib/openfoam/openfoam2406/etc/bashrc >/dev/null 2>&1; \\
       export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1; \\
       exec ../../../.venv/bin/python run_corpus.py'

One case at a time, smallest first (cases already prepared go first,
ordered by cell count; then the rest in inventory order):
  base:  prepare -> size cap -> smoke -> v2 BO campaign (now if its projection
         is <= QUICK_H, else deferred; > 24 h is only listed)
  unstruct: the unstructured variant (unstruct.py: tri/tet + 3 prism layers,
         cell count matched to the base) -> smoke -> campaign, same rules.
  twin:  [postponed, ENABLE_TWINS = False] one refined twin per case,
         refinement chosen PER CASE. Factors are
         tried from the largest down (blockMesh route 2, 1.5, 1.25; refineMesh
         route 2 only). A factor is skipped before building if the twin's
         estimated campaign exceeds 24 h; after building, if the case is over
         MAX_CASE_GB, refineMesh degraded the mesh, or the twin's default run
         fails or is too slow, the next factor is tried. The twin runs on
         2 (2D) or 3 (3D) ranks, i.e. more processors for the finer mesh,
         with 3-4 runs per batch.
Then the deferred campaigns, shortest first, and export.

Cores (10-core budget): workers 0-8, driver 9. Disk guard as before: each
step checks free space, waits up to 30 min, then skips. No run keeps field
data. Log: results/corpus.log; per case: results/corpus_status.json.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from prepare import case_id, prepare, twin_route  # noqa: E402
import unstruct  # noqa: E402

# refined twins are postponed (Tanuj, 2026-10-05: "let us do the refined
# meshes later"); the unstructured variant runs for every case
ENABLE_TWINS = False
ENABLE_UNSTRUCT = False   # Tanuj 2026-10-14: tutorials as shipped only, unstructured variants left out

PY = str(HERE.parents[2] / ".venv" / "bin" / "python")
CORES, DRIVER, N_WORKERS = "0-8", "9", 9
QUICK_H, MAX_H = 3.0, 24.0
SMOKE_TIMEOUT = 3600
MIN_FREE_GB = 1.5
MAX_CASE_GB = 0.15
LOAD_SLOWDOWN = 2.5          # measured 2.2-2.8x under a full batch
CAMPAIGN_RUNS = 90
LOG = HERE / "results" / "corpus.log"
STATUS = HERE / "results" / "corpus_status.json"


def log(msg: str) -> None:
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def status(cid: str, **kw) -> None:
    st = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    st.setdefault(cid, {}).update(kw, t=time.strftime("%m-%d %H:%M"))
    STATUS.write_text(json.dumps(st, indent=1))


def free_gb() -> float:
    return shutil.disk_usage("/tmp").free / 1e9


def du_gb(p: Path) -> float:
    r = subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True)
    return int(r.stdout.split()[0]) / 1e9 if r.returncode == 0 else 0.0


def wait_for_disk(need_gb: float, what: str) -> bool:
    for _ in range(3):
        if free_gb() >= need_gb + MIN_FREE_GB:
            return True
        log(f"DISK wait {what}: needs {need_gb:.1f} GB, {free_gb():.1f} GB free")
        time.sleep(600)
    if free_gb() >= need_gb + MIN_FREE_GB:
        return True
    log(f"DISK skip {what}: {free_gb():.1f} GB free")
    return False


def run(cmd: list[str], logfile: Path) -> int:
    with open(logfile, "a") as fh:
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE).returncode


def meta(cid: str, name: str) -> dict | None:
    f = HERE / "meta" / cid / name
    return json.loads(f.read_text()) if f.exists() else None


def drop(cid: str, why: str) -> None:
    """Remove a case's prepared copy (keeping its meta) and record why."""
    shutil.rmtree(HERE / "data" / cid, ignore_errors=True)
    pj = HERE / "meta" / cid / "prepare.json"
    if pj.exists():
        p = json.loads(pj.read_text())
        p["status"] = why
        pj.write_text(json.dumps(p, indent=1))
    status(cid, stage=why)


def do_smoke(cid: str) -> dict | None:
    v = meta(cid, "smoke.json")
    if v is None:
        if not wait_for_disk(du_gb(HERE / "data" / cid) * 5, f"smoke {cid}"):
            status(cid, stage="skipped_disk")
            return None
        status(cid, stage="smoke")
        rc = run([PY, "smoke.py", cid, "--cores", CORES, "--timeout", str(SMOKE_TIMEOUT)],
                 HERE / "results" / "corpus_smoke.out")
        v = meta(cid, "smoke.json")
        if v is None:
            status(cid, stage=f"smoke_rc{rc}")
            log(f"smoke {cid}: no verdict (rc={rc})")
            return None
    status(cid, stage=f"smoked:{v['status']}", projected_h=v.get("projected_campaign_h"))
    log(f"smoke {cid}: {v['status']} proj={v.get('projected_campaign_h')}")
    return v


def do_campaign(cid: str) -> None:
    if (HERE / "results" / f"{cid}.done").exists():
        return
    n_procs = meta(cid, "prepare.json")["n_procs"]
    need = du_gb(HERE / "data" / cid) * (N_WORKERS // n_procs + 1)
    if not wait_for_disk(need, f"campaign {cid}"):
        status(cid, stage="skipped_disk")
        return
    status(cid, stage="campaign")
    log(f"campaign {cid}")
    rc = run(["taskset", "-c", DRIVER, PY, "campaign.py", cid, "--cores", CORES,
              "--driver-core", DRIVER], HERE / "results" / "corpus_campaign.out")
    ok = rc == 0 and (HERE / "results" / f"{cid}.done").exists()
    status(cid, stage="campaign_done" if ok else f"campaign_rc{rc}")
    log(f"campaign {cid} rc={rc}")


def schedule(cid: str, v: dict, deferred: list) -> None:
    h = v.get("projected_campaign_h") or 0
    if h <= QUICK_H:
        do_campaign(cid)
    elif h <= MAX_H:
        deferred.append((h, cid))
    else:
        status(cid, stage="too_long", projected_h=h)
        log(f"too_long {cid}: {h:.1f} h projected")


def prepare_base(cid: str, path: str) -> dict | None:
    p = meta(cid, "prepare.json")
    if p is None:
        if not wait_for_disk(0.5, f"prepare {cid}"):
            status(cid, stage="skipped_disk")
            return None
        t0 = time.time()
        p = prepare(path, HERE, CORES)
        log(f"prepare {cid}: {p['status']} cells={p.get('n_cells')} procs={p.get('n_procs')} "
            f"{time.time() - t0:.0f}s")
        status(cid, stage=f"prepared:{p['status']}", n_cells=p.get("n_cells"))
    if p["status"] != "ok":
        return None
    size = du_gb(HERE / "data" / cid)
    if size > MAX_CASE_GB:
        drop(cid, "too_large")
        log(f"too_large {cid}: {size * 1000:.0f} MB")
        return None
    return p


def build_twin(row: dict, base: dict, base_smoke: dict, deferred: list) -> None:
    """The refined twin of one case, refinement chosen per case."""
    path, bcid = row["path"], base["case_id"]
    dim = 2 if row["dim"] == "2D" else 3
    route2 = twin_route(row, 2.0)
    factors = [2.0, 1.5, 1.25] if route2 == "blockMesh" else ([2.0] if route2 else [])
    if not factors:
        status(bcid, twin="no_route")
        return
    for f in factors:
        tcid = f"{bcid}__ref{f:g}"
        if (HERE / "results" / f"{tcid}.done").exists():
            return
        ratio = f ** dim
        tprocs = 2 if ratio <= 4.0 else 3
        # estimate before building: cost per run ~ cells / ranks (x f more steps
        # for a transient case, as an adaptive time step follows the Courant number)
        steps = f if row["steady"] == "transient" else 1.0
        est_wall = base_smoke["default_wall_s"] * base["n_procs"] * ratio * steps / tprocs
        slots = N_WORKERS // tprocs
        est_h = math.ceil(CAMPAIGN_RUNS / (slots - 1)) * est_wall * LOAD_SLOWDOWN / 3600
        if est_h > MAX_H:
            log(f"twin {tcid}: est {est_h:.1f} h > {MAX_H} h, next factor")
            continue
        p = meta(tcid, "prepare.json")
        if p is None:
            if not wait_for_disk(du_gb(HERE / "data" / bcid) * ratio * 2, f"prepare {tcid}"):
                status(tcid, stage="skipped_disk")
                return
            p = prepare(path, HERE, CORES, refine=f, twin_procs=tprocs)
            log(f"prepare {tcid}: {p['status']} cells={p.get('n_cells')} procs={p.get('n_procs')}"
                f" route={p.get('refine', {}).get('route')}")
        if p["status"] != "ok":
            drop(tcid, p["status"])
            log(f"twin {tcid}: {p['status']}: {p['notes'][-1] if p['notes'] else ''}")
            continue
        got = (p.get("n_cells") or 0) / max(1, base.get("n_cells") or 1)
        if not 0.7 * ratio <= got <= 1.3 * ratio:
            # the scaled blockMeshDict was not the one Allrun used (e.g. `blockMesh -dict ...`)
            drop(tcid, "refine_mismatch")
            log(f"twin {tcid}: cell ratio {got:.2f}, expected {ratio:.2f}; next factor")
            continue
        if du_gb(HERE / "data" / tcid) > MAX_CASE_GB:
            drop(tcid, "too_large")
            log(f"twin {tcid}: too large, next factor")
            continue
        v = do_smoke(tcid)
        if not v or v["status"] != "campaign":
            drop(tcid, f"smoke_{v['status'] if v else 'none'}")
            log(f"twin {tcid}: smoke {v['status'] if v else 'none'}, next factor")
            continue
        status(bcid, twin=tcid)
        schedule(tcid, v, deferred)
        return
    status(bcid, twin="none_feasible")
    log(f"twin of {bcid}: no feasible refinement")


def build_unstruct(base: dict, deferred: list) -> None:
    """The unstructured (tri/tet + prism-layer) variant of one case."""
    bcid = base["case_id"]
    ucid = f"{bcid}__unstruct"
    if (HERE / "results" / f"{ucid}.done").exists():
        return
    p = meta(ucid, "prepare.json")
    if p is None:
        if not wait_for_disk(du_gb(HERE / "data" / bcid) * 3, f"unstruct {ucid}"):
            status(ucid, stage="skipped_disk")
            return
        t0 = time.time()
        p = unstruct.build(bcid)
        log(f"unstruct {ucid}: {p['status']} cells={p.get('n_cells')} "
            f"{time.time() - t0:.0f}s {p['notes'][-1] if p['notes'] else ''}")
        status(ucid, stage=f"prepared:{p['status']}", n_cells=p.get("n_cells"))
    if p["status"] != "ok":
        return
    if du_gb(HERE / "data" / ucid) > MAX_CASE_GB:
        drop(ucid, "too_large")
        return
    v = do_smoke(ucid)
    level = (p.get("unstruct") or {}).get("robust", {}).get("level", 0)
    while v and v["status"] == "default_failed" and level < max(unstruct.ROBUST):
        # tet/prism mesh diverged with the tutorial's structured-mesh settings:
        # more non-orthogonal correction, then smoke again
        level += 1
        unstruct.make_robust(ucid, level)
        for f in ("smoke.json", "smoke.jsonl"):
            (HERE / "meta" / ucid / f).unlink(missing_ok=True)
        log(f"unstruct {ucid}: default failed, robust level {level}")
        v = do_smoke(ucid)
    if not v or v["status"] != "campaign":
        # a tet + prism mesh may not run with the tutorial's settings: a
        # result, recorded in smoke.json; the prepared copy is not kept
        shutil.rmtree(HERE / "data" / ucid, ignore_errors=True)
        return
    schedule(ucid, v, deferred)


def main() -> None:
    (HERE / "results").mkdir(exist_ok=True)
    log("=== run_corpus start")
    rows = [r for r in csv.DictReader(open(HERE / "inventory.csv")) if r["status"] == "candidate"]
    prepared, todo = [], []
    for r in rows:
        cid = case_id(r["path"])
        p = meta(cid, "prepare.json")
        (prepared if p and p["status"] == "ok" else todo).append(
            ((p or {}).get("n_cells") or 0, cid, r))
    deferred: list = []
    for _, cid, row in sorted(prepared, key=lambda x: x[0]) + todo:
        try:
            base = prepare_base(cid, row["path"])
            if base is None:
                continue
            v = do_smoke(cid)
            if not v or v["status"] != "campaign":
                continue
            schedule(cid, v, deferred)
            if ENABLE_UNSTRUCT:
                build_unstruct(base, deferred)
            if ENABLE_TWINS:
                build_twin(row, base, v, deferred)
        except Exception:  # noqa: BLE001
            status(cid, stage="error")
            log(f"ERROR {cid}\n{traceback.format_exc()}")
    for _, cid in sorted(deferred):
        try:
            do_campaign(cid)
        except Exception:  # noqa: BLE001
            log(f"ERROR campaign {cid}\n{traceback.format_exc()}")
    try:
        run([PY, "export.py"], LOG)
    except Exception:  # noqa: BLE001
        log(f"ERROR export\n{traceback.format_exc()}")
    log("=== run_corpus done")
    (HERE / "results" / "CORPUS_DONE").write_text(time.strftime("%c") + "\n")


if __name__ == "__main__":
    main()
