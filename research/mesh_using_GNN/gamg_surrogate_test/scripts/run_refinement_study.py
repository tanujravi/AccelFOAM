"""
run_refinement_study.py

Runs the refinement (Test 1) and jitter (Test 2) studies' solver work: a
queue of per-mesh jobs drained by one worker per allowed CPU, each worker's
solver runs pinned to its CPU with taskset.

    stage 1  "campaign"  bo_campaign.py per mesh: anchors, noise floor,
                         common panel, BO with drift re-runs. Seed-replicate
                         jitter meshes (suffix "s2") skip BO: --trials 0.
    stage 2  "cross"     cross_eval.py per mesh (needs all of stage 1)

CORES. The default cap is 4 (Tanuj's standing rule); more needs an explicit
--max-cores, given only when he grants it. The machine is a hybrid i7-12700H
(P-cores 0-11 as 6 x 2 hyperthreads, E-cores 12-19), and relative config
costs can differ between core types, so:
  - one mesh's runs ALL stay on one core type: its campaign is one process
    on one CPU, and its cross-evaluation is queued to the same core type
    (recorded in the campaign's done-marker);
  - P workers take the largest meshes first, E workers the smallest, so the
    expensive meshes are never stuck on slow cores.
See refinement_study/results/probe.md for the measured P/E and
hyperthreading factors behind the chosen layout.

Each job is a separate process writing results/<mesh>.jsonl and
logs/<mesh>.<stage>.log; a finished job is not re-run (--force redoes it).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / "refinement_study"
PY = sys.executable
MESH_RE = re.compile(r"^(?P<geom>[A-Za-z0-9]+)_(?P<fam>struct|unstruct)_L(?P<lvl>\d)"
                     r"(?P<jit>_j[\d.]+s(?P<seed>\d))?"
                     # other variation strategies of the same case (grading,
                     # Reynolds number, initial field ...), e.g. _vgrade3
                     r"(?P<var>_v(?P<vname>[A-Za-z0-9.]+))?$")

CAMPAIGN_ARGS = [
    # cost = TOTAL pressure-solve time over the run (every outer iteration's
    # solve, summed by OpenFOAM's profiler). Not total run time: on the first
    # campaign the non-pressure 78% of the run carried no GAMG signal and
    # drifted 10% over the campaign -- as large as the whole GAMG effect.
    "--space", "full", "--metric", "p_solve_time", "--require-converged",
    "--noise", "4", "--drift-every", "25", "--timeout", "2400",
]


def meshes(names: list[str] | None) -> list[Path]:
    found = sorted(p for p in (STUDY / "data").iterdir()
                   if p.is_dir() and MESH_RE.match(p.name))
    return [p for p in found if not names or p.name in names]


def is_replicate(mesh: Path) -> bool:
    m = MESH_RE.match(mesh.name)
    return bool(m.group("jit")) and m.group("seed") != "1"


def siblings(mesh: Path) -> list[Path]:
    """Meshes whose top configs get cross-evaluated on `mesh`.

    refinement group: same geometry, all un-jittered levels, both families
    jitter group:     same geometry AND family, the L1 base + its variants
    An un-jittered L1 mesh is in both groups.
    """
    me = MESH_RE.match(mesh.name)
    out = []
    for other in meshes(None):
        if other.name == mesh.name:
            continue
        o = MESH_RE.match(other.name)
        if o.group("geom") != me.group("geom"):
            continue
        plain = lambda g: not g.group("jit") and not g.group("var")
        refinement = plain(me) and plain(o)
        # jitter / strategy group: same family and level, at least one is a
        # variant -- i.e. the base mesh and all its variants
        variant = (o.group("fam") == me.group("fam") and o.group("lvl") == me.group("lvl")
                   and (not plain(me) or not plain(o)))
        if refinement or variant:
            out.append(other)
    return out


def n_cells(case: Path) -> int:
    head = (case / "constant" / "polyMesh" / "owner").read_text(errors="ignore")[:2000]
    return int(re.search(r"nCells:(\d+)", head).group(1))


def core_type(cpu: int) -> str:
    return "P" if cpu < 12 else "E"


def job_cmd(stage: str, mesh: Path, cpu: int, args) -> list[str]:
    results = STUDY / "results"
    if stage == "campaign":
        # Ax (ax_campaign.py, after JanisGeise/BayesOpt_solverSettings) --
        # replaced Optuna TPE (bo_campaign.py) after TPE locked onto
        # GaussSeidel on pitzDaily 12k. Seed replicates get anchors + noise +
        # panel only: they exist to measure landscape noise, not to optimize.
        rep = is_replicate(mesh)
        return [PY, str(HERE / "ax_campaign.py"), str(mesh),
                "--out", str(results / f"{mesh.name}.jsonl"),
                "--cores", str(cpu), "--panel", str(STUDY / "panel_ax.json"),
                "--sobol", "0" if rep else str(args.sobol),
                "--bo", "0" if rep else str(args.bo),
                "--repeat", str(args.repeat), "--seed", "0"]
    return [PY, str(HERE / "cross_eval.py"), str(mesh),
            "--siblings", *[str(s) for s in siblings(mesh)],
            "--results", str(results), "--cores", str(cpu)]


def done_marker(stage: str, mesh: Path) -> Path:
    return STUDY / "logs" / f"{mesh.name}.{stage}.done"


_lock = threading.Lock()


def run_job(stage: str, mesh: Path, cpu: int, args) -> None:
    log = STUDY / "logs" / f"{mesh.name}.{stage}.log"
    t0 = time.time()
    print(f"[cpu {cpu} {core_type(cpu)}] start {mesh.name} ({stage})", flush=True)
    # Pin the WHOLE job -- the Python driver too, not just its solver runs --
    # and keep PyTorch single-threaded. Otherwise the Ax/BoTorch GP fits
    # (multi-threaded torch) run on whatever cores are free and steal time
    # from solvers on OTHER campaigns' cores, inflating their timings at
    # random (found 2026-10-02: drivers at 76-113% CPU on foreign cores).
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    with open(log, "a") as fh:
        rc = subprocess.run(["taskset", "-c", str(cpu), *job_cmd(stage, mesh, cpu, args)],
                            stdout=fh, stderr=subprocess.STDOUT, cwd=HERE,
                            env=env).returncode
    if rc == 0:
        done_marker(stage, mesh).write_text(json.dumps(
            {"seconds": time.time() - t0, "cpu": cpu, "core_type": core_type(cpu)}))
    print(f"[cpu {cpu}] {'done' if rc == 0 else f'FAILED rc={rc}'} {mesh.name} "
          f"after {(time.time() - t0) / 60:.1f} min -> {log}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["campaign", "cross"], required=True)
    ap.add_argument("--meshes", nargs="+", help="subset of mesh names (default: all)")
    ap.add_argument("--p-cores", type=int, nargs="*", default=[0, 2, 4, 6],
                    help="P-core CPUs, one per physical core is cleanest (0 2 4 6 8 10)")
    ap.add_argument("--e-cores", type=int, nargs="*", default=[])
    ap.add_argument("--max-cores", type=int, default=4,
                    help="safety cap; raise only when Tanuj grants more cores")
    ap.add_argument("--sobol", type=int, default=10)
    ap.add_argument("--bo", type=int, default=50)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--geom-core", nargs="*", default=[],
                    help="pin each geometry to one core type, e.g. "
                         "pitzDaily=E squareBend=P. Keeps a geometry's whole "
                         "ladder + jitter variants on ONE microarchitecture, "
                         "since relative config costs can differ P vs E.")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cpus = args.p_cores + args.e_cores
    if len(cpus) > args.max_cores:
        sys.exit(f"refusing: {len(cpus)} cores requested, cap is {args.max_cores}")
    if any(core_type(c) != "P" for c in args.p_cores) or any(core_type(c) != "E" for c in args.e_cores):
        sys.exit("--p-cores must be in 0-11 and --e-cores in 12-19")
    if args.stage == "campaign" and not (STUDY / "panel_ax.json").exists():
        sys.exit(f"missing {STUDY / 'panel_ax.json'}; run ax_campaign.py --write-panel")
    (STUDY / "results").mkdir(exist_ok=True)
    (STUDY / "logs").mkdir(exist_ok=True)

    todo = [m for m in meshes(args.meshes)
            if args.force or not done_marker(args.stage, m).exists()]
    todo.sort(key=n_cells, reverse=True)

    # per-core-type queues. Campaign: one shared queue, P takes from the
    # large end, E from the small end. Cross: each mesh goes back to the
    # core type its campaign ran on.
    geom_core = dict(kv.split("=") for kv in args.geom_core)
    if args.stage == "campaign" and geom_core:
        queues = {"P": deque(), "E": deque()}
        for m in todo:
            queues[geom_core[MESH_RE.match(m.name).group("geom")]].append(m)
        # largest first within each type (workers pop from the left)
        for t in queues:
            queues[t] = deque(sorted(queues[t], key=n_cells, reverse=True))
    elif args.stage == "campaign":
        shared = deque(todo)
        queues = {"P": shared, "E": shared}
    else:
        queues = {"P": deque(), "E": deque()}
        for m in todo:
            mark = done_marker("campaign", m)
            if not mark.exists():
                # overnight: a failed campaign must not block the others
                print(f"SKIP {m.name}: no finished campaign (see its log)", flush=True)
                continue
            queues[json.loads(mark.read_text())["core_type"]].append(m)
    print(f"{len(todo)} {args.stage} jobs; P-cores {args.p_cores}, E-cores {args.e_cores}",
          flush=True)

    def worker(cpu: int) -> None:
        t = core_type(cpu)
        while True:
            with _lock:
                q = queues[t]
                if not q:
                    return
                mesh = q.popleft() if (t == "P" or geom_core) else q.pop()
            run_job(args.stage, mesh, cpu, args)

    threads = [threading.Thread(target=worker, args=(c,)) for c in cpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()


if __name__ == "__main__":
    main()
