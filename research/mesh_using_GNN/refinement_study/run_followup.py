"""
run_followup.py -- the study's scheduler (replaced the main batch unit on the
first night, see logs/notes.txt).

Each loop (20 s):
  1. re-pin every job's Python driver to its own core (see repin_campaigns);
  2. start jobs on idle cores of the RIGHT TYPE (pitzDaily -> E-cores,
     squareBend -> P-cores; a geometry stays on one microarchitecture), in
     priority order:
       campaign   meshes listed in pending.txt (resumes from its JSONL)
       remeasure  meshes whose campaign spanned the first-night restart
       confirm    fresh, repeated runs of each group's candidate set
                  (confirm.py) -- capped at CONFIRM_CAP per core type, so
                  contention, and with it timing noise, stays lower;
  3. every 10 min, rebuild the confirmation candidate sets
     (build_confirm_sets.py) as groups complete, and refresh the analysis.

A core is idle after 3 consecutive checks with no job owning it and no solver
on it. Ends when nothing runs, nothing can start, and the separately launched
L2 units are finished; then a final analysis.

(The earlier early-cross step is gone: confirmation re-measures every
sibling's top configs 3x without selection bias, which supersedes single-run
cross-evaluation.)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

STUDY = Path(__file__).resolve().parent
S = STUDY.parent / "gamg_surrogate_test" / "scripts"
PY = "/home/tanuj/projects/AccelFOAM/.venv/bin/python"
P_CORES, E_CORES = [0, 2, 4, 6, 8, 10], list(range(12, 20))
TYPE = {"pitzDaily": "E", "squareBend": "P"}
CONFIRM_CAP = 4
LOG = STUDY / "logs" / "followup.log"
OTHER_UNITS = ("accelfoam-camp-pitzDaily_struct_L2", "accelfoam-camp-pitzDaily_unstruct_L2",
               "accelfoam-l2-remeasure", "accelfoam-remeasure-sbL2")
sys.path.insert(0, str(S))
import run_refinement_study as RRS  # noqa: E402
import remeasure  # noqa: E402


def log(msg: str) -> None:
    with open(LOG, "a") as fh:
        fh.write(f"{time.strftime('%F %T')} {msg}\n")


def _procs():
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = [a.decode(errors="ignore") for a in (d / "cmdline").read_bytes().split(b"\0") if a]
        except OSError:
            continue
        yield d, argv


JOB_SCRIPTS = ("ax_campaign.py", "remeasure.py", "confirm.py", "cross_eval.py")


def busy_cpus() -> set[int]:
    """Cores owned by a running job (its --cores argument) plus cores with a
    solver on them. Solver activity alone is not enough: a campaign fitting
    its Ax model can run no solver for a minute."""
    busy = set()
    for _, argv in _procs():
        if any(a.endswith(JOB_SCRIPTS) for a in argv) and "--cores" in argv:
            busy.add(int(argv[argv.index("--cores") + 1]))
    out = subprocess.run(["ps", "-C", "simpleFoam", "-o", "psr="], capture_output=True,
                         text=True).stdout
    return busy | {int(x) for x in out.split()}


def repin_campaigns() -> None:
    """Pin every job's Python driver (all threads) to its --cores core."""
    for d, argv in _procs():
        if len(argv) > 1 and argv[1].endswith(JOB_SCRIPTS) and "--cores" in argv:
            subprocess.run(["taskset", "-a", "-cp", argv[argv.index("--cores") + 1], d.name],
                           capture_output=True)


def done(mesh: str, what: str = "campaign") -> bool:
    return (STUDY / "logs" / f"{mesh}.{what}.done").exists()


def needs_remeasure(mesh: str) -> bool:
    return remeasure.restart_boundary(mesh) > 0 and not done(mesh, "remeasure")


def needs_confirm(mesh: str) -> bool:
    f = STUDY / "confirm" / f"{mesh}.json"
    if not f.exists():
        return False
    n = len(json.loads(f.read_text()))
    marker = STUDY / "logs" / f"{mesh}.confirm.done"
    # the marker holds the number of configs confirmed (incl. the default);
    # a candidate set that has grown since needs another pass
    return not marker.exists() or int(marker.read_text().strip() or 0) < n


def unit_active(u: str) -> bool:
    return subprocess.run(["systemctl", "--user", "is-active", u], capture_output=True,
                          text=True).stdout.strip() == "active"


def main() -> None:
    running: dict[tuple[str, str], tuple[subprocess.Popen, int]] = {}
    idle: dict[int, int] = {}
    tried_campaign: set[str] = set()
    last_build = 0.0
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    log("scheduler started (campaign / remeasure / confirm)")
    while True:
        pending_file = STUDY / "pending.txt"
        pending = [l.strip() for l in pending_file.read_text().splitlines()
                   if l.strip() and not l.startswith("#")] if pending_file.exists() else []
        repin_campaigns()
        for key, (proc, cpu) in list(running.items()):
            if proc.poll() is not None:
                log(f"{key[0]} {key[1]} on cpu {cpu} exited rc={proc.returncode}")
                if key[0] == "campaign":
                    tried_campaign.add(key[1])
                del running[key]
        busy = busy_cpus() | {cpu for _, cpu in running.values()}
        for c in P_CORES + E_CORES:
            idle[c] = idle.get(c, 0) + 1 if c not in busy else 0

        if time.time() - last_build > 600:
            subprocess.run([PY, str(S / "build_confirm_sets.py")], cwd=S,
                           stdout=open(LOG, "a"), stderr=subprocess.DEVNULL, env=env)
            subprocess.run([PY, str(S / "analyse_refinement.py")], cwd=S,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
            last_build = time.time()
            log("candidate sets rebuilt, analysis refreshed")

        names = [m.name for m in RRS.meshes(None)]
        jobs = [("campaign", m) for m in pending
                if not done(m) and (STUDY / "data" / m).is_dir() and m not in tried_campaign]
        jobs += [("remeasure", m) for m in names if done(m) and needs_remeasure(m)]
        jobs += [("confirm", m) for m in names if needs_confirm(m)]
        jobs = [j for j in jobs if j not in running]
        for kind, m in jobs:
            want = TYPE[m.split("_")[0]]
            pool = P_CORES if want == "P" else E_CORES
            if kind == "confirm" and sum(1 for (k, _), (_, c) in running.items()
                                         if k == "confirm" and c in pool) >= CONFIRM_CAP:
                continue
            taken = {cpu for _, cpu in running.values()}
            free = [c for c in pool if idle.get(c, 0) >= 3 and c not in taken]
            if not free:
                continue
            cpu = free[0]
            if kind == "campaign":
                flag = "--p-cores" if want == "P" else "--e-cores"
                other = "--e-cores" if want == "P" else "--p-cores"
                cmd = [PY, str(S / "run_refinement_study.py"), "--stage", "campaign",
                       "--meshes", m, flag, str(cpu), other, "--max-cores", "1", "--repeat", "1"]
                logf = open(LOG, "a")
            else:
                script = "remeasure.py" if kind == "remeasure" else "confirm.py"
                cmd = ["taskset", "-c", str(cpu), PY, str(S / script), m, "--cores", str(cpu)]
                logf = open(STUDY / "logs" / f"{m}.{kind}.log", "a")
            running[(kind, m)] = (subprocess.Popen(cmd, cwd=S, stdout=logf,
                                                   stderr=subprocess.STDOUT, env=env), cpu)
            idle[cpu] = 0
            log(f"started {kind} {m} on cpu {cpu}")
        if not running and not jobs and not any(unit_active(u) for u in OTHER_UNITS):
            break
        time.sleep(20)
    subprocess.run([PY, str(S / "build_confirm_sets.py")], cwd=S, stdout=open(LOG, "a"),
                   stderr=subprocess.DEVNULL, env=env)
    # sets may have grown on this final build (e.g. the last group completed)
    if any(needs_confirm(m.name) for m in RRS.meshes(None)):
        log("final build added candidates; restart the scheduler to confirm them")
    subprocess.run([PY, str(S / "analyse_refinement.py")], cwd=S,
                   stdout=subprocess.DEVNULL, stderr=open(LOG, "a"), env=env)
    log("scheduler done")


if __name__ == "__main__":
    sys.exit(main())
