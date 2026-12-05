"""Start the pitzDaily L2 re-measures (pre-restart rows of the first night,
see remeasure.py) as soon as an E-core is free, in PARALLEL with their
still-running campaigns -- the follow-up scheduler only re-measures after a
campaign has finished, which for these meshes would be ~08:00.

A core counts as free after 3 consecutive 20 s checks with nothing on it
(same rule as run_followup.py), which also keeps the two schedulers from
double-booking a core: whichever starts first makes it busy for the other.
"""
import os
import subprocess
import time

import run_followup as F

TODO = ["pitzDaily_struct_L2", "pitzDaily_unstruct_L2"]
idle: dict[int, int] = {}
procs: dict[str, tuple[int, subprocess.Popen]] = {}


def remeasured(mesh: str) -> bool:
    return (F.STUDY / "logs" / f"{mesh}.remeasure.done").exists()


while True:
    mine = {cpu for cpu, _ in procs.values()}
    busy = F.busy_cpus() | mine
    for c in F.E_CORES:
        idle[c] = idle.get(c, 0) + 1 if c not in busy else 0
    for m in TODO:
        if m in procs or remeasured(m):
            continue
        free = [c for c in F.E_CORES if idle[c] >= 3 and c not in mine]
        if not free:
            break
        cpu = free[0]
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        log = open(F.STUDY / "logs" / f"{m}.remeasure.log", "a")
        procs[m] = (cpu, subprocess.Popen(
            ["taskset", "-c", str(cpu), F.PY, str(F.S / "remeasure.py"), m, "--cores", str(cpu)],
            cwd=F.S, stdout=log, stderr=subprocess.STDOUT, env=env))
        idle[cpu] = 0
        mine.add(cpu)
        F.log(f"[l2-remeasure] started remeasure {m} on cpu {cpu}")
    if all(remeasured(m) or (m in procs and procs[m][1].poll() is not None) for m in TODO):
        break
    time.sleep(20)
F.log("[l2-remeasure] done")
