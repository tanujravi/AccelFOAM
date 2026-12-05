"""
probe_timing.py

Timing probe for the refinement + jitter studies, run BEFORE any BO: the
DEFAULT GAMG config once per mesh, to (1) check every mesh converges under
the study's residualControl, (2) measure what one run costs, and (3) project
how long the full campaigns would take at different worker counts.

The machine is an i7-12700H, which is HYBRID:
    CPUs 0-11   6 performance cores x 2 hyperthreads (siblings 0/1, 2/3, ...)
    CPUs 12-19  8 efficiency cores, 3.5 GHz max
so "N workers" is not one number -- it matters which cores. The probe
measures the three effects that decide the worker count:

  phase A (machine otherwise idle, one run at a time)
      the 112k struct mesh on a P-core, then on an E-core  -> P/E speed ratio
      the 112k unstruct mesh on a P-core                    -> its own cost
  phase B (all meshes at once, 15 workers: 6 P-core primaries + 8 E-cores
           + CPU 1, the hyperthread sibling of CPU 0)
      every mesh once; the 112k struct mesh is ALSO run on CPU 0 and CPU 1
      together, i.e. on both hyperthreads of one P-core under full load
      -> contention factor and hyperthreading penalty

Default config only -- no BO, nothing searched. Rows go to
refinement_study/results/probe.jsonl, the summary + projection to probe.md.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import threading
from collections import deque
from pathlib import Path

from gamg_config_full import FullGamgConfig
from run_case import run_case

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / "refinement_study"
OUT = STUDY / "results" / "probe.jsonl"
P_PRIMARY = [0, 2, 4, 6, 8, 10]
E_CORES = list(range(12, 20))
BIG = "squareBend_struct_L2"
BIG_U = "squareBend_unstruct_L2"
TIMEOUT = 2400

# runs per mesh, from the study design (README): anchors + noise + panel +
# BO + drift; replicate meshes run anchors + noise + panel only
RUNS_CAMPAIGN = 6 + 4 + 30 + 150 + 6
RUNS_REPLICATE = 6 + 4 + 30
RUNS_CROSS = 17  # ~top-3 x siblings + 2 defaults; refined after stage 1


def core_type(cpu: int) -> str:
    return "P" if cpu < 12 else "E"


def meshes() -> list[Path]:
    return sorted(p for p in (STUDY / "data").iterdir()
                  if p.is_dir() and re.search(r"_L\d(_j[\d.]+s\d)?$", p.name))


def n_cells(case: Path) -> int:
    head = (case / "constant" / "polyMesh" / "owner").read_text(errors="ignore")[:2000]
    return int(re.search(r"nCells:(\d+)", head).group(1))


_lock = threading.Lock()


def run_one(case: Path, cpu: int, phase: str) -> dict:
    r = run_case(case, Path(f"/tmp/accelfoam_probe/{case.name}_{cpu}_{phase}"),
                 FullGamgConfig(), cores=str(cpu), timeout_s=TIMEOUT)
    d = dict(r.__dict__)
    d.update(case_name=case.name, phase=phase, cpu=cpu, core_type=core_type(cpu))
    with _lock:
        with open(OUT, "a") as fh:
            fh.write(json.dumps(d) + "\n")
    print(f"  [{phase}] {case.name:34s} cpu {cpu:2d} ({core_type(cpu)}) "
          f"{r.execution_time}s exec, {r.simple_iterations} iters, "
          f"converged={r.converged} ok={r.ok}", flush=True)
    return d


def phase_a(by_name: dict[str, Path]) -> None:
    print("phase A: idle-machine references", flush=True)
    run_one(by_name[BIG], 0, "A_alone_P")
    run_one(by_name[BIG], 12, "A_alone_E")
    run_one(by_name[BIG_U], 0, "A_alone_P")


def phase_b(all_meshes: list[Path], by_name: dict[str, Path]) -> None:
    print("phase B: every mesh once, 15 workers", flush=True)
    # P-core primaries take the largest meshes, E-cores the smallest
    jobs = deque(sorted(all_meshes, key=n_cells, reverse=True))

    def worker(cpu: int, from_front: bool) -> None:
        while True:
            with _lock:
                if not jobs:
                    return
                case = jobs.popleft() if from_front else jobs.pop()
            run_one(case, cpu, "B_batch")

    threads = [threading.Thread(target=worker, args=(c, True)) for c in P_PRIMARY[1:]]
    threads += [threading.Thread(target=worker, args=(c, False)) for c in E_CORES]
    # CPU 0 and CPU 1 = both hyperthreads of one P-core, same mesh, same time
    threads += [threading.Thread(target=run_one, args=(by_name[BIG], 0, "B_ht_pair")),
                threading.Thread(target=run_one, args=(by_name[BIG], 1, "B_ht_pair"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # the two HT runs finish early; let CPU 0/1 sit idle rather than pick up
    # more work, so their measurement is not entangled with queue order


# ---------------------------------------------------------------------------
# summary + projection
# ---------------------------------------------------------------------------
def prior_inflation() -> float:
    """Mean BO-trial wall time / default wall time, from the earlier
    618-row campaign: how much slower an average explored config is than the
    default. Crude (different space, p-time objective), used only to inflate
    the projection."""
    ratios = []
    for f in (HERE.parent / "results").glob("bo_*.jsonl"):
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        d = [r["wall_time"] for r in rows if r["phase"] == "anchor"][:1]
        bo = [r["wall_time"] for r in rows if r["phase"] == "bo"]
        if d and bo:
            ratios.append(statistics.mean(bo) / d[0])
    return statistics.mean(ratios) if ratios else 1.5


def lpt_makespan(durations: list[float], speeds: list[float]) -> float:
    """Longest-processing-time-first onto workers with relative speeds."""
    load = [0.0] * len(speeds)
    for d in sorted(durations, reverse=True):
        i = min(range(len(speeds)), key=lambda k: load[k] + d / speeds[k])
        load[i] += d / speeds[i]
    return max(load)


def summarize() -> str:
    rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    t = lambda r: r.get("execution_time") or r["wall_time"]
    a_p = [t(r) for r in rows if r["phase"] == "A_alone_P" and r["case_name"] == BIG]
    a_e = [t(r) for r in rows if r["phase"] == "A_alone_E" and r["case_name"] == BIG]
    ht = [t(r) for r in rows if r["phase"] == "B_ht_pair"]
    pe = a_e[0] / a_p[0] if a_p and a_e else float("nan")
    ht_f = statistics.mean(ht) / a_p[0] if ht and a_p else float("nan")

    md = ["# Timing probe (default GAMG config, one run per mesh)\n",
          "CPU: i7-12700H hybrid -- P-cores 0-11 (6 cores x 2 hyperthreads), "
          "E-cores 12-19.\n",
          "## The 112k-cell mesh\n",
          "| run | time (s) |", "|---|---|"]
    for r in rows:
        if r["case_name"] in (BIG, BIG_U) and r["phase"] != "B_batch":
            md.append(f"| {r['case_name']} {r['phase']} cpu {r['cpu']} | {t(r):.1f} |")
    md += ["", f"- E-core / P-core time ratio: **{pe:.2f}**",
           f"- both hyperthreads of one P-core busy, under full load, vs P-core alone: "
           f"**{ht_f:.2f}x**", ""]

    md += ["## Every mesh (phase B, under 15-way load)\n",
           "| mesh | cells | cpu | converged | SIMPLE iters | exec s | P-equiv s | p-solve share | GAMG its/call |",
           "|---|---|---|---|---|---|---|---|---|"]
    pequiv: dict[str, float] = {}
    for r in sorted((r for r in rows if r["phase"] == "B_batch"), key=lambda r: r["n_cells"] or 0):
        pe_s = t(r) / (pe if r["core_type"] == "E" and pe == pe else 1.0)
        pequiv[r["case_name"]] = pe_s
        share = (r["p_solve_time"] / t(r)) if r.get("p_solve_time") else float("nan")
        itc = r["p_iterations_mean"] or float("nan")
        md.append(f"| {r['case_name']} | {r['n_cells']} | {r['cpu']} ({r['core_type']}) | "
                  f"{r['converged']} | {r['simple_iterations']} | {t(r):.1f} | {pe_s:.1f} | "
                  f"{share:.0%} | {itc:.2f} |")
    bad = [r["case_name"] for r in rows if r["phase"] == "B_batch" and not (r["ok"] and r["converged"])]
    md += ["", f"**Not converged / failed:** {', '.join(bad) or 'none'}", ""]

    infl = prior_inflation()
    jobs = []
    for name, s in pequiv.items():
        replicate = name.endswith("s2")
        n = (RUNS_REPLICATE if replicate else RUNS_CAMPAIGN) + RUNS_CROSS
        jobs.append(s * n * infl)
    setups = {
        "4 P-cores (one per physical core)": [1.0] * 4,
        "6 P-cores (one per physical core)": [1.0] * 6,
        "6 P + 8 E (14)": [1.0] * 6 + [1 / pe] * 8,
        "12 P hyperthreads + 3 E (15)": [1 / ht_f] * 12 + [1 / pe] * 3,
    }
    md += ["## Projected wall time for the full plan\n",
           f"Per mesh: {RUNS_CAMPAIGN} campaign runs ({RUNS_REPLICATE} for seed "
           f"replicates) + ~{RUNS_CROSS} cross-evaluation runs, each = that mesh's "
           f"P-core default time x {infl:.2f} (mean explored-config / default wall "
           f"time in the earlier 618-run campaign). Scheduled longest-first; one "
           f"mesh's campaign is sequential, so the largest mesh sets a floor.\n",
           "| workers | projected wall time |", "|---|---|"]
    floor = max(jobs) if jobs else 0
    for label, sp in setups.items():
        if any(x != x for x in sp):
            continue
        md.append(f"| {label} | {lpt_makespan(jobs, sp) / 3600:.1f} h |")
    md += ["", f"Floor (largest single mesh campaign on a P-core): {floor / 3600:.1f} h. "
           "Mixing core types means a mesh's campaign must stay on ONE core type: "
           "relative config costs can differ between P and E cores."]
    return "\n".join(md) + "\n"


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    (STUDY / "results").mkdir(exist_ok=True)
    if not args.summarize_only:
        ms = meshes()
        by_name = {m.name: m for m in ms}
        phase_a(by_name)
        phase_b(ms, by_name)
    md = summarize()
    (STUDY / "results" / "probe.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
