#!/usr/bin/env python3
"""
analyse.py

Scale study, step 5. For each (mesh, ranks) point in results/:
  - every run's p-solve time relative to the stock reference of the same
    repeat block (confirm.py's blocks), median over repeats, and the spread
    between repeats;
  - a table over nCellsInCoarsestLevel for each (processorAgglomerator,
    mergeLevels);
  - the best setting and everything within the repeat noise of it.
Then, across points, where the best nCellsInCoarsestLevel / mergeLevels /
processorAgglomerator sit as the mesh grows (fixed ranks) and as the ranks
grow (fixed mesh). Writes results/summary.json and prints markdown tables.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gamg_surrogate_test" / "scripts"))

from confirm import confirm_blocks  # noqa: E402
from gamg_config_full import FullGamgConfig  # noqa: E402

ORDER = ["S_np1", "M_np1", "M_np2", "M_np6", "L_np1", "L_np2", "L_np6"]


def point_table(point: str) -> dict | None:
    f = HERE / "results" / f"{point}.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    blocks = confirm_blocks(rows)
    ref_lab = FullGamgConfig().label()
    good = lambda r: r["ok"] and r["converged"] and r["p_solve_time"]  # noqa: E731
    ref = {(p, k): r["p_solve_time"] for p, k, r in blocks if r["config_label"] == ref_lab and good(r)}
    by: dict[tuple, dict] = {}
    for p, k, r in blocks:
        if (p, k) not in ref:
            continue
        c = r["config"]
        key = (c.get("processorAgglomerator") or "none", c.get("mergeLevels") or 1,
               c["nCellsInCoarsestLevel"])
        e = by.setdefault(key, {"rel": [], "p_iter": []})
        e["rel"].append(r["p_solve_time"] / ref[(p, k)] if good(r) else float("inf"))
        e["p_iter"].append(r["p_iterations_total"])
    if not by:
        return None
    cells = {k: {"rel": statistics.median(v["rel"]),
                 "spread": (max(v["rel"]) - min(v["rel"])) if len(v["rel"]) > 1 else None,
                 "n": len(v["rel"]), "p_iter": statistics.median([x for x in v["p_iter"] if x] or [0])}
             for k, v in by.items()}
    spreads = [c["spread"] for c in cells.values() if c["spread"] is not None]
    noise = statistics.median(spreads) if spreads else None
    best = min(cells, key=lambda k: cells[k]["rel"])
    tol = cells[best]["rel"] + (noise or 0)
    near = sorted([k for k in cells if cells[k]["rel"] <= tol], key=lambda k: cells[k]["rel"])
    return {"point": point, "cells": cells, "best": best, "noise": noise, "near_best": near,
            "ref_p_solve_median": statistics.median(ref.values())}


def md(t: dict) -> str:
    cs = sorted({k[2] for k in t["cells"]})
    combos = sorted({k[:2] for k in t["cells"]})
    out = [f"### {t['point']}  (reference p-solve {t['ref_p_solve_median']:.2f} s, "
           f"repeat spread ~{(t['noise'] or 0):.3f})", "",
           "| procAgglom | mergeLevels | " + " | ".join(f"c{c}" for c in cs) + " |",
           "|---|---|" + "---|" * len(cs)]
    for pa, ml in combos:
        vals = []
        for c in cs:
            e = t["cells"].get((pa, ml, c))
            vals.append("" if e is None else ("**%.3f**" % e["rel"] if (pa, ml, c) == t["best"]
                                              else "%.3f" % e["rel"]))
        out.append(f"| {pa} | {ml} | " + " | ".join(vals) + " |")
    out.append(f"\nbest {t['best']}; within noise: {t['near_best'][:6]}")
    return "\n".join(out)


def main() -> None:
    tabs = [t for p in ORDER for t in [point_table(p)] if t]
    summary = {}
    for t in tabs:
        print(md(t) + "\n")
        summary[t["point"]] = {"best": t["best"], "noise": t["noise"],
                               "near_best": t["near_best"],
                               "table": {"|".join(map(str, k)): v for k, v in t["cells"].items()}}
    (HERE / "results" / "summary.json").write_text(json.dumps(summary, indent=1))
    print("| point | best (procAgglom, mergeLevels, c) | rel | within noise |")
    print("|---|---|---|---|")
    for t in tabs:
        print(f"| {t['point']} | {t['best']} | {t['cells'][t['best']]['rel']:.3f} | "
              f"{len(t['near_best'])} configs |")


if __name__ == "__main__":
    main()
