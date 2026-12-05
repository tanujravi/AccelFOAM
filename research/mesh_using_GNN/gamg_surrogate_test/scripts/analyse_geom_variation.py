"""
analyse_geom_variation.py

Companion to analyse_scale_invariance.py, but comparing DIFFERENT GEOMETRIES
(pitzDaily, squareBend, backwardFacingStep2D) instead of one geometry at
different sizes. This is the test scale_invariance_report.md's "Result 3"
section flags as the decisive one:

    "Case-to-case variation is most likely to live ACROSS GEOMETRIES --
     different BC configurations, aspect ratios, flow features, stiffness.
     That test has not been run, and it is the one that actually decides
     the question [of whether a fixed config beats a model]."

Unlike the scale-invariance analysis, this one uses ISOLATED PRESSURE-SOLVE
TIME (p_solve_time, from OpenFOAM's built-in profiling -- see run_case.py's
_enable_profiling) rather than iteration counts, because
scale_invariance_report.md already established that iteration counts
disagree with time by up to 2.4x per-iteration-cost differences between
smoothers. This sweep was run on an idle machine specifically so timing
would be trustworthy -- do not reuse this script on a contended-machine
JSONL and treat the ranking as real.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from analyse_scale_invariance import spearman, DEFAULT_LABEL


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jsonl")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.jsonl).read_text().splitlines() if l.strip()]
    ok = [r for r in rows if r.get("ok") and r.get("p_solve_time")]
    print(f"{len(rows)} records, {len(ok)} usable (require ok + p_solve_time)\n")
    if len(ok) < len(rows):
        for r in rows:
            if not (r.get("ok") and r.get("p_solve_time")):
                print(f"  EXCLUDED {r.get('base_case') or r.get('case')} "
                      f"{r.get('config_label','?')[:40]}: "
                      f"err={r.get('error')} diverged={r.get('diverged')} "
                      f"p_solve_time={r.get('p_solve_time')}")
        print()

    by_geom: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in ok:
        key = r.get("base_case") or r["case"]
        by_geom[key][r["config_label"]] = r

    geoms = sorted(by_geom)

    print("=" * 78)
    print("RANKING BY ISOLATED PRESSURE-SOLVE TIME (fvMatrix::solve.p, lower better)")
    print("=" * 78)
    winners = {}
    for geom in geoms:
        entries = sorted(by_geom[geom].items(), key=lambda kv: kv[1]["p_solve_time"])
        base = by_geom[geom].get(DEFAULT_LABEL, {}).get("p_solve_time")
        n_cells = next(iter(by_geom[geom].values())).get("n_cells")
        print(f"\n{geom}  ({n_cells:,} cells)" if n_cells else f"\n{geom}")
        for rank, (label, r) in enumerate(entries, 1):
            t = r["p_solve_time"]
            rel = f"{t/base:5.2f}x" if base else "    ?"
            star = " <-- DEFAULT" if label == DEFAULT_LABEL else ""
            print(f"  {rank}. {t:7.4f}s  rel={rel}  {label[:52]}{star}")
        winners[geom] = entries[0][0]

    print("\n" + "=" * 78)
    print("IS THE WINNER THE SAME ACROSS GEOMETRIES?")
    print("=" * 78)
    for geom in geoms:
        print(f"  {geom:28s} -> {winners[geom][:60]}")
    uniq = set(winners.values())
    if len(uniq) == 1:
        print(f"\n  SAME WINNER ON EVERY GEOMETRY: {uniq.pop()[:60]}")
        print("  => Even across different flow problems, one config dominates.")
        print("     This would mean the majority-config baseline (CLAUDE.md Sec 9.1)")
        print("     is very hard to beat, and the case for a learned model weakens.")
    else:
        print(f"\n  WINNER DIFFERS BY GEOMETRY ({len(uniq)} distinct winners)")
        print("  => Case-specific structure exists ACROSS PROBLEMS, not just across")
        print("     mesh size on one problem. This is the positive result the")
        print("     project needs: it means a size/geometry-aware model has")
        print("     something to learn that a fixed rule cannot capture.")

    print("\n" + "=" * 78)
    print("RANK CORRELATION, GEOMETRY vs GEOMETRY (time-based)")
    print("=" * 78)
    common = set.intersection(*(set(by_geom[g]) for g in geoms))
    print(f"  over {len(common)} configs present for every geometry\n")
    labels = sorted(common)
    from itertools import combinations
    for g1, g2 in combinations(geoms, 2):
        a = [by_geom[g1][l]["p_solve_time"] for l in labels]
        b = [by_geom[g2][l]["p_solve_time"] for l in labels]
        rho = spearman(a, b)
        flag = "" if rho > 0.9 else ("  <-- WEAK/DIFFERENT RANKING" if rho < 0.7 else "  <-- moderate")
        print(f"  {g1:28s} vs {g2:28s}: rho = {rho:+.3f}{flag}")

    print("\n  Contrast with the same-geometry, different-size correlations in")
    print("  scale_invariance_report.md (rho ~0.85-1.00). A LOWER rho here than")
    print("  there would mean cost-ranking varies more across PROBLEMS than")
    print("  across SIZE of the same problem -- i.e. geometry is the real")
    print("  source of the signal a model needs to learn.")

    print("\n" + "=" * 78)
    print("RELATIVE COST vs DEFAULT, BY GEOMETRY (the regressor's actual target)")
    print("=" * 78)
    hdr = "  " + "config".ljust(50) + "".join(f"{g[:14]:>16}" for g in geoms)
    print(hdr)
    for label in labels:
        cells = []
        for geom in geoms:
            base = by_geom[geom].get(DEFAULT_LABEL, {}).get("p_solve_time")
            t = by_geom[geom][label]["p_solve_time"]
            cells.append(f"{t/base:>16.2f}" if base else " " * 15 + "?")
        print("  " + label[:50].ljust(50) + "".join(cells))


if __name__ == "__main__":
    main()
