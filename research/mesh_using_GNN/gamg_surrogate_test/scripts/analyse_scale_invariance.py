"""
analyse_scale_invariance.py

Answers CLAUDE.md Sec 8's FIRST listed risk:

    "Does cost-optimality transfer across the cost/scale gap at all?
     Optimal GAMG and decomposition settings are scale- and
     topology-dependent; the *ranking* of settings by cost may not be
     scale-invariant. If the ranking does not hold across scales, transfer
     fails regardless of descriptor quality. Test this first."

Reads the JSONL produced by sweep.py over the pitzDaily refinement ladder
(identical geometry, BCs and Re; only cell count varies -- see
refine_mesh.py) and reports:

  1. per-size ranking of configs by total pressure iterations
  2. whether the winner is the same at every size
  3. Spearman rank correlation between every pair of sizes
  4. relative cost vs the OpenFOAM default (the regressor's actual target)

Uses ITERATION COUNTS, which are exact and unaffected by machine
contention, so this analysis is valid on a shared machine. Wall-clock
columns are printed but must not be interpreted unless the sweep ran on an
idle box.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation, no scipy dependency."""
    def ranks(xs: list[float]) -> list[float]:
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0.0] * len(xs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    ra, rb = ranks(a), ranks(b)
    n = len(a)
    mean_a, mean_b = sum(ra) / n, sum(rb) / n
    num = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb))
    den_a = sum((x - mean_a) ** 2 for x in ra) ** 0.5
    den_b = sum((y - mean_b) ** 2 for y in rb) ** 0.5
    return num / (den_a * den_b) if den_a and den_b else float("nan")


DEFAULT_LABEL = "GaussSeidel_faceAreaPair_c10_pre0_post2_fin2_m1_cache1_interp0"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jsonl")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.jsonl).read_text().splitlines() if l.strip()]
    ok = [r for r in rows if r.get("ok") and r.get("p_iterations_total")]
    print(f"{len(rows)} records, {len(ok)} usable\n")
    if len(ok) < len(rows):
        for r in rows:
            if not (r.get("ok") and r.get("p_iterations_total")):
                print(f"  EXCLUDED {r.get('case_name')} "
                      f"{r.get('config_label','?')[:40]}: "
                      f"err={r.get('error')} rc={r.get('returncode')} "
                      f"diverged={r.get('diverged')}")
        print()

    # group by case, keyed by cell count so sizes sort naturally
    by_case: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in ok:
        by_case[(r.get("n_cells") or 0, r["case_name"])][r["config_label"]] = r

    sizes = sorted(by_case)

    # ---- per-size rankings -------------------------------------------
    print("=" * 78)
    print("RANKING BY TOTAL PRESSURE ITERATIONS (lower is better)")
    print("=" * 78)
    winners = {}
    for key in sizes:
        n_cells, name = key
        entries = sorted(by_case[key].items(), key=lambda kv: kv[1]["p_iterations_total"])
        base = by_case[key].get(DEFAULT_LABEL, {}).get("p_iterations_total")
        print(f"\n{name}  ({n_cells:,} cells)")
        for rank, (label, r) in enumerate(entries, 1):
            it = r["p_iterations_total"]
            rel = f"{it/base:5.2f}x" if base else "    ?"
            star = " <-- DEFAULT" if label == DEFAULT_LABEL else ""
            print(f"  {rank}. {it:6d} iters  rel={rel}  {label[:52]}{star}")
        winners[key] = entries[0][0]

    # ---- is the winner size-invariant? -------------------------------
    print("\n" + "=" * 78)
    print("IS THE WINNER THE SAME AT EVERY SIZE?")
    print("=" * 78)
    for key in sizes:
        print(f"  {key[0]:>8,} cells -> {winners[key][:60]}")
    uniq = set(winners.values())
    if len(uniq) == 1:
        print(f"\n  SAME WINNER AT ALL SIZES: {uniq.pop()[:60]}")
        print("  => No size-dependent config choice detected on THIS ladder.")
        print("     Bad news for the premise if it also holds across geometries:")
        print("     a single fixed config would be unbeatable, so no model can")
        print("     add value (CLAUDE.md Sec 9.1's majority baseline would win).")
    else:
        print(f"\n  WINNER CHANGES WITH SIZE ({len(uniq)} distinct winners)")
        print("  => Size-dependent config choice EXISTS. This is what makes a")
        print("     size-aware model able to beat a fixed recommendation.")

    # ---- rank correlation across sizes -------------------------------
    print("\n" + "=" * 78)
    print("SPEARMAN RANK CORRELATION OF CONFIG COST, SIZE vs SIZE")
    print("=" * 78)
    print("  (1.0 = identical ranking, so a cheap small case predicts a big one)")
    common = set.intersection(*(set(by_case[k]) for k in sizes))
    print(f"  over {len(common)} configs present at every size\n")
    labels = sorted(common)
    for k1, k2 in combinations(sizes, 2):
        a = [by_case[k1][l]["p_iterations_total"] for l in labels]
        b = [by_case[k2][l]["p_iterations_total"] for l in labels]
        rho = spearman(a, b)
        flag = "" if rho > 0.9 else ("  <-- WEAK" if rho < 0.7 else "  <-- moderate")
        print(f"  {k1[0]:>8,} vs {k2[0]:>8,} cells:  rho = {rho:+.3f}{flag}")

    # ---- the regressor's actual target -------------------------------
    print("\n" + "=" * 78)
    print("RELATIVE COST vs DEFAULT (the regressor's target)")
    print("=" * 78)
    hdr = "  " + "config".ljust(52) + "".join(f"{k[0]:>10,}" for k in sizes)
    print(hdr)
    for label in labels:
        cells = []
        for key in sizes:
            base = by_case[key].get(DEFAULT_LABEL, {}).get("p_iterations_total")
            it = by_case[key][label]["p_iterations_total"]
            cells.append(f"{it/base:>10.2f}" if base else "         ?")
        print("  " + label[:52].ljust(52) + "".join(cells))

    print("\n  A row that is flat across columns = size-independent effect.")
    print("  A row that trends = size x config interaction, which is exactly")
    print("  what nCells must be an explicit model input to capture")
    print("  (CLAUDE.md Sec 4.1).")


if __name__ == "__main__":
    main()
