#!/usr/bin/env python3
"""
build_confirm_set.py

Writes confirm/<case>.json: ONE candidate set, the same for every shape, for
confirm.py to re-measure at low concurrency (the 8-way campaign timings are
memory-bandwidth contended, see README "Log").

Per shape, from results/<case>.jsonl (ax_batch.py):
  - each run's cost relative to its own batch's reference run
    (`batch_default`, measured under the same load)
  - top TOP_K configs, plus the best config of every OTHER smoother family
    within FAMILY_SLACK of that shape's best, so a family change between
    shapes cannot be missed because one family filled the top K
Candidates = union over shapes + the shipped default.

CLI
---
    python build_confirm_set.py nominal_r05 extreme_r05 case125_r05 [case1_r05]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gamg_surrogate_test" / "scripts"))

from gamg_config_full import FullGamgConfig  # noqa: E402

TOP_K = 3
FAMILY_SLACK = 1.10
SHIPPED = FullGamgConfig(smoother="FDIC")


def ranked(case: str) -> list[tuple[float, str, dict]]:
    """(median rel cost, label, config) over all configs run on `case`."""
    rows = [json.loads(l) for l in (HERE / "results" / f"{case}.jsonl").read_text().splitlines() if l.strip()]
    ref = {r["batch"]: r["p_solve_time"] for r in rows
           if r["phase"] == "batch_default" and r["ok"] and r["converged"] and r["p_solve_time"]}
    by: dict[str, list[float]] = {}
    cfg: dict[str, dict] = {}
    for r in rows:
        if r["phase"] == "batch_default" or r["batch"] not in ref:
            continue
        ok = r["ok"] and r["converged"] and r["p_solve_time"]
        by.setdefault(r["config_label"], []).append(r["p_solve_time"] / ref[r["batch"]] if ok else float("inf"))
        cfg[r["config_label"]] = r["config"]
    med = {lab: sorted(v)[len(v) // 2] for lab, v in by.items()}
    return sorted((m, lab, cfg[lab]) for lab, m in med.items())


def main() -> None:
    cases = sys.argv[1:]
    if not cases:
        raise SystemExit(__doc__)
    cand: dict[str, dict] = {SHIPPED.label(): SHIPPED.as_dict()}
    for case in cases:
        rk = ranked(case)
        best = rk[0][0]
        pick = rk[:TOP_K]
        fams = {c["smoother"] for _, _, c in pick}
        for m, lab, c in rk[TOP_K:]:
            if c["smoother"] not in fams and m <= best * FAMILY_SLACK:
                pick.append((m, lab, c))
                fams.add(c["smoother"])
        print(f"{case}: best {best:.3f}")
        for m, lab, c in pick:
            print(f"   {m:.3f}  {c['smoother']:22s} c{c['nCellsInCoarsestLevel']:<4} "
                  f"pre{c['nPreSweeps']} post{c['nPostSweeps']} fin{c['nFinestSweeps']} "
                  f"interp={int(c['interpolateCorrection'])}")
            cand[lab] = c
    out = HERE / "confirm"
    out.mkdir(exist_ok=True)
    for case in cases:
        (out / f"{case}.json").write_text(json.dumps(list(cand.values()), indent=1))
    print(f"\n{len(cand)} candidates (incl. shipped) -> confirm/<case>.json for {len(cases)} shapes")


if __name__ == "__main__":
    main()
