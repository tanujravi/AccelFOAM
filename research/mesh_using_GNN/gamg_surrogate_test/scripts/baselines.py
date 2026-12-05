"""
baselines.py

Establishes the bar the cost regressor has to clear, BEFORE any model is
trained. Everything here is numpy-only and runs in seconds.

Why this comes first
--------------------
cost_regressor_design.md's headline question is whether a learned model
beats "always recommend the single best-known configuration". That baseline
is not a formality: bo_campaign_report.md found all three cases get large
speedups, so a fixed recommendation already captures a lot. The model's
value is only the GAP between the fixed recommendation and the per-case
optimum -- and if that gap is small, no model can be worth much, regardless
of how well it fits.

Measured leave-one-case-out, so "the best-known config" is chosen from the
TRAINING cases only and applied blind to the held-out one. Choosing it using
the held-out case's own results would be the whole question, begged.

Metrics, and what each is for
-----------------------------
  oracle_rel_cost    best rel_cost actually achieved on the held-out case by
                     any configuration in the campaign. The ceiling.
  default_rel_cost   1.0 by construction (the denominator). The floor that
                     CLAUDE.md 3.1 says must never be undershot.
  majority_rel_cost  rel_cost on the held-out case of the config that was
                     best on the training cases. What a model must beat.
  captured_fraction  (1 - achieved) / (1 - oracle): the fraction of the
                     available speedup a recommender captures. This is
                     CLAUDE.md 9.1's "what fraction of achievable speedup is
                     captured with no search", and is the number to report.

A subtlety that shapes the whole comparison
-------------------------------------------
BO explored each case's 206 configurations INDEPENDENTLY, so the three cases
share almost no configurations. A config that won on pitzDaily was usually
never run on squareBend, so its held-out cost is unknown. Two honest options:

  (a) restrict to configs measured on ALL cases -- that is the 6 anchors,
      which is a real but very coarse menu
  (b) nearest-measured-config fallback: use the held-out case's cost for the
      most similar config that WAS measured there

(a) is reported as the primary number because it involves no imputation.
(b) is reported alongside, clearly labeled, because (a)'s menu is so small
that it understates what a fixed recommendation could do with a denser menu.
Both are computed here rather than picking one, since they bracket the truth.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_rows(dataset_dir: str | Path) -> list[dict]:
    rows = []
    with open(Path(dataset_dir) / "rows.jsonl") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def config_key(cfg: dict) -> tuple:
    """A hashable identity for a configuration. Excludes tolerance/relTol,
    which bo_campaign.py held fixed -- including them would be harmless but
    would make the key misleading about what actually varied."""
    return (
        cfg["smoother"], cfg["agglomerator"], cfg["nCellsInCoarsestLevel"],
        cfg["nPreSweeps"], cfg["nPostSweeps"], cfg["nFinestSweeps"],
        cfg["mergeLevels"], cfg["cacheAgglomeration"], cfg["interpolateCorrection"],
    )


def captured_fraction(achieved: float, oracle: float) -> float:
    """Fraction of the available speedup captured, relative to the default.

    Returns 0.0 when there is nothing to capture (oracle == default), rather
    than dividing by zero -- 'captured all of nothing' is not a success and
    should not read as 1.0.
    """
    available = 1.0 - oracle
    if available <= 1e-9:
        return 0.0
    return (1.0 - achieved) / available


def shared_configs(rows: list[dict]) -> list[tuple]:
    """Configs measured successfully on every base case."""
    by_case = defaultdict(set)
    for r in rows:
        if r["ok"]:
            by_case[r["base_case"]].add(config_key(r["config"]))
    if not by_case:
        return []
    common = set.intersection(*by_case.values())
    return sorted(common)


def cost_table(rows: list[dict]) -> dict[tuple, dict[str, float]]:
    """(config, case) -> rel_cost, median over duplicates."""
    acc: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["ok"]:
            acc[config_key(r["config"])][r["base_case"]].append(r["rel_cost"])
    return {
        cfg: {case: float(np.median(v)) for case, v in cases.items()}
        for cfg, cases in acc.items()
    }


def config_distance(a: tuple, b: tuple) -> float:
    """Distance between two configs, for the nearest-measured fallback.

    Categorical mismatches dominate (smoother especially -- the campaign
    showed smoother family is the strongest single lever), integer knobs
    contribute a scaled difference. Crude by design: this only exists to
    pick a stand-in, and a sophisticated metric here would imply more
    confidence in the imputation than it deserves.
    """
    (sa, ga, ca, pra, poa, fa, ma, cha, ia) = a
    (sb, gb, cb, prb, pob, fb, mb, chb, ib) = b
    d = 0.0
    d += 4.0 * (sa != sb)
    d += 2.0 * (ga != gb)
    d += abs(np.log(ca) - np.log(cb))
    d += 0.5 * abs(pra - prb)
    d += 0.5 * abs(poa - pob)
    d += 0.5 * abs(fa - fb)
    d += 0.5 * abs(ma - mb)
    d += 1.0 * (cha != chb)
    d += 1.0 * (ia != ib)
    return d


def evaluate(rows: list[dict]) -> dict:
    cases = sorted({r["base_case"] for r in rows})
    table = cost_table(rows)
    shared = shared_configs(rows)

    results = {"cases": {}, "n_shared_configs": len(shared)}

    for held_out in cases:
        train_cases = [c for c in cases if c != held_out]

        held_costs = {cfg: cc[held_out] for cfg, cc in table.items() if held_out in cc}
        oracle = min(held_costs.values())
        oracle_cfg = min(held_costs, key=held_costs.get)

        entry = {
            "oracle_rel_cost": oracle,
            "oracle_config": list(oracle_cfg),
            "default_rel_cost": 1.0,
            "n_measured_configs": len(held_costs),
        }

        # --- (a) shared-menu baseline: no imputation
        if shared:
            def train_mean(cfg):
                return float(np.mean([table[cfg][c] for c in train_cases]))
            best_shared = min(shared, key=train_mean)
            achieved = held_costs[best_shared]
            entry["shared_menu"] = {
                "config": list(best_shared),
                "train_mean_rel_cost": train_mean(best_shared),
                "held_out_rel_cost": achieved,
                "captured_fraction": captured_fraction(achieved, oracle),
                "beats_default": achieved < 1.0,
            }

        # --- (b) nearest-measured fallback: full training menu, imputed
        train_only = [
            cfg for cfg, cc in table.items()
            if all(c in cc for c in train_cases)
        ]
        if train_only:
            def tmean(cfg):
                return float(np.mean([table[cfg][c] for c in train_cases]))
            best_train = min(train_only, key=tmean)
            if best_train in held_costs:
                achieved_b = held_costs[best_train]
                imputed = False
            else:
                nearest = min(held_costs, key=lambda c: config_distance(best_train, c))
                achieved_b = held_costs[nearest]
                imputed = True
            entry["full_menu_nearest"] = {
                "config": list(best_train),
                "train_mean_rel_cost": tmean(best_train),
                "held_out_rel_cost": achieved_b,
                "imputed": imputed,
                "captured_fraction": captured_fraction(achieved_b, oracle),
                "beats_default": achieved_b < 1.0,
            }

        results["cases"][held_out] = entry

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="../data/dataset")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    base = Path(__file__).parent
    ds = Path(args.dataset)
    if not ds.is_absolute():
        ds = base / ds

    rows = load_rows(ds)
    res = evaluate(rows)

    print(f"configs measured on all cases: {res['n_shared_configs']}\n")
    hdr = f"{'held-out case':24s} {'oracle':>7s} {'shared':>8s} {'cap%':>6s} {'fullnn':>8s} {'cap%':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for case, e in res["cases"].items():
        sm = e.get("shared_menu", {})
        fm = e.get("full_menu_nearest", {})
        print(
            f"{case:24s} {e['oracle_rel_cost']:7.3f} "
            f"{sm.get('held_out_rel_cost', float('nan')):8.3f} "
            f"{100*sm.get('captured_fraction', float('nan')):6.1f} "
            f"{fm.get('held_out_rel_cost', float('nan')):8.3f}"
            f"{'*' if fm.get('imputed') else ' '}"
            f"{100*fm.get('captured_fraction', float('nan')):5.1f}"
        )
    print("\n* = held-out cost imputed from the nearest measured config")
    print("cap% = fraction of the available speedup (default -> oracle) captured")

    if args.json_out:
        out = Path(args.json_out)
        if not out.is_absolute():
            out = base / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
