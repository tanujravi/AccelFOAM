#!/usr/bin/env python3
"""
application_check.py

Step 3 of the tutorial corpus: does the application (solver) move the GAMG
optimum on the SAME mesh? Each pair (A, B) has had a campaign
(campaign.py), and pair_mesh.py has put A's mesh into B.

  confirm A B --cores 0,2   One shared candidate set (per case: the top
                            TOP_K configs, plus the best config of every
                            other smoother family within FAMILY_SLACK of the
                            best, plus the reference), re-measured REPS times
                            on both cases by ../gamg_surrogate_test/scripts/
                            confirm.py. A on the first core, B on the second:
                            2 runs at once, on different physical cores.
  analyse A B               Per case, each candidate's cost relative to the
                            default of the same repetition block; the median
                            over repetitions; each case's confirmed best; and
                            the TRANSFER LOSS of each side's best on the other.
                            Written to results/check_<A>__vs__<B>.json.

Verdict rule (README): a change of smoother family, or a transfer loss above
10% beyond the repetition spread, means "the application matters".
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gamg_surrogate_test" / "scripts"))

from confirm import confirm, confirm_blocks  # noqa: E402
from gamg_config_full import FullGamgConfig  # noqa: E402

TOP_K = 3
FAMILY_SLACK = 1.10
REPS = 3


def rows_of(cid: str) -> list[dict]:
    f = HERE / "results" / f"{cid}.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()]


def campaign_ranked(cid: str) -> list[tuple[float, str, dict]]:
    """(median cost relative to the same batch's reference, label, config)."""
    rows = [r for r in rows_of(cid) if r["phase"] != "confirm"]
    ref = {r["batch"]: r["p_solve_time"] for r in rows
           if r["phase"] == "batch_default" and r["ok"] and r["converged"] and r["p_solve_time"]}
    by: dict[str, list[float]] = {}
    cfg: dict[str, dict] = {}
    for r in rows:
        if r["phase"] == "batch_default" or r.get("batch") not in ref:
            continue
        ok = r["ok"] and r["converged"] and r["p_solve_time"]
        by.setdefault(r["config_label"], []).append(
            r["p_solve_time"] / ref[r["batch"]] if ok else float("inf"))
        cfg[r["config_label"]] = r["config"]
    return sorted((statistics.median(v), lab, cfg[lab]) for lab, v in by.items())


def meta(cid: str) -> tuple[dict, dict]:
    m = HERE / "meta" / cid
    return json.loads((m / "prepare.json").read_text()), json.loads((m / "smoke.json").read_text())


def default_of(cid: str) -> FullGamgConfig:
    return FullGamgConfig(smoother=meta(cid)[1]["default_smoother"])


def candidates(a: str, b: str) -> list[dict]:
    cand = {default_of(a).label(): default_of(a).as_dict()}
    for cid in (a, b):
        rk = campaign_ranked(cid)
        best = rk[0][0]
        pick = rk[:TOP_K]
        fams = {c["smoother"] for _, _, c in pick}
        for m, lab, c in rk[TOP_K:]:
            if c["smoother"] not in fams and m <= best * FAMILY_SLACK:
                pick.append((m, lab, c))
                fams.add(c["smoother"])
        for _, lab, c in pick:
            cand[lab] = c
    return list(cand.values())


def do_confirm(a: str, b: str, cores: list[str]) -> None:
    if default_of(a) != default_of(b):
        raise SystemExit("pair members ship different smoothers; pick one reference first")
    cand = candidates(a, b)
    (HERE / "confirm").mkdir(exist_ok=True)
    for cid in (a, b):
        (HERE / "confirm" / f"{cid}.json").write_text(json.dumps(cand, indent=1))
    print(f"{len(cand)} candidates", flush=True)

    def one(cid: str, core: str) -> None:
        prep, smoke = meta(cid)
        confirm(cid, cand, core, REPS, max(600, int(5 * smoke["default_wall_s"])), HERE,
                default_of(cid), {"solver": prep["application"], "field": prep["field"],
                                  "criterion": smoke["criterion"],
                                  "regions": prep.get("regions") or None})

    ts = [threading.Thread(target=one, args=(cid, core)) for cid, core in zip((a, b), cores)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def confirmed(cid: str) -> dict[str, dict]:
    """label -> {rel: [per repetition], median, config}."""
    d = default_of(cid).label()
    blocks = confirm_blocks(rows_of(cid))
    ref = {(p, k): r["p_solve_time"] for p, k, r in blocks
           if r["config_label"] == d and r["ok"] and r["converged"] and r["p_solve_time"]}
    out: dict[str, dict] = {}
    for p, k, r in blocks:
        if (p, k) not in ref:
            continue
        ok = r["ok"] and r["converged"] and r["p_solve_time"]
        e = out.setdefault(r["config_label"], {"rel": [], "config": r["config"]})
        e["rel"].append(r["p_solve_time"] / ref[(p, k)] if ok else float("inf"))
    for e in out.values():
        e["median"] = statistics.median(e["rel"])
        fin = [x for x in e["rel"] if x != float("inf")]
        e["spread"] = (max(fin) - min(fin)) if len(fin) > 1 else None
    return out


def do_analyse(a: str, b: str) -> dict:
    ca, cb = confirmed(a), confirmed(b)
    common = sorted(set(ca) & set(cb))
    best_a = min(common, key=lambda l: ca[l]["median"])
    best_b = min(common, key=lambda l: cb[l]["median"])
    loss_a_on_b = cb[best_a]["median"] / cb[best_b]["median"] - 1
    loss_b_on_a = ca[best_b]["median"] / ca[best_a]["median"] - 1
    spreads = [e["spread"] for e in (*ca.values(), *cb.values()) if e["spread"] is not None]
    res = {
        "A": a, "B": b, "n_candidates": len(common),
        "best_A": {"label": best_a, "smoother": ca[best_a]["config"]["smoother"],
                   "rel_on_A": ca[best_a]["median"], "rel_on_B": cb[best_a]["median"]},
        "best_B": {"label": best_b, "smoother": cb[best_b]["config"]["smoother"],
                   "rel_on_B": cb[best_b]["median"], "rel_on_A": ca[best_b]["median"]},
        "transfer_loss_A_on_B": loss_a_on_b, "transfer_loss_B_on_A": loss_b_on_a,
        "family_change": ca[best_a]["config"]["smoother"] != cb[best_b]["config"]["smoother"],
        "median_rep_spread": statistics.median(spreads) if spreads else None,
        "table": [{"label": l, "smoother": ca[l]["config"]["smoother"],
                   "rel_A": ca[l]["median"], "rel_B": cb[l]["median"]} for l in common],
    }
    (HERE / "results" / f"check_{a}__vs__{b}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "table"}, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["confirm", "analyse"])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--cores", default="0,2", help="one core per case, distinct physical cores")
    x = ap.parse_args()
    if x.action == "confirm":
        do_confirm(x.a, x.b, x.cores.split(","))
    else:
        do_analyse(x.a, x.b)


if __name__ == "__main__":
    main()
