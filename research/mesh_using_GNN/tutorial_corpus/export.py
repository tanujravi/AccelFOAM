#!/usr/bin/env python3
"""
export.py

Step 5 of the tutorial corpus: flatten every results/<case_id>.jsonl into
one table for model work, independent of the network architecture.

  corpus.csv   one row per solver run (campaign and confirmation runs).
               Failed and diverged runs are KEPT (ok/converged/diverged
               say which); they are censored labels, not noise.
  cases.csv    one row per case: tutorial, application, field, mesh size,
               ranks, and the prepared-case path (data/<case_id>/), the
               input for whatever feature or matrix extractor the network
               ends up needing.
  (corpus.parquet too, if pandas + pyarrow are installed)

rel_cost: p_solve_time divided by the reference run measured under the same
load. For campaign rows that is the `batch_default` of the same batch; for
confirm rows, the default of the same repetition block. It is empty when
the run or its reference failed.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gamg_surrogate_test" / "scripts"))

from confirm import confirm_blocks  # noqa: E402
from gamg_config_full import FullGamgConfig  # noqa: E402
import space_v2  # noqa: E402

_V1_PARAMS = ["smoother", "nPreSweeps", "nPostSweeps", "nFinestSweeps",
          "nCellsInCoarsestLevel", "interpolateCorrection"]


def fvs_reports(prep: dict) -> list[dict]:
    """prepare.json's fvsolution: one report, or one per region (newer)."""
    f = prep["fvsolution"]
    return f if isinstance(f, list) else [f]


def good(r: dict) -> bool:
    return bool(r["ok"] and r["converged"] and r["p_solve_time"])


def case_rows(cid: str) -> list[dict]:
    prep = json.loads((HERE / "meta" / cid / "prepare.json").read_text())
    smoke = json.loads((HERE / "meta" / cid / "smoke.json").read_text())
    rows = [json.loads(l) for l in (HERE / "results" / f"{cid}.jsonl").read_text().splitlines()
            if l.strip()]
    batch_ref = {r["batch"]: r["p_solve_time"] for r in rows
                 if r["phase"] == "batch_default" and good(r)}
    dlab = FullGamgConfig(smoother=smoke["default_smoother"]).label()
    blocks = confirm_blocks(rows)
    block_of = {id(r): (p, k) for p, k, r in blocks}
    conf_ref = {(p, k): r["p_solve_time"] for p, k, r in blocks
                if r["config_label"] == dlab and good(r)}
    out = []
    for r in rows:
        if r["phase"] == "confirm":
            ref = conf_ref.get(block_of[id(r)])
        else:
            ref = batch_ref.get(r.get("batch"))
        cfg = r["config"]
        # same test as ax_batch.in_space under --space v2
        in_space = bool(r.get("ax_params")) and \
            space_v2.to_config(r["ax_params"]).as_dict() == cfg
        out.append({
            "case_id": cid,
            "base_case_id": ((prep.get("refine") or {}).get("base_case_id")
                             or (prep.get("unstruct") or {}).get("base_case_id") or cid),
            "mesh_type": "unstructured" if prep.get("unstruct") else "structured",
            "refine_factor": (prep.get("refine") or {}).get("factor", 1.0),
            "tutorial": prep["tutorial"], "application": prep["application"],
            "steady": prep["steady"], "field": r.get("field", prep["field"]),
            "dim": prep["dim"], "n_cells": r["n_cells"], "n_procs": r.get("n_procs", 1),
            "phase": r["phase"], "trial_number": r.get("trial_number"),
            "batch": r.get("batch"), "repeat": r.get("repeat"),
            "config_label": r["config_label"], "in_space": in_space,
            "shipped_setup": r["phase"] == "shipped",
            **{f"cfg_{k}": v for k, v in cfg.items()},
            "ok": r["ok"], "converged": r["converged"], "diverged": r["diverged"],
            "returncode": r["returncode"], "error": r["error"],
            "outer_steps": r["simple_iterations"], "p_iterations_total": r["p_iterations_total"],
            "p_solve_calls": r["p_solve_calls"], "p_solve_time": r["p_solve_time"],
            "p_solve_time_mean": r.get("p_solve_time_mean"),
            "execution_time": r["execution_time"], "wall_time": r["wall_time"],
            "ref_p_solve_time": ref,
            "rel_cost": (r["p_solve_time"] / ref) if (good(r) and ref) else None,
            "n_concurrent": r.get("n_concurrent"), "core": r.get("core"),
            "loadavg_start": r["loadavg_start"], "loadavg_end": r["loadavg_end"],
        })
    return out


def main() -> None:
    cids = sorted(p.stem for p in (HERE / "results").glob("*.jsonl")
                  if (HERE / "meta" / p.stem / "smoke.json").exists())
    rows, cases = [], []
    for cid in cids:
        if not (HERE / "meta" / cid / "smoke.json").exists():
            continue
        rows += case_rows(cid)
        prep = json.loads((HERE / "meta" / cid / "prepare.json").read_text())
        smoke = json.loads((HERE / "meta" / cid / "smoke.json").read_text())
        cases.append({"case_id": cid,
                      "base_case_id": ((prep.get("refine") or {}).get("base_case_id")
                                       or (prep.get("unstruct") or {}).get("base_case_id") or cid),
                      "mesh_type": "unstructured" if prep.get("unstruct") else "structured",
                      "refine_factor": (prep.get("refine") or {}).get("factor", 1.0),
                      "refine_route": (prep.get("refine") or {}).get("route"),
                      "tutorial": prep["tutorial"],
                      "application": prep["application"], "steady": prep["steady"],
                      "field": prep["field"], "dim": prep["dim"], "n_cells": prep["n_cells"],
                      "n_procs": prep["n_procs"],
                      "decomposition_method": prep.get("decomposition_method"),
                      "criterion": smoke["criterion"],
                      "default_smoother": smoke["default_smoother"],
                      "asymmetric": smoke["asymmetric"],
                      "final_tuned": all(f["final_tuned"] for f in fvs_reports(prep)),
                      "shipped_solver": prep.get("shipped_solver", "GAMG"),
                      "regions": ",".join(prep.get("regions") or []),
                      "paired_mesh_from": (prep.get("paired_mesh") or {}).get("src"),
                      "case_path": str((HERE / "data" / cid).relative_to(HERE))})
    if not rows:
        raise SystemExit("no results yet")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(HERE / "corpus.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(HERE / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cases[0]))
        w.writeheader()
        w.writerows(cases)
    try:
        import pandas as pd
        pd.DataFrame(rows).to_parquet(HERE / "corpus.parquet")
    except Exception as e:  # noqa: BLE001 -- optional
        print(f"(no parquet: {e})")
    n_jsonl = sum(sum(1 for l in (HERE / "results" / f"{c['case_id']}.jsonl").open() if l.strip())
                  for c in cases)
    assert n_jsonl == len(rows), (n_jsonl, len(rows))
    print(f"{len(rows)} runs over {len(cases)} cases -> corpus.csv, cases.csv")


if __name__ == "__main__":
    main()
