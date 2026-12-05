#!/usr/bin/env python3
"""
test_fvsolution_norm.py

Checks fvsolution_norm.normalize() on every candidate tutorial in
inventory.csv, using OpenFOAM's own parser (foamDictionary -expand, then
-entry solvers/<name>) as the reference, not this project's regexes:

  1. after normalize, the effective <field> entries are unchanged;
  2. the effective <field>Final entries are unchanged, apart from the
     reported final_overrides;
  3. FullGamgConfig.write_to + read_back then work, and the effective
     <field>Final (when final_tuned) carries the written smoother and
     nCellsInCoarsestLevel, with Final's own relTol.

Needs the OpenFOAM environment (foamDictionary on PATH). No solver is run.
Run: python test_fvsolution_norm.py [--only SUBSTRING]
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gamg_surrogate_test" / "scripts"))

from fvsolution_norm import normalize  # noqa: E402
from gamg_config_full import FullGamgConfig, read_back  # noqa: E402

TUT = Path("/usr/lib/openfoam/openfoam2406/tutorials")


def foam_entry(fvsolution: Path, name: str) -> dict[str, str]:
    exp = fvsolution.with_name("fvSolution.expanded")
    with open(exp, "w") as f:
        subprocess.run(["foamDictionary", "-expand", str(fvsolution)], stdout=f,
                       stderr=subprocess.DEVNULL, check=True)
    out = subprocess.run(["foamDictionary", "-entry", f"solvers/{name}", str(exp)],
                         capture_output=True, text=True).stdout
    exp.unlink()
    # drop sub-dicts together with their keys (`preconditioner { ... }`)
    body = re.sub(r"\w+\s*\{[^{}]*\}", "", out[out.find("{") + 1: out.rfind("}")])
    return dict(re.findall(r"^\s*(\w+)\s+([^;]+);", body, re.M))


def num_eq(a: dict, b: dict) -> bool:
    def norm(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return v
    return {k: norm(v) for k, v in a.items()} == {k: norm(v) for k, v in b.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(HERE / "inventory.csv"))
            if r["status"] == "candidate" and a.only in r["path"]]
    cfg = FullGamgConfig(smoother="DIC", nCellsInCoarsestLevel=77, nPostSweeps=3)
    fails, n_rew = [], 0
    targets = [(r, reg or None) for r in rows for reg in (r["regions"].split(",") or [""])]
    for r, region in targets:
        field = r["field"]
        tmp = Path(tempfile.mkdtemp())
        try:
            sub = Path("system") / region if region else Path("system")
            (tmp / sub).mkdir(parents=True)
            fvs = tmp / sub / "fvSolution"
            shutil.copy(TUT / r["path"] / sub / "fvSolution", fvs)
            p0, f0 = foam_entry(fvs, field), foam_entry(fvs, field + "Final")
            rep = normalize(tmp, field, region)
            n_rew += rep["rewritten"]
            p1, f1 = foam_entry(fvs, field), foam_entry(fvs, field + "Final")
            errs = []
            if not num_eq(p0, p1):
                errs.append(f"{field} changed: {p0} -> {p1}")
            exp_f1 = dict(f0)
            for k, (_, new) in rep["final_overrides"].items():
                if new is None:
                    exp_f1.pop(k, None)
                else:
                    exp_f1[k] = new
            if "solver" in rep["final_overrides"]:
                # Final switched solver (e.g. PCG -> the p block): it must keep its
                # own convergence controls and take everything else from <field>
                own = ("tolerance", "relTol", "minIter", "maxIter")
                want = {**{k: v for k, v in p1.items() if k not in own},
                        **{k: f0[k] for k in own if k in f0}}
                if not num_eq(want, f1):
                    errs.append(f"{field}Final switch wrong: {f0} -> {f1}")
            elif f0 and not num_eq(exp_f1, f1):
                errs.append(f"{field}Final changed beyond overrides: {f0} -> {f1}")
            cfg.write_to(tmp, field=field, region=region)
            rb = read_back(tmp, field=field, region=region)
            if rb.get("smoother") != "DIC" or rb.get("nCellsInCoarsestLevel") != "77":
                errs.append(f"read_back wrong: {rb}")
            if rep["final_tuned"]:
                f2 = foam_entry(fvs, field + "Final")
                if f2.get("smoother") != "DIC" or f2.get("nCellsInCoarsestLevel") != "77" \
                        or not num_eq({"r": f2.get("relTol")}, {"r": f1.get("relTol")}):
                    errs.append(f"{field}Final did not inherit config: {f2}")
            if errs:
                fails.append((f"{r['path']} {region or ''}", errs))
        except Exception as e:  # noqa: BLE001
            fails.append((f"{r['path']} {region or ''}", [f"{type(e).__name__}: {e}"]))
        finally:
            shutil.rmtree(tmp)
    for path, errs in fails:
        print(f"FAIL {path}")
        for e in errs:
            print(f"     {e}")
    print(f"{len(targets) - len(fails)}/{len(targets)} fvSolution files passed "
          f"({len(rows)} cases), {n_rew} rewritten")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
