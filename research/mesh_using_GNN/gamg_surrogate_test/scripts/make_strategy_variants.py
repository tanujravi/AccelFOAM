"""
make_strategy_variants.py

Test 3 of the refinement study: OTHER ways of generating new data points
from one OpenFOAM case, besides refinement (Test 1) and jitter (Test 2).
Each variant changes exactly one thing relative to the base mesh
(pitzDaily_struct_L1 by default) and is named <base>_v<name>, so the study
driver queues it, cross-evaluates it against the base, and
analyse_refinement.py (Q7) asks whether it moves the GAMG optimum or
landscape beyond noise -- i.e. whether it is a DISTINCT data point.

  vgrade3      blockMesh expansion ratios x3   (grade_mesh.py; same cells,
               same geometry; anisotropy / aspect ratio up)
  vgrade0.33   expansion ratios x1/3           (closer to uniform)
  vRe2         nu / 2  -> Re x2                (physics; same mesh)
  vRe0.5       nu x 2  -> Re x1/2
  vinitPot     potentialFoam initial field instead of the uniform start
               (CLAUDE.md sec 4.6: does the initial state move the optimum?)

Mesh utilities + one potentialFoam call (seconds). Runs under the SYSTEM
python; OpenFOAM must be sourced.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

from case_provenance import derive, write_provenance
from grade_mesh import grade_case

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "refinement_study" / "data"


def _run(cmd: list[str], cwd: Path, log: str) -> None:
    with open(cwd / log, "w") as fh:
        subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, check=True)


def _copy(base: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(base, dst, ignore=shutil.ignore_patterns("log.*"))


def grading(base: Path, factor: float, name: str) -> Path:
    dst = DATA / f"{base.name}_v{name}"
    if dst.exists():
        shutil.rmtree(dst)
    grade_case(base, dst, factor)          # copies + rewrites blockMeshDict
    _run(["blockMesh"], dst, "log.blockMesh")
    return dst


def reynolds(base: Path, factor: float, name: str) -> Path:
    """Re x factor via nu / factor (inlet velocity and geometry unchanged)."""
    dst = DATA / f"{base.name}_v{name}"
    _copy(base, dst)
    tp = dst / "constant" / "transportProperties"
    t = tp.read_text()
    m = re.search(r"^(nu\s+)([\d.eE+-]+)(\s*;)", t, re.M)
    nu = float(m.group(2))
    tp.write_text(t[:m.start(2)] + f"{nu / factor:g}" + t[m.end(2):])
    write_provenance(dst, derive(base, "reynolds", {"Re_factor": factor, "nu": nu / factor}))
    return dst


def init_potential(base: Path, name: str = "initPot") -> Path:
    """Initial U/p from potentialFoam instead of the uniform/zero start."""
    dst = DATA / f"{base.name}_v{name}"
    _copy(base, dst)
    fv = dst / "system" / "fvSolution"
    t = fv.read_text()
    if not re.search(r"\n    Phi\s*\n", t):
        t = t.replace("\n    pFinal\n", "\n    Phi\n    {\n        $p;\n    }\n\n    pFinal\n", 1) \
            if "\n    pFinal\n" in t else re.sub(r"(solvers\s*\{)", r"\1\n    Phi\n    {\n        solver GAMG; smoother GaussSeidel; tolerance 1e-06; relTol 0.01;\n    }\n", t, count=1)
    if "potentialFlow" not in t:
        t = t.rstrip() + "\n\npotentialFlow\n{\n    nNonOrthogonalCorrectors 3;\n}\n"
    fv.write_text(t)
    # -writep evaluates div(div(phi,U)) to build p; pitzDaily has no scheme
    # for it (default none). Only potentialFoam reads it, simpleFoam does not.
    sc = dst / "system" / "fvSchemes"
    st = sc.read_text()
    if "div(div(phi,U))" not in st:
        st = re.sub(r"(divSchemes\s*\{)", r"\1\n    div(div(phi,U)) Gauss linear;", st, count=1)
        sc.write_text(st)
    _run(["potentialFoam", "-writep", "-noFunctionObjects"], dst, "log.potentialFoam")
    write_provenance(dst, derive(base, "initial_field", {"method": "potentialFoam -writep"}))
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="pitzDaily_struct_L1")
    ap.add_argument("--only", nargs="*", help="subset of variant names")
    a = ap.parse_args()
    base = DATA / a.base
    only = set(a.only or [])
    builders = {"grade3": lambda: grading(base, 3.0, "grade3"),
                "grade0.33": lambda: grading(base, 1 / 3, "grade0.33"),
                "Re2": lambda: reynolds(base, 2.0, "Re2"),
                "Re0.5": lambda: reynolds(base, 0.5, "Re0.5"),
                "initPot": lambda: init_potential(base)}
    made = [f() for k, f in builders.items() if not only or k in only]
    for d in made:
        _run(["checkMesh"], d, "log.checkMesh")
        t = (d / "log.checkMesh").read_text()
        ar = re.search(r"Max aspect ratio = ([\d.eE+-]+)", t)
        print(f"{d.name}: aspect {ar.group(1) if ar else '?'} "
              f"{'Mesh OK' if 'Mesh OK.' in t else 'checkMesh FAILED'}")


if __name__ == "__main__":
    main()
