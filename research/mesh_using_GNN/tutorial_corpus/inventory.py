#!/usr/bin/env python3
"""
inventory.py

Step 0 of the tutorial corpus (see README.md): walk $FOAM_TUTORIALS and write
inventory.csv, one row per case directory (a directory with
system/fvSolution and system/controlDict). Read-only: no OpenFOAM command is
run, nothing is copied.

For every case it records what the later steps need to decide whether, and
how, to run a GAMG campaign on it:
  - application, steady/transient (ddtSchemes default)
  - the pressure field (p_rgh if 0[.orig]/p_rgh exists, else p), the
    fvSolution key that resolves for it (literal first, then regex keys
    last-to-first, as OpenFOAM does), the solver/smoother that key names,
    and how that key is written (literal / regex shared with other fields)
  - mesh source and pre-processing steps, from Allrun if there is one
  - whether Allrun runs in parallel, and numberOfSubdomains
  - 2D (an `empty` patch in the p file) or 3D

Each case gets status `candidate` or `excluded`, with the reasons. The rules
are the EXCLUDE table below, kept in one place so they are easy to review.
An excluded case is not judged bad; it just needs machinery the campaign
pipeline does not have (dynamic mesh, multi-region, ...) or has no GAMG
pressure solve to tune.

CLI
---
    python inventory.py [--tutorials DIR] [--out inventory.csv]
"""
from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path

DEFAULT_TUTORIALS = "/usr/lib/openfoam/openfoam2406/tutorials"

# applications that are not flow solvers with a pressure equation to tune
NON_SOLVERS = {
    "potentialFoam", "snappyHexMesh", "decomposePar", "subsetMesh", "moveDynamicMesh",
    "laplacianFoam", "overLaplacianDyMFoam", "solidDisplacementFoam",
    "solidEquilibriumDisplacementFoam", "acousticFoam", "blockMesh", "foamRunTutorials",
}

# linear solvers that solve the pressure equation; any of them can be
# replaced by GAMG (prepare.py does). `diagonal` / none = no pressure solve.
PRESSURE_SOLVERS = {"GAMG", "PCG", "PBiCGStab", "PBiCG", "PPCG", "PPCR", "smoothSolver"}

# (reason, predicate on the row dict) -- a case is excluded if any matches
EXCLUDE = [
    ("template dir (setups.orig)", lambda r: "setups.orig" in r["path"]),
    ("no application in controlDict", lambda r: not r["application"]),
    ("not a pressure-solving flow solver", lambda r: r["application"] in NON_SOLVERS),
    ("adjoint solver", lambda r: r["application"].startswith("adjoint")),
    ("no linear solve for the pressure field", lambda r: r["p_solver"] not in PRESSURE_SOLVERS),
    ("dynamic mesh", lambda r: r["dynamic_mesh"] == "yes"),
    ("overset", lambda r: r["overset"] == "yes"),
    # externalCoupled BCs wait for an external program: alone, the run hangs
    ("externalCoupled BC (needs an external solver)", lambda r: r["external_coupled"] == "yes"),
    ("multi-region without a fluid region", lambda r: r["multi_region"] == "yes" and not r["regions"]),
    ("finiteArea", lambda r: r["path"].startswith("finiteArea")),
    ("mesh not reproducible from the case dir", lambda r: r["mesh_source"] == "unknown"),
]

MESH_TOOLS = ["snappyHexMesh", "blockMesh", "gmshToFoam", "fluentMeshToFoam",
              "fluent3DMeshToFoam", "star4ToFoam", "ideasUnvToFoam", "extrudeMesh",
              "cartesianMesh", "polyDualMesh", "m4", "foamyHexMesh", "extrude2DMesh"]
PREPROC_TOOLS = ["setFields", "setExprFields", "topoSet", "mapFields", "potentialFoam",
                 "createBaffles", "createPatch", "refineMesh", "refineHexMesh",
                 "changeDictionary", "mirrorMesh", "transformPoints", "mergeMeshes",
                 "stitchMesh", "renumberMesh", "applyBoundaryLayer", "surfaceFeatureExtract",
                 "setAlphaField", "foamDictionary", "restore0Dir", "subsetMesh",
                 "createZeroDirectory", "rotateMesh", "PDRsetFields", "createBaffles"]


# ---------------------------------------------------------------- dict parsing

def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def top_blocks(body: str) -> dict[str, str]:
    """Top-level `key { ... }` entries of a dictionary body (brace-matched).
    Keys keep their quotes, so regex keys stay recognisable."""
    out: dict[str, str] = {}
    i, n = 0, len(body)
    key_re = re.compile(r'\s*("[^"]*"|[^\s{};"]+)\s*\{')
    while i < n:
        m = key_re.match(body, i)
        if not m:
            j = body.find(";", i)
            k = body.find("{", i)
            if j == -1 and k == -1:
                break
            if k != -1 and (j == -1 or k < j):
                # a block whose key the regex did not take (unusual); skip it
                depth, p = 0, k
                while p < n:
                    depth += body[p] == "{"
                    depth -= body[p] == "}"
                    p += 1
                    if depth == 0:
                        break
                i = p
            else:
                i = j + 1
            continue
        depth, p = 1, m.end()
        while p < n and depth:
            depth += body[p] == "{"
            depth -= body[p] == "}"
            p += 1
        out[m.group(1)] = body[m.end():p - 1]
        i = p
    return out


def entry(body: str, name: str) -> str | None:
    m = re.search(rf"(?:^|[\s;{{}}]){re.escape(name)}\s+([^;{{}}]+);", body)
    return m.group(1).strip() if m else None


def solvers_dict(fvsolution: Path) -> dict[str, str]:
    text = strip_comments(fvsolution.read_text(errors="ignore"))
    blocks = top_blocks(text)
    return top_blocks(blocks.get("solvers", ""))


def resolve_key(solvers: dict[str, str], field: str) -> str | None:
    """The solvers key OpenFOAM would use for `field`: an exact literal key,
    else the last-defined regex key that fully matches."""
    if field in solvers:
        return field
    for key in reversed(list(solvers)):
        if key.startswith('"'):
            try:
                if re.fullmatch(key.strip('"'), field):
                    return key
            except re.error:
                continue
    return None


def resolved_entry(solvers: dict[str, str], key: str, name: str, depth: int = 0) -> str | None:
    """`name` in block `key`, following `$other` inheritance inside solvers."""
    body = solvers.get(key, "")
    val = entry(body, name)
    if val is not None or depth > 5:
        return val
    for ref in re.findall(r"\$([A-Za-z_][\w.]*)", body):
        rk = resolve_key(solvers, ref)
        if rk and rk != key:
            v = resolved_entry(solvers, rk, name, depth + 1)
            if v is not None:
                return v
    return None


# ---------------------------------------------------------------- per case

def zero_dir(case: Path) -> Path | None:
    for d in ("0", "0.orig"):
        if (case / d).is_dir():
            return case / d
    return None


def allrun_text(case: Path) -> str:
    """Allrun and Allrun.pre together (most Allruns call ./Allrun.pre for
    the mesh, and some cases have only one of the two)."""
    return "\n".join(f.read_text(errors="ignore") for f in
                     (case / "Allrun.pre", case / "Allrun") if f.is_file())


def fluid_regions(case: Path) -> list[str]:
    """Fluid regions listed in constant/regionProperties ([] if none)."""
    rp = case / "constant" / "regionProperties"
    if not rp.is_file():
        return []
    m = re.search(r"\bfluid\s*\(([^)]*)\)", strip_comments(rp.read_text(errors="ignore")))
    return m.group(1).split() if m else []


def inspect_case(case: Path, root: Path) -> dict:
    rel = str(case.relative_to(root))
    ctrl = strip_comments((case / "system" / "controlDict").read_text(errors="ignore"))
    app = entry(ctrl, "application") or ""

    schemes = case / "system" / "fvSchemes"
    ddt = ""
    if schemes.is_file():
        sb = top_blocks(strip_comments(schemes.read_text(errors="ignore")))
        ddt = entry(sb.get("ddtSchemes", ""), "default") or ""
    # SIMPLE-family solvers have no ddt term, so their ddtScheme is ignored
    # (incompressible/simpleFoam/squareBend ships `default Euler;`)
    if "steadyState" in ddt or re.search(r"[Ss]imple", app):
        steady = "steady"
    else:
        steady = "pseudo" if "localEuler" in ddt else "transient"

    # multi-region (chtMultiRegion*): the pressure (p_rgh) is solved in each
    # FLUID region, with settings in system/<region>/fvSolution
    regions = fluid_regions(case)
    if regions:
        field = "p_rgh"
        sol_dir = case / "system" / regions[0]
        z = zero_dir(case)
    else:
        z = zero_dir(case)
        field = "p_rgh" if z and (z / "p_rgh").exists() else "p"
        sol_dir = case / "system"

    solvers = solvers_dict(sol_dir / "fvSolution") if (sol_dir / "fvSolution").exists() else {}
    key = resolve_key(solvers, field)
    p_solver = resolved_entry(solvers, key, "solver") if key else None
    smoother = resolved_entry(solvers, key, "smoother") if key else None
    if key is None:
        key_style = "missing"
    elif not key.startswith('"'):
        key_style = "literal"
    else:
        key_style = "regex"
    fkey = resolve_key(solvers, field + "Final")
    final_solver = resolved_entry(solvers, fkey, "solver") if fkey else None

    run = allrun_text(case)
    # shell comments only: the C-comment stripper must not see shell code,
    # where `${0%/*}` ... `processor*/0` reads as a /* ... */ comment
    run_code = re.sub(r"(^|\s)#[^\n]*", r"\1", run)
    mesh_tools = [t for t in MESH_TOOLS if re.search(rf"\b{t}\b", run_code)]
    if (case / "constant" / "polyMesh" / "faces").exists() or \
            (case / "constant" / "polyMesh" / "faces.gz").exists():
        mesh_source = "shipped"
    elif re.search(r"resources/\S*(polyMesh|mesh)", run_code) or \
            re.search(r"\bcp\b[^\n]*polyMesh", run_code):
        mesh_source = "copied:" + ("+".join(mesh_tools) or "polyMesh")
    elif mesh_tools:
        mesh_source = "+".join(mesh_tools)
    elif not run and (case / "system" / "blockMeshDict").exists():
        mesh_source = "blockMesh"
    elif not run and (case / "constant" / "polyMesh" / "blockMeshDict").exists():
        mesh_source = "blockMesh"
    else:
        mesh_source = "unknown"
    preproc = [t for t in PREPROC_TOOLS if re.search(rf"\b{t}\b", run_code)]
    parallel = bool(re.search(r"\brunParallel\b|\bdecomposePar\b", run_code))
    n_sub = ""
    dpd = case / "system" / "decomposeParDict"
    if dpd.is_file():
        n_sub = entry(strip_comments(dpd.read_text(errors="ignore")), "numberOfSubdomains") or ""
    # Allrun that drives other directories (e.g. `(cd ../base && ...)`, cloneCase)
    nested = bool(re.search(r"\bcloneCase\b|\bcloneParallelCase\b|\bcd\s+\.\.|foamRunTutorials", run_code))

    dyn = case / "constant" / "dynamicMeshDict"
    dynamic = "no"
    if dyn.is_file():
        dt = strip_comments(dyn.read_text(errors="ignore"))
        dtype = entry(dt, "dynamicFvMesh") or entry(dt, "type") or ""
        dynamic = "no" if dtype in ("", "staticFvMesh") else "yes"
    overset = "yes" if "overset" in rel.lower() or re.search(r"\boverset\b", run_code) else "no"
    multi_region = "yes" if (case / "constant" / "regionProperties").exists() else "no"
    ext = "no"
    for d in ("0", "0.orig", "system", "constant"):
        for f in (case / d).rglob("*") if (case / d).is_dir() else []:
            if f.is_file() and f.stat().st_size < 2_000_000 and \
                    "externalCoupled" in f.read_text(errors="ignore"):
                ext = "yes"
                break
        if ext == "yes":
            break

    two_d = ""
    if z and (z / field).exists():
        two_d = "2D" if re.search(r"type\s+empty\s*;", (z / field).read_text(errors="ignore")) else "3D"

    row = {
        "path": rel, "application": app, "steady": steady, "field": field,
        "p_key": key or "", "p_key_style": key_style, "p_solver": p_solver or "",
        "p_smoother": smoother or "", "final_solver": final_solver or "",
        "has_allrun": "yes" if run else "no", "mesh_source": mesh_source,
        "preproc": "+".join(preproc), "parallel": "yes" if parallel else "no",
        "n_subdomains": n_sub, "nested_allrun": "yes" if nested else "no",
        "dynamic_mesh": dynamic, "overset": overset, "multi_region": multi_region,
        "regions": ",".join(regions), "external_coupled": ext,
        "dim": two_d, "has_residualControl": "yes" if (sol_dir / "fvSolution").exists() and
        "residualControl" in strip_comments((sol_dir / "fvSolution").read_text(errors="ignore"))
        else "no",
    }
    reasons = [why for why, pred in EXCLUDE if pred(row)]
    row["status"] = "excluded" if reasons else "candidate"
    row["reasons"] = "; ".join(reasons)
    return row


def find_cases(root: Path) -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        if d.name == "system" and "fvSolution" in filenames and "controlDict" in filenames:
            out.append(d.parent)
            dirnames[:] = []
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tutorials", default=os.environ.get("FOAM_TUTORIALS", DEFAULT_TUTORIALS))
    ap.add_argument("--out", default=str(Path(__file__).with_name("inventory.csv")))
    a = ap.parse_args()
    root = Path(a.tutorials)
    rows = [inspect_case(c, root) for c in find_cases(root)]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_cand = sum(r["status"] == "candidate" for r in rows)
    print(f"{len(rows)} cases, {n_cand} candidates -> {a.out}")


if __name__ == "__main__":
    main()
