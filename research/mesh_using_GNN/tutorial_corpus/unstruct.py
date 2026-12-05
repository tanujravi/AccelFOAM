#!/usr/bin/env python3
"""
unstruct.py

The unstructured variant of a prepared corpus case (2026-10-05): the same
domain, patches, BCs, physics and solver settings, re-meshed with
triangles/tetrahedra plus prismatic wall layers.

    data/<case_id>__unstruct/        meta/<case_id>__unstruct/prepare.json

From the prepared structured base (prepare.py):
  1. read the base mesh (polymesh_io): patches, volume, median wall-cell
     height (V_owner / A_wall), an interior point, and for one-cell-thick 2D
     cases the in-plane outline;
  2. gmsh (gmsh_remesh.py, system python):
       2D  triangles with a 3-layer quad boundary layer on the wall patches,
           extruded one cell (-> prisms, hexes in the layer);
       3D  re-parametrised boundary, tetrahedra;
  3. gmshToFoam, patch types copied from the base;
  4. 3D: 3 prism layers on the wall patches by snappyHexMesh in layer-only
     mode (as in the refinement study); first layer = the base's wall-cell
     height, growth 1.2;
  5. zones: if the base mesh has cell/face zones, the tutorial's topoSetDict
     is re-run and the zone names must come back;
  6. initial fields: mapFields from the base (consistent, same patch names);
  7. the global size h is iterated (n ~ h^-d) until the cell count is within
     TOL of the base's;
  8. checkMesh, then the base's decomposition (rank count) if it is parallel.

Out of scope (status `unsupported`): multi-region cases; patch types other
than patch / wall / empty / symmetry / symmetryPlane (cyclic, AMI, wedge,
mapped need matching or special faces); zones without a topoSetDict.

CLI (mesh utilities only, no solver):
    python unstruct.py <base_case_id> [...]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import polymesh_io as io  # noqa: E402
from prepare import decompose, mesh_quality, uniformize  # noqa: E402

ALLOWED_TYPES = {"patch", "wall", "empty", "symmetry", "symmetryPlane"}
BL_LAYERS, BL_RATIO = 3, 1.2
TOL = 0.15
MAX_ITER = 4

SNAPPY_LAYERS = """FoamFile {{ version 2.0; format ascii; class dictionary; object snappyHexMeshDict; }}
castellatedMesh false;
snap            false;
addLayers       true;
geometry {{}}
castellatedMeshControls
{{
    maxLocalCells 10000000; maxGlobalCells 20000000; minRefinementCells 0;
    maxLoadUnbalance 0.10; nCellsBetweenLevels 1; features (); refinementSurfaces {{}}
    resolveFeatureAngle 30; refinementRegions {{}}; locationInMesh {location};
    allowFreeStandingZoneFaces true;
}}
snapControls {{ nSmoothPatch 3; tolerance 2.0; nSolveIter 30; nRelaxIter 5; }}
addLayersControls
{{
    relativeSizes false;
    firstLayerThickness {first:g};
    thickness {thickness:g};
    minThickness {min_thickness:g};
    layers {{ "{patches}" {{ nSurfaceLayers {n}; }} }}
    nGrow 0; featureAngle 130; layerTerminationAngle -180;
    maxFaceThicknessRatio 0.5; nSmoothSurfaceNormals 1; nSmoothThickness 10;
    minMedialAxisAngle 90; maxThicknessToMedialRatio 0.3; nSmoothNormals 3;
    slipFeatureAngle 30; nRelaxIter 5; nBufferCellsNoExtrude 0;
    nLayerIter 50; nOuterIter 3;
}}
meshQualityControls
{{
    #includeEtc "caseDicts/meshQualityDict"
    nSmoothScale 4;
    errorReduction 0.75;
}}
mergeTolerance 1e-6;
"""


GMSH_SCRIPT = Path(__file__).resolve().parent / "gmsh_remesh.py"
RESERVED = "accelfoamDefaultFaces"


def gname(name: str) -> str:
    return RESERVED if name == "defaultFaces" else name


def bl_thickness(first: float) -> float:
    return first * (BL_RATIO ** BL_LAYERS - 1) / (BL_RATIO - 1)


def zone_count(case: Path, kind: str) -> list[str]:
    f = case / "constant" / "polyMesh" / kind
    if not f.exists():
        return []
    t = f.read_text(errors="ignore")
    t = re.sub(r"FoamFile\s*\{.*?\}", "", t, count=1, flags=re.S)
    return re.findall(r"^\s*(\w+)\s*\n\s*\{", t, re.M)


MESHING_DICTS = re.compile(r"^(blockMeshDict|topoSetDict|snappyHexMeshDict|refineMeshDict|"
                           r"extrudeMeshDict|surfaceFeature\w*Dict|meshQualityDict|"
                           r"mapFieldsDict|decomposeParDict)")


def used_zones(case: Path, names: list[str]) -> list[str]:
    """The zones some solver-side dictionary refers to (fvOptions, MRF,
    porosity, BCs ...). Zones made only by blockMesh's block names and
    referenced nowhere else are irrelevant to the run and need no rebuild."""
    if not names:
        return []
    texts = []
    for d in ("system", "constant", "0"):
        for f in (case / d).rglob("*") if (case / d).is_dir() else []:
            if not f.is_file() or "polyMesh" in f.parts or "triSurface" in f.parts:
                continue
            if MESHING_DICTS.match(f.name) or f.stat().st_size > 2_000_000:
                continue
            texts.append(f.read_text(errors="ignore"))
    # only lines that talk about zones count: a zone named like a patch
    # (squareBend's `outlet` block) must not match the patch's BCs
    zl = "\n".join(l for t in texts for l in t.splitlines() if re.search(r"[Zz]one", l))
    return [n for n in names if re.search(rf"\b{re.escape(n)}\b", zl)]


GROUPS: dict[str, str] = {}   # patch -> base inGroups list, set per build()


def fix_patch_types(boundary: Path, types: dict[str, str]) -> dict[str, str]:
    text = boundary.read_text(errors="ignore")
    found, out, pos = {}, [], 0
    for m in re.finditer(r"^(\s*)(\w+)(\s*\{)([^}]*)\}", text, re.M):
        name, body = m.group(2), m.group(4)
        if name == "FoamFile":
            continue
        if name in types:
            body = re.sub(r"\btype\s+\w+\s*;", f"type            {types[name]};", body, count=1)
            body = re.sub(r"^\s*physicalType\s+\w+\s*;[ \t]*\n", "", body, flags=re.M)
            # patch groups too: fields may set BCs by group (aerofoilNACA0012's
            # `freestream` = inlet + outlet), which gmshToFoam does not write
            body = re.sub(r"^\s*inGroups\s+[^;]*;[ \t]*\n", "", body, flags=re.M)
            if GROUPS.get(name):
                body = re.sub(r"(\btype\s+\w+\s*;)", rf"\1\n        inGroups        {GROUPS[name]};",
                              body, count=1)
        t = re.search(r"\btype\s+(\w+)", body)
        found[name] = t.group(1) if t else "?"
        out.append(text[pos:m.start()])
        out.append(f"{m.group(1)}{name}{m.group(3)}{body}}}")
        pos = m.end()
    out.append(text[pos:])
    boundary.write_text("".join(out))
    return found


def sh(cmd: list[str], cwd: Path, log: Path) -> int:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    log.write_text(r.stdout + r.stderr)
    return r.returncode


def mesh_once(case: Path, spec: dict, logdir: Path, it: int, types: dict, walls: list[str],
              first: float | None, interior: list[float], is2d: bool) -> dict:
    """gmsh -> gmshToFoam -> patch types -> (3D) snappy layers. Returns info."""
    pm = case / "constant" / "polyMesh"
    shutil.rmtree(pm, ignore_errors=True)
    msh = case / "unstruct.msh"
    spec = {**spec, "out": str(msh)}
    sp = case / "unstruct_spec.json"
    sp.write_text(json.dumps(spec))
    r = subprocess.run(["python3", str(GMSH_SCRIPT), str(sp)],
                       capture_output=True, text=True)
    (logdir / f"gmsh.{it}.log").write_text(r.stdout + r.stderr)
    sp.unlink()
    try:
        info = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return {"ok": False, "error": "gmsh produced no summary"}
    if not info.get("ok"):
        return info
    rc = sh(["gmshToFoam", str(msh)], case, logdir / f"log.gmshToFoam.{it}")
    msh.unlink(missing_ok=True)
    if rc != 0:
        return {"ok": False, "error": "gmshToFoam failed"}
    # gmshToFoam reserves `defaultFaces`; the base's patch of that name was
    # meshed as RESERVED and is renamed back here
    b = pm / "boundary"
    b.write_text(re.sub(rf"^(\s*){RESERVED}(\s*\n\s*\{{)", r"\1defaultFaces\2",
                        b.read_text(), flags=re.M))
    found = fix_patch_types(pm / "boundary", types)
    info["patches"] = found
    missing = sorted(set(types) - set(found))
    extra = sorted(set(found) - set(types))
    if missing or extra:
        return {"ok": False, "error": f"patches missing {missing} extra {extra}"}
    if not is2d and walls and first:
        (case / "system" / "snappyHexMeshDict").write_text(SNAPPY_LAYERS.format(
            location="({} {} {})".format(*interior), first=first,
            thickness=bl_thickness(first), min_thickness=0.1 * first,
            patches="(" + "|".join(walls) + ")", n=BL_LAYERS))
        rc = sh(["snappyHexMesh", "-overwrite"], case, logdir / f"log.snappyHexMesh.{it}")
        if rc != 0:
            return {"ok": False, "error": "snappyHexMesh layers failed"}
        text = (logdir / f"log.snappyHexMesh.{it}").read_text()
        cov = []
        for w in walls:
            # table row: patch  faces  target  mesh-layers  thickness[m]  thickness[%]
            # snappy prints this table after every outer pass: the last one is final
            ms = list(re.finditer(rf"^\s*{w}\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.eE+-]+)\s+([\d.]+)",
                                  text, re.M))
            m = ms[-1] if ms else None
            if m:
                cov.append({"patch": w, "faces": int(m.group(1)), "avg_layers": float(m.group(3)),
                            "thickness_m": float(m.group(4)), "thickness_pct": float(m.group(5))})
        info["layers"] = cov
    info["n_cells"] = io.read_mesh_any(case, case.parent / f".asc_{case.name}")["n_cells"]
    info["ok"] = True
    return info


def build(base_cid: str, cores: str = "0-8") -> dict:
    base = HERE / "data" / base_cid
    bprep = json.loads((HERE / "meta" / base_cid / "prepare.json").read_text())
    cid = f"{base_cid}__unstruct"
    case, root = HERE / "data" / cid, HERE / "meta" / cid
    logdir = root / "prep_logs"
    for d in (case, root):
        shutil.rmtree(d, ignore_errors=True)
    logdir.mkdir(parents=True)
    rep = {**{k: v for k, v in bprep.items() if k not in ("preprocessing", "notes", "status")},
           "case_id": cid, "status": "ok", "notes": [], "unstruct": {"base_case_id": base_cid}}

    def finish(status: str | None = None, note: str | None = None) -> dict:
        if status:
            rep["status"] = status
        if note:
            rep["notes"].append(note)
        (root / "prepare.json").write_text(json.dumps(rep, indent=1))
        if rep["status"] != "ok":
            shutil.rmtree(case, ignore_errors=True)
        return rep

    if bprep.get("regions"):
        return finish("unsupported", "multi-region")
    m = io.read_mesh_any(base, HERE / "data" / f".asc_{base_cid}")
    types = {p["name"]: p["type"] for p in m["patches"]}
    GROUPS.clear()
    GROUPS.update({p["name"]: p["inGroups"] for p in m["patches"] if p.get("inGroups")})
    bad = sorted({t for t in types.values() if t not in ALLOWED_TYPES})
    if bad:
        return finish("unsupported", f"patch types {bad}")
    zones = {k: used_zones(base, zone_count(base, k)) for k in ("cellZones", "faceZones", "pointZones")}
    if any(zones.values()) and not (base / "system" / "topoSetDict").exists():
        return finish("unsupported", f"zones {zones} used and no topoSetDict to rebuild them")
    C, S = io.face_geometry(m)
    V = io.cell_volumes(m, C, S)
    walls = [n for n, t in types.items() if t == "wall"]
    first = io.wall_first_height(m, walls, C, S, V) if walls else None
    interior = io.interior_point(m, C)
    is2d = "empty" in types.values()
    n_target = m["n_cells"]
    rep["unstruct"].update(n_target=n_target, bl_first=first, bl_layers=BL_LAYERS,
                           bl_ratio=BL_RATIO, dim="2D" if is2d else "3D")

    # the case: base files without its mesh and decomposition
    shutil.copytree(base, case, symlinks=True,
                    ignore=shutil.ignore_patterns("processor*", "polyMesh"))
    (case / "constant" / "polyMesh").mkdir(parents=True, exist_ok=True)

    if is2d:
        try:
            o = io.outline_2d(m, C, S)
        except ValueError as e:
            return finish("unsupported", f"2D outline: {e}")
        thick = o["hi"] - o["lo"]
        # (no up-front cap on the wall layer: the shortest wall segment is often
        # just a curve's discretisation (aerofoil), not a narrow feature; a
        # layer that does not fit is handled by the halving retry below)
        area = V.sum() / thick
        h = math.sqrt(2.3 * area / n_target)
        loops = [[[*v[:3], gname(v[3])] for v in lp] for lp in o["loops"]]
        spec = {"mode": "2d", "loops": loops, "axis": o["axis"], "lo": o["lo"], "hi": o["hi"],
                "back_patch": gname(o["back_patch"]), "front_patch": gname(o["front_patch"]),
                "wall_patches": walls,
                "bl": {"first": first, "ratio": BL_RATIO, "n": BL_LAYERS} if first else None}
        dim = 2
    else:
        stl_dir = case / "constant" / "unstruct_stl"
        stl_dir.mkdir(parents=True)
        stls = []
        for p in m["patches"]:
            f = stl_dir / f"{p['name']}.stl"
            io.write_stl(f, gname(p["name"]), io.boundary_triangles(m, p["name"]))
            stls.append({"name": gname(p["name"]), "path": str(f)})
        h = (6.0 * V.sum() / n_target) ** (1 / 3)
        spec = {"mode": "3d", "stl": stls}
        dim = 3

    hist = []
    info = {}
    halvings = 0
    for it in range(MAX_ITER + 4):
        info = mesh_once(case, {**spec, "h": h}, logdir, it, types, walls, first, interior, is2d)
        err = str(info.get("error"))
        if not info.get("ok") and is2d and spec.get("bl") and halvings < 4 \
                and not err.startswith(("gmshToFoam", "patches", "snappy")):
            # gmsh failed with the wall layer (layers from close walls collide,
            # e.g. damBreak's 24 mm obstacle): halve the first layer, retry
            halvings += 1
            first *= 0.5
            spec["bl"] = {**spec["bl"], "first": first}
            rep["notes"].append(f"gmsh BL failure, first layer halved to {first:.3g} m")
            rep["unstruct"]["bl_first"] = first
            continue
        hist.append({"h": h, **{k: info.get(k) for k in ("ok", "error", "n_cells", "layers")}})
        if not info.get("ok"):
            break
        ratio = info["n_cells"] / n_target
        if abs(ratio - 1) <= TOL:
            break
        h *= ratio ** (1 / dim)
    rep["unstruct"]["iterations"] = hist
    if not dim == 2:
        shutil.rmtree(case / "constant" / "unstruct_stl", ignore_errors=True)
    if not info.get("ok"):
        return finish("mesh_failed", info.get("error"))
    if abs(info["n_cells"] / n_target - 1) > TOL:
        rep["notes"].append(f"cell count {info['n_cells']} vs target {n_target} after {MAX_ITER} tries")

    # zones back from the tutorial's topoSetDict
    if any(zones.values()):
        sh(["topoSet"], case, logdir / "log.topoSet")
        got = {k: zone_count(case, k) for k in zones}
        lost = {k: sorted(set(zones[k]) - set(got[k])) for k in zones if set(zones[k]) - set(got[k])}
        if lost:
            return finish("unsupported", f"zones not rebuilt: {lost}")

    # initial fields from the structured base
    for f in (case / "0").rglob("*"):
        if f.is_file():
            t = f.read_text(errors="ignore")
            if "nonuniform" in t:
                f.write_text(uniformize(t))
    # gmshToFoam orders patches differently from the base, so -consistent
    # (which needs the same patch order) cannot be used: map patches by name
    pairs = " ".join(f"{n} {n}" for n, t in types.items() if t != "empty")
    (case / "system" / "mapFieldsDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object mapFieldsDict; }\n"
        f"patchMap ( {pairs} );\ncuttingPatches ( );\n")
    if sh(["mapFields", str(base), "-sourceTime", "latestTime"], case,
          logdir / "log.mapFields") != 0:
        return finish("map_failed", "mapFields failed")
    shutil.rmtree(case / "0" / "polyMesh", ignore_errors=True)

    q = mesh_quality(case)
    rep["unstruct"]["quality"] = q
    if q["max_non_ortho"] is not None and q["max_non_ortho"] > 85:
        return finish("bad_quality", f"max non-orthogonality {q['max_non_ortho']}")
    if q["failed_checks"] > 0:
        # e.g. aerofoilNACA0012: skewness 23 at the trailing edge
        return finish("bad_quality", f"checkMesh failed {q['failed_checks']} check(s): {q}")
    rep["n_cells"] = info["n_cells"]
    rep["unstruct"]["h"] = h
    if bprep.get("n_procs", 1) > 1:
        decompose(case, bprep["n_procs"], logdir)
    rep["n_procs"] = bprep.get("n_procs", 1)
    return finish()


ROBUST = {1: (1, 0.5), 2: (2, 0.33)}   # level -> (nNonOrthogonalCorrectors, limiter)


def _block_span(text: str, name: str) -> tuple[int, int] | None:
    m = re.search(rf"^{name}\s*\{{", text, re.M)
    if not m:
        return None
    depth, i = 0, m.end() - 1
    while i < len(text):
        depth += text[i] == "{"
        depth -= text[i] == "}"
        i += 1
        if depth == 0:
            return m.start(), i
    return None


def make_robust(cid: str, level: int) -> dict:
    """Non-orthogonality settings for an unstructured variant whose default
    run diverged with the tutorial's (structured-mesh) settings: at least n
    non-orthogonal correctors in SIMPLE/PISO/PIMPLE, and `limited corrected
    <lim>` in place of `corrected` in laplacianSchemes and snGradSchemes.
    Applied to fvSolution AND fvSolution.shipped, so the shipped-setup anchor
    stays comparable. Recorded in prepare.json (unstruct.robust)."""
    n, lim = ROBUST[level]
    case = HERE / "data" / cid
    for fname in ("fvSolution", "fvSolution.shipped"):
        f = case / "system" / fname
        if not f.exists():
            continue
        t = f.read_text(errors="ignore")
        for blk in ("SIMPLE", "PISO", "PIMPLE"):
            sp = _block_span(t, blk)
            if not sp:
                continue
            b = t[sp[0]:sp[1]]
            if re.search(r"nNonOrthogonalCorrectors\s+\d+", b):
                b = re.sub(r"(nNonOrthogonalCorrectors\s+)(\d+)",
                           lambda m: f"{m.group(1)}{max(int(m.group(2)), n)}", b)
            else:
                b = b[:b.index("{") + 1] + f"\n    nNonOrthogonalCorrectors {n};" + b[b.index("{") + 1:]
            t = t[:sp[0]] + b + t[sp[1]:]
        f.write_text(t)
    f = case / "system" / "fvSchemes"
    t = f.read_text(errors="ignore")
    for blk in ("laplacianSchemes", "snGradSchemes"):
        sp = _block_span(t, blk)
        if sp:
            b = re.sub(r"(?:limited\s+(?:corrected\s+)?[\d.]+|(?<!un)\bcorrected\b)",
                       f"limited corrected {lim}", t[sp[0]:sp[1]])
            t = t[:sp[0]] + b + t[sp[1]:]
    f.write_text(t)
    pj = HERE / "meta" / cid / "prepare.json"
    rep = json.loads(pj.read_text())
    rep["unstruct"]["robust"] = {"level": level, "nNonOrthogonalCorrectors_min": n, "limiter": lim}
    rep["notes"].append(f"default diverged with tutorial settings: robust level {level} "
                        f"(>= {n} non-orth correctors, limited corrected {lim})")
    pj.write_text(json.dumps(rep, indent=1))
    return rep["unstruct"]["robust"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="+")
    a = ap.parse_args()
    for c in a.cases:
        r = build(c)
        print(json.dumps({"case_id": r["case_id"], "status": r["status"], "n_cells": r.get("n_cells"),
                          "notes": r["notes"], "iterations": r["unstruct"].get("iterations"),
                          "quality": r["unstruct"].get("quality")}, default=str), flush=True)


if __name__ == "__main__":
    main()
