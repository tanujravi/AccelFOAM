"""
gmsh_mesh.py

Builds an UNSTRUCTURED mesh of a tutorial geometry, at a target cell count,
as an OpenFOAM case that is otherwise identical to the structured original.

Why this exists (refinement study, research/mesh_using_GNN/refinement_study/):
the question is whether the optimal GAMG config moves with refinement, and
whether it moves the SAME way on structured and unstructured meshes. That
needs the same geometry, BCs, physics and solver settings meshed two ways,
at matched cell counts -- so the only differences are mesh type and size.

    pitzDaily  (2D)  triangles, extruded one layer -> prisms, `empty` front/back
    squareBend (3D)  tetrahedra

What is copied from the template case, unchanged: 0/ (or 0.orig/),
constant/ except polyMesh, system/ except blockMeshDict. Patch NAMES come
from gmsh physical groups and match the template, so 0/ applies as is;
patch TYPES are copied from the template's polyMesh/boundary afterwards,
because gmshToFoam writes every patch as `patch`.

Grading. The structured pitzDaily is graded towards the walls and the shear
layer; squareBend is uniform. The gmsh meshes follow the same intent:
pitzDaily gets a distance-to-wall size field (finest at the walls, see
PITZ_WALL_*), squareBend is uniform. This is recorded in provenance. It is
NOT an exact match of the structured grading, and cannot be -- the two
families differ in size distribution as well as cell type, which is why
checkMesh metadata is logged for every mesh (see the study README).

Cell count is hit by iterating the global size h: n ~ h^-d, so each step
rescales h by (n/target)^(1/d). Converges in 2-4 meshings.

Runs under the SYSTEM python (the gmsh API is installed there, not in the
project venv). gmshToFoam needs OpenFOAM sourced:
    source /usr/lib/openfoam/openfoam2406/etc/bashrc
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import gmsh

from case_provenance import derive, write_provenance

# pitzDaily outline, mm (from the tutorial blockMeshDict vertices), walked
# anticlockwise from the bottom of the inlet. Each edge is tagged with the
# patch it belongs to in the structured case.
PITZ_OUTLINE_MM = [
    ((-20.6, 0.0), "lowerWall"),     # -> (0, 0)
    ((0.0, 0.0), "lowerWall"),       # -> (0, -25.4)
    ((0.0, -25.4), "lowerWall"),     # -> (206, -25.4)
    ((206.0, -25.4), "lowerWall"),   # -> (290, -16.6)
    ((290.0, -16.6), "outlet"),      # -> (290, 16.6)
    ((290.0, 16.6), "upperWall"),    # -> (206, 25.4)
    ((206.0, 25.4), "upperWall"),    # -> (0, 25.4)
    ((0.0, 25.4), "upperWall"),      # -> (-20.6, 25.4)
    ((-20.6, 25.4), "inlet"),        # -> back to (-20.6, 0)
]
PITZ_Z = (-0.0005, 0.0005)
# size at the wall = h * PITZ_WALL_RATIO, blending to h over PITZ_WALL_DIST
PITZ_WALL_RATIO = 0.7   # was 0.4 before prism layers took over the wall resolution
PITZ_WALL_DIST = 0.008

# squareBend, m (from the tutorial blockMeshDict: xin -50, xout -500,
# rad0 25, rad1 75, zmax 25, all in mm)
SB_XIN, SB_XOUT, SB_R0, SB_R1, SB_Z = -0.05, -0.5, 0.025, 0.075, 0.025


# Prism layers at the walls. Without them the k-epsilon wall functions see
# skewed, uneven wall-adjacent triangles/tets and the tutorial setups diverge
# (probe of 2026-10-02: every gmsh mesh but one diverged or stalled). The
# FIRST layer height is matched to the structured mesh's wall-cell height
# at the same refinement level (measured by prepare_refinement_study.py),
# so both families give the wall functions the same near-wall cell.
BL_LAYERS = 3
BL_RATIO = 1.2


def bl_thickness(first: float, n: int = BL_LAYERS, ratio: float = BL_RATIO) -> float:
    return first * (ratio ** n - 1) / (ratio - 1)


def _build_pitzdaily(h: float, bl_first: float | None = None) -> None:
    geo = gmsh.model.geo
    pts = [geo.addPoint(x * 1e-3, y * 1e-3, PITZ_Z[0]) for (x, y), _ in PITZ_OUTLINE_MM]
    lines, patch_of_line = [], {}
    for i, (_, patch) in enumerate(PITZ_OUTLINE_MM):
        ln = geo.addLine(pts[i], pts[(i + 1) % len(pts)])
        lines.append(ln)
        patch_of_line[ln] = patch
    surf = geo.addPlaneSurface([geo.addCurveLoop(lines)])

    out = geo.extrude([(2, surf)], 0, 0, PITZ_Z[1] - PITZ_Z[0],
                      numElements=[1], recombine=True)
    geo.synchronize()
    # extrude returns [top, volume, lateral surfaces in curve-loop order]
    top, vol, laterals = out[0][1], out[1][1], [t for _, t in out[2:]]

    groups: dict[str, list[int]] = {}
    for ln, lat in zip(lines, laterals):
        groups.setdefault(patch_of_line[ln], []).append(lat)
    groups["frontAndBack"] = [surf, top]
    for name, tags in groups.items():
        gmsh.model.addPhysicalGroup(2, tags, name=name)
    gmsh.model.addPhysicalGroup(3, [vol], name="internal")

    wall_curves = [ln for ln in lines if patch_of_line[ln].endswith("Wall")]
    f_dist = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", wall_curves)
    gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 200)
    f_thr = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(f_thr, "InField", f_dist)
    gmsh.model.mesh.field.setNumber(f_thr, "SizeMin", h * PITZ_WALL_RATIO)
    gmsh.model.mesh.field.setNumber(f_thr, "SizeMax", h)
    gmsh.model.mesh.field.setNumber(f_thr, "DistMin", 0.0)
    gmsh.model.mesh.field.setNumber(f_thr, "DistMax", PITZ_WALL_DIST)
    background = f_thr

    if bl_first:
        # Where the layers END (against inlet/outlet) or MEET (the concave
        # corner at the step foot) gmsh fills the gap with skewed triangles:
        # 72 deg faces at the inlet/outlet ends and 48 deg at the step foot,
        # where epsilon then stayed negative and SIMPLE never converged
        # (single-case diagnosis, pitzDaily unstruct L1). Shrink the core size
        # to the layer thickness around those points so the transition is
        # gradual.
        corner_pts = [pts[i] for i, ((x, y), _) in enumerate(PITZ_OUTLINE_MM)
                      if (x, y) in {(-20.6, 0.0), (-20.6, 25.4), (0.0, -25.4),
                                    (290.0, -16.6), (290.0, 16.6)}]
        t_bl = bl_thickness(bl_first)
        f_cd = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_cd, "PointsList", corner_pts)
        f_ct = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_ct, "InField", f_cd)
        gmsh.model.mesh.field.setNumber(f_ct, "SizeMin", t_bl)
        gmsh.model.mesh.field.setNumber(f_ct, "SizeMax", h)
        gmsh.model.mesh.field.setNumber(f_ct, "DistMin", t_bl)
        gmsh.model.mesh.field.setNumber(f_ct, "DistMax", 6 * t_bl)
        background = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(background, "FieldsList", [f_thr, f_ct])
    gmsh.model.mesh.field.setAsBackgroundMesh(background)

    if bl_first:
        # quads grown off the wall curves; extrusion turns them into hexes.
        # The step's convex corner (0,0) gets a fan so the layers wrap it.
        step_corner = pts[1]
        f_bl = gmsh.model.mesh.field.add("BoundaryLayer")
        gmsh.model.mesh.field.setNumbers(f_bl, "CurvesList", wall_curves)
        gmsh.model.mesh.field.setNumber(f_bl, "Size", bl_first)
        gmsh.model.mesh.field.setNumber(f_bl, "Ratio", BL_RATIO)
        gmsh.model.mesh.field.setNumber(f_bl, "Thickness", bl_thickness(bl_first))
        gmsh.model.mesh.field.setNumber(f_bl, "Quads", 1)
        gmsh.model.mesh.field.setNumbers(f_bl, "FanPointsList", [step_corner])
        gmsh.model.mesh.field.setAsBoundaryLayer(f_bl)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)


def _build_squarebend(h: float, bl_first: float | None = None) -> None:
    # 3D prism layers are NOT built here: gmsh's BoundaryLayer field is
    # 2D-only. They are added afterwards by snappyHexMesh in layer-only mode
    # (add_prism_layers_snappy), which keeps the core tets.
    occ = gmsh.model.occ
    z0 = -SB_Z
    inlet_leg = occ.addRectangle(SB_XIN, SB_R0, z0, -SB_XIN, SB_R1 - SB_R0)
    outlet_leg = occ.addRectangle(SB_XOUT, -SB_R1, z0, -SB_XOUT, SB_R1 - SB_R0)
    ring = occ.cut([(2, occ.addDisk(0, 0, z0, SB_R1, SB_R1))],
                   [(2, occ.addDisk(0, 0, z0, SB_R0, SB_R0))])[0]
    left = occ.addRectangle(-2 * SB_R1, -2 * SB_R1, z0, 2 * SB_R1, 4 * SB_R1)
    half_ring = occ.cut(ring, [(2, left)])[0]
    face = occ.fuse([(2, inlet_leg)], [(2, outlet_leg)] + half_ring)[0]
    occ.extrude(face, 0, 0, 2 * SB_Z)
    occ.synchronize()

    vols = [t for _, t in gmsh.model.getEntities(3)]
    if len(vols) > 1:  # the fuse may leave internal seams; make them conformal
        occ.fragment([(3, v) for v in vols[:1]], [(3, v) for v in vols[1:]])
        occ.synchronize()
        vols = [t for _, t in gmsh.model.getEntities(3)]

    outer = gmsh.model.getBoundary([(3, v) for v in vols], combined=True, oriented=False)
    groups: dict[str, list[int]] = {"inlet": [], "outlet": [], "walls": []}
    tol = 1e-6
    for _, s in outer:
        xmin, _, _, xmax, _, _ = gmsh.model.getBoundingBox(2, abs(s))
        if abs(xmin - SB_XIN) < tol and abs(xmax - SB_XIN) < tol:
            groups["inlet"].append(abs(s))
        elif abs(xmin - SB_XOUT) < tol and abs(xmax - SB_XOUT) < tol:
            groups["outlet"].append(abs(s))
        else:
            groups["walls"].append(abs(s))
    if not groups["inlet"] or not groups["outlet"]:
        raise RuntimeError(f"squareBend: failed to identify inlet/outlet faces: {groups}")
    for name, tags in groups.items():
        gmsh.model.addPhysicalGroup(2, tags, name=name)
    gmsh.model.addPhysicalGroup(3, vols, name="internal")

    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)


GEOMETRIES = {
    # name: (builder, dimension of the size scaling, initial h guess in m)
    "pitzDaily": (_build_pitzdaily, 2, 0.002),
    "squareBend": (_build_squarebend, 3, 0.004),
}


def _mesh_once(geometry: str, h: float, msh_path: Path | None,
               bl_first: float | None = None) -> int:
    """Mesh at global size h; return the cell (3D element) count."""
    builder, _, _ = GEOMETRIES[geometry]
    gmsh.clear()
    gmsh.model.add(geometry)
    builder(h, bl_first)
    gmsh.option.setNumber("Mesh.Algorithm", 6)     # Frontal-Delaunay (2D)
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)   # Delaunay (3D)
    gmsh.model.mesh.generate(3)
    _, tags, _ = gmsh.model.mesh.getElements(3)
    n = int(sum(len(t) for t in tags))
    if msh_path is not None:
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.write(str(msh_path))
    return n


def mesh_to_target(geometry: str, target: int, msh_path: Path,
                   tol: float = 0.05, max_iter: int = 8,
                   bl_first: float | None = None) -> dict:
    _, dim, h = GEOMETRIES[geometry]
    history, failures = [], []

    def robust(h_try: float, path):
        # gmsh's 2D boundary-layer insertion intermittently fails with "Edge
        # not recovered" at one size and succeeds 3% away (seen on pitzDaily
        # at every level). Nudge h and retry rather than hand-tune per mesh;
        # the failures are recorded in the returned info.
        for k in range(8):
            try:
                return h_try, _mesh_once(geometry, h_try, path, bl_first)
            except Exception as e:  # noqa: BLE001 - gmsh raises plain Exception
                failures.append((h_try, str(e)[:60]))
                h_try *= 1.03 if k % 2 == 0 else 0.97 ** 2
        raise RuntimeError(f"{geometry}: gmsh failed 8 times near h={h_try}: {failures[-1]}")

    for _ in range(max_iter):
        h, n = robust(h, None)
        history.append((h, n))
        if abs(n - target) / target <= tol:
            break
        h *= (n / target) ** (1.0 / dim)
    else:
        # take the closest h seen rather than failing -- the caller checks
        # the final count against its own tolerance
        h, _ = min(history, key=lambda hn: abs(hn[1] - target))
    h, n = robust(h, msh_path)
    return {"h": h, "n_cells": n, "target": target, "history": history,
            "gmsh_failures": failures}


def _patch_types(boundary_file: Path) -> dict[str, str]:
    text = boundary_file.read_text(errors="ignore")
    return {m.group(1): m.group(2) for m in
            re.finditer(r"^\s*(\w+)\s*\{[^}]*?\btype\s+(\w+)\s*;", text, re.M | re.S)}


def _fix_patch_types(boundary_file: Path, types: dict[str, str]) -> dict[str, str]:
    """Set each patch's `type` to the template's, and drop gmshToFoam's
    `physicalType` line. Returns the patches found, for the caller to check."""
    text = boundary_file.read_text(errors="ignore")
    found: dict[str, str] = {}
    out, pos = [], 0
    for m in re.finditer(r"^(\s*)(\w+)(\s*\{)([^}]*)\}", text, re.M):
        name, body = m.group(2), m.group(4)
        if name == "FoamFile":
            continue
        if name in types:
            body = re.sub(r"\btype\s+\w+\s*;", f"type            {types[name]};", body, count=1)
            body = re.sub(r"^\s*physicalType\s+\w+\s*;[ \t]*\n", "", body, flags=re.M)
        t = re.search(r"\btype\s+(\w+)", body)
        found[name] = t.group(1) if t else "?"
        out.append(text[pos:m.start()])
        out.append(f"{m.group(1)}{name}{m.group(3)}{body}}}")
        pos = m.end()
    out.append(text[pos:])
    boundary_file.write_text("".join(out))
    return found


_SKIP_TOP = re.compile(r"^(\d+(\.\d+)?|processor\d+|postProcessing|pMatrixDump|log\..*)$")


_SNAPPY_LAYERS = """FoamFile {{ version 2.0; format ascii; class dictionary; object snappyHexMeshDict; }}
// layer-only snappyHexMesh, after tutorials/mesh/snappyHexMesh/addLayersToFaceZone
castellatedMesh false;
snap            false;
addLayers       true;
geometry {{}}
castellatedMeshControls
{{
    maxLocalCells 1000000; maxGlobalCells 2000000; minRefinementCells 0;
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
    layers {{ {patch} {{ nSurfaceLayers {n}; }} }}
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


def add_prism_layers_snappy(case: Path, first: float, location: tuple,
                            patch: str = "walls") -> dict:
    """Grow BL_LAYERS prism layers off `patch` into an existing (tet) mesh
    with snappyHexMesh's layer-only mode. snappy shrinks the existing cells
    and may refuse layers where mesh quality would suffer, so the achieved
    coverage is parsed from its log and returned -- check it, don't assume."""
    (case / "system" / "snappyHexMeshDict").write_text(_SNAPPY_LAYERS.format(
        location="({} {} {})".format(*location), first=first,
        thickness=bl_thickness(first), min_thickness=0.1 * first,
        patch=patch, n=BL_LAYERS))
    with open(case / "log.snappyHexMesh", "w") as log:
        subprocess.run(["snappyHexMesh", "-overwrite"], cwd=case, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    text = (case / "log.snappyHexMesh").read_text()
    # summary table row: "<patch>  <faces>  <avg layers>  <thickness> ..."
    m = re.search(rf"^\s*{patch}\s+(\d+)\s+([\d.]+)\s+([\d.eE+-]+)\s+([\d.]+)",
                  text, re.M)
    return {"faces": int(m.group(1)), "avg_layers": float(m.group(2)),
            "thickness_m": float(m.group(3)), "thickness_pct": float(m.group(4))} if m else {}


def _owner_cells(case: Path) -> int:
    head = (case / "constant" / "polyMesh" / "owner").read_text(errors="ignore")[:2000]
    return int(re.search(r"nCells:(\d+)", head).group(1))


def build_case(geometry: str, template: Path, dst: Path, target: int,
               bl_first: float | None = None) -> dict:
    template, dst = Path(template), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for child in template.iterdir():
        if child.name != "0" and _SKIP_TOP.match(child.name):
            continue
        if child.is_dir():
            shutil.copytree(child, dst / child.name,
                            ignore=shutil.ignore_patterns("polyMesh"))
        else:
            shutil.copy2(child, dst / child.name)
    (dst / "system" / "blockMeshDict").unlink(missing_ok=True)

    types = _patch_types(template / "constant" / "polyMesh" / "boundary")
    snappy_layers = geometry == "squareBend" and bl_first

    def mesh_and_convert(tet_target: int) -> dict:
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        try:
            # 2D layers are built by gmsh itself; 3D ones by snappy below
            info = mesh_to_target(geometry, tet_target, dst / "mesh.msh",
                                  bl_first=None if snappy_layers else bl_first)
        finally:
            gmsh.finalize()
        # a previous snappy pass leaves refinement-level fields that no longer
        # match a re-converted mesh ("Number of cells in mesh does not equal
        # size of cellLevel" abort); they are snappy bookkeeping, not mesh
        for stale in ("cellLevel", "pointLevel", "level0Edge", "surfaceIndex"):
            (dst / "constant" / "polyMesh" / stale).unlink(missing_ok=True)
        with open(dst / "log.gmshToFoam", "w") as log:
            subprocess.run(["gmshToFoam", "mesh.msh"], cwd=dst, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        (dst / "mesh.msh").unlink()
        found = _fix_patch_types(dst / "constant" / "polyMesh" / "boundary", types)
        if set(found) != set(types) or any(found[k] != types[k] for k in types):
            raise RuntimeError(f"patch mismatch: template {types}, gmsh case {found}")
        return info

    info = mesh_and_convert(target)
    found = types
    if snappy_layers:
        # layers add cells, so mesh twice: once to learn how many the layers
        # add at this size, then again with the tet target reduced by that
        # Layers add cells, so the tet target must be lower than the final
        # target. A one-shot "target minus cells added" over-corrected
        # (47k target -> 30k final): coarser tets also mean fewer wall faces
        # and so fewer layer cells. Rescale the tet target proportionally
        # until the FINAL count is within 5%.
        location = (0.5 * SB_XOUT, -0.5 * (SB_R0 + SB_R1), 0.0)
        tet_target, passes, max_passes = target, [], 5
        for k in range(max_passes):
            layers = add_prism_layers_snappy(dst, bl_first, location)
            final = _owner_cells(dst)
            passes.append((tet_target, final))
            if abs(final - target) / target <= 0.05 or k == max_passes - 1:
                # never leave the loop right after a re-mesh: the case on disk
                # must be the LAYERED mesh (an earlier version re-meshed on the
                # last pass and left a layer-free mesh behind)
                break
            tet_target = max(int(tet_target * target / final), target // 10)
            info = mesh_and_convert(tet_target)
        info["layers"] = layers
        info["n_cells"] = final
        info["layer_passes"] = passes
        found = _fix_patch_types(dst / "constant" / "polyMesh" / "boundary", types)

    info.update({"geometry": geometry, "patches": found, "bl_first": bl_first,
                 "bl_layers": BL_LAYERS if bl_first else 0, "bl_ratio": BL_RATIO,
                 "grading": ("wall distance field, ratio "
                             f"{PITZ_WALL_RATIO} over {PITZ_WALL_DIST} m"
                             if geometry == "pitzDaily" else "uniform")})
    write_provenance(dst, derive(template, "remesh_gmsh",
                                 {"target_cells": target, "h": info["h"],
                                  "bl_first": bl_first, "bl_layers": BL_LAYERS if bl_first else 0,
                                  "cell_type": "prism" if geometry == "pitzDaily" else "tet",
                                  "grading": info["grading"]}))
    (dst / "gmsh_mesh.json").write_text(json.dumps(info, indent=2))
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("geometry", choices=sorted(GEOMETRIES))
    ap.add_argument("template_case")
    ap.add_argument("dst_case")
    ap.add_argument("--target-cells", type=int, required=True)
    args = ap.parse_args()
    info = build_case(args.geometry, Path(args.template_case), Path(args.dst_case),
                      args.target_cells)
    print(json.dumps({k: info[k] for k in ("geometry", "target", "n_cells", "h")}))


if __name__ == "__main__":
    main()
