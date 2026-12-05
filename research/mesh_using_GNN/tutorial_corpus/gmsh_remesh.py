#!/usr/bin/env python3
"""
gmsh_remesh.py

Runs under the SYSTEM python3 (the gmsh API lives there, not in the project
venv). Called by unstruct.py with a JSON spec; writes a gmsh 2.2 .msh with
one physical group per OpenFOAM patch and prints a JSON summary.

    python3 gmsh_remesh.py spec.json

2D spec (one-cell-thick case):
  {"mode": "2d", "out": ..., "h": ..., "loops": [[[x,y,z,patch], ...], ...],
   "axis": 0|1|2, "lo": .., "hi": .., "back_patch": .., "front_patch": ..,
   "wall_patches": [...], "bl": {"first": .., "ratio": .., "n": ..} | null}
  Triangles (quads in the wall layer), extruded one cell -> prisms/hexes.
3D spec:
  {"mode": "3d", "out": ..., "h": ..., "stl": [{"name": .., "path": ..}, ...]}
  The boundary is re-parametrised (classifySurfaces + createGeometry),
  re-meshed at size h and filled with tetrahedra. Every new surface gets the
  patch of the original triangles nearest to it (majority vote). Prism layers
  are added afterwards by snappyHexMesh (unstruct.py), not here.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter

import gmsh
import numpy as np


def bl_thickness(first, n, ratio):
    return first * (ratio ** n - 1) / (ratio - 1)


def mesh_2d(spec: dict) -> dict:
    geo = gmsh.model.geo
    h, ax = spec["h"], spec["axis"]
    curve_patch, loops = {}, []
    for lp in spec["loops"]:
        pts = []
        for v in lp:
            x = list(v[:3])
            x[ax] = spec["lo"]
            pts.append(geo.addPoint(*x, h))
        lines = []
        for i in range(len(pts)):
            c = geo.addLine(pts[i], pts[(i + 1) % len(pts)])
            curve_patch[c] = lp[i][3]
            lines.append(c)
        loops.append(geo.addCurveLoop(lines))
    # outer loop first: the one with the largest |area|
    def area(lp):
        u, w = [i for i in range(3) if i != ax]
        xs = np.array([[v[u], v[w]] for v in lp])
        return abs(0.5 * np.sum(xs[:, 0] * np.roll(xs[:, 1], -1) - np.roll(xs[:, 0], -1) * xs[:, 1]))
    order = sorted(range(len(loops)), key=lambda i: -area(spec["loops"][i]))
    surf = geo.addPlaneSurface([loops[i] for i in order])
    d = [0.0, 0.0, 0.0]
    d[ax] = spec["hi"] - spec["lo"]
    geo.synchronize()
    bnd = [abs(t) for _, t in gmsh.model.getBoundary([(2, surf)], oriented=False)]
    ext = geo.extrude([(2, surf)], *d, numElements=[1], recombine=True)
    geo.synchronize()
    top = ext[0][1]
    vol = ext[1][1]
    sides = [t for dim, t in ext[2:] if dim == 2]
    groups: dict[str, list[int]] = {}
    for c, s in zip(bnd, sides):
        groups.setdefault(curve_patch[c], []).append(s)
    groups.setdefault(spec["back_patch"], []).append(surf)
    groups.setdefault(spec["front_patch"], []).append(top)
    for name, tags in groups.items():
        gmsh.model.addPhysicalGroup(2, tags, name=name)
    gmsh.model.addPhysicalGroup(3, [vol], name="internal")
    bl = spec.get("bl")
    if bl and spec["wall_patches"]:
        walls = [c for c, p in curve_patch.items() if p in spec["wall_patches"]]
        f = gmsh.model.mesh.field.add("BoundaryLayer")
        gmsh.model.mesh.field.setNumbers(f, "CurvesList", walls)
        gmsh.model.mesh.field.setNumber(f, "Size", bl["first"])
        gmsh.model.mesh.field.setNumber(f, "Ratio", bl["ratio"])
        gmsh.model.mesh.field.setNumber(f, "Thickness", bl_thickness(bl["first"], bl["n"], bl["ratio"]))
        gmsh.model.mesh.field.setNumber(f, "Quads", 1)
        gmsh.model.mesh.field.setAsBoundaryLayer(f)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.model.mesh.generate(3)
    return {"group_surfaces": {k: len(v) for k, v in groups.items()}}


def mesh_3d(spec: dict) -> dict:
    h = spec["h"]
    ref_c, ref_p = [], []
    for k, s in enumerate(spec["stl"]):
        gmsh.merge(s["path"])
        tris = np.array([[float(x) for x in l.split()[1:4]] for l in open(s["path"])
                         if l.strip().startswith("vertex")]).reshape(-1, 3, 3)
        ref_c.append(tris.mean(axis=1))
        ref_p += [s["name"]] * len(tris)
    ref_c = np.vstack(ref_c)
    gmsh.model.mesh.removeDuplicateNodes()
    gmsh.model.mesh.classifySurfaces(math.radians(spec.get("angle", 40)), True, True, math.pi)
    gmsh.model.mesh.createGeometry()
    surfs = [t for _, t in gmsh.model.getEntities(2)]
    loop = gmsh.model.geo.addSurfaceLoop(surfs)
    vol = gmsh.model.geo.addVolume([loop])
    gmsh.model.geo.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.2 * h)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)        # Delaunay
    gmsh.model.mesh.generate(2)
    from scipy.spatial import cKDTree
    tree = cKDTree(ref_c)
    groups: dict[str, list[int]] = {}
    purity = {}
    for s in surfs:
        _, _, nodes = gmsh.model.mesh.getElements(2, s)
        tags = nodes[0].reshape(-1, 3)
        coords = {}
        ntags, xyz, _ = gmsh.model.mesh.getNodes(2, s, includeBoundary=True)
        xyz = xyz.reshape(-1, 3)
        for t, x in zip(ntags, xyz):
            coords[int(t)] = x
        cent = np.array([np.mean([coords[int(n)] for n in tri], axis=0) for tri in tags])
        _, idx = tree.query(cent)
        votes = Counter(ref_p[i] for i in idx)
        name, cnt = votes.most_common(1)[0]
        purity[s] = cnt / max(1, len(idx))
        groups.setdefault(name, []).append(s)
    for name, tags in groups.items():
        gmsh.model.addPhysicalGroup(2, tags, name=name)
    gmsh.model.addPhysicalGroup(3, [vol], name="internal")
    gmsh.model.mesh.generate(3)
    return {"group_surfaces": {k: len(v) for k, v in groups.items()},
            "min_patch_purity": min(purity.values()) if purity else None}


def main() -> None:
    spec = json.load(open(sys.argv[1]))
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 1)     # reproducible meshes
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.model.add("m")
    try:
        info = mesh_2d(spec) if spec["mode"] == "2d" else mesh_3d(spec)
        types, tags, _ = gmsh.model.mesh.getElements(3)
        info["n_volume_elements"] = int(sum(len(t) for t in tags))
        gmsh.write(spec["out"])
        info["ok"] = True
    except Exception as e:  # noqa: BLE001
        info = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        gmsh.finalize()
    print(json.dumps(info))


if __name__ == "__main__":
    main()
