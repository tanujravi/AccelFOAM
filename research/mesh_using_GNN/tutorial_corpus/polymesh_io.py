"""
polymesh_io.py

Minimal reader for an ASCII OpenFOAM polyMesh, plus the geometry the
unstructured remesher (unstruct.py) needs from a structured base mesh:

  read_mesh(case)        points, faces, owner, neighbour, patches
  face_geometry(mesh)    face centres, area vectors
  cell_volumes(mesh)     per-cell volumes (divergence theorem)
  wall_first_height(...) median wall-cell height (V_owner / A_face) on given patches
  outline_2d(mesh)       for a one-cell-thick 2D mesh: the in-plane outline as
                         closed loops of (point, patch) segments, the extrusion
                         axis and the plane coordinates of the empty patches
  boundary_triangles(..) per patch, the boundary faces fan-triangulated (for STL)

A binary mesh is converted to ASCII on a scratch copy by unstruct.py
(foamFormatConvert) before it is read here.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def _strip(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r"FoamFile\s*\{.*?\}", "", text, count=1, flags=re.S)


def _list_body(text: str) -> tuple[int, str]:
    """(count, text inside the outer parentheses) of the first list."""
    m = re.search(r"(\d+)\s*\(", text)
    n, i = int(m.group(1)), m.end()
    depth, j = 1, i
    while depth:
        c = text[j]
        depth += c == "("
        depth -= c == ")"
        j += 1
    return n, text[i:j - 1]


def read_mesh(case: Path) -> dict:
    pm = case / "constant" / "polyMesh"
    n, body = _list_body(_strip((pm / "points").read_text()))
    pts = np.array([float(x) for x in re.findall(r"[-+0-9.eE]+", body)]).reshape(n, 3)
    n, body = _list_body(_strip((pm / "faces").read_text()))
    faces = [[int(v) for v in m.group(2).split()]
             for m in re.finditer(r"(\d+)\s*\(([^()]*)\)", body)]
    assert len(faces) == n, (len(faces), n)
    _, body = _list_body(_strip((pm / "owner").read_text()))
    owner = np.array(body.split(), dtype=np.int64)
    _, body = _list_body(_strip((pm / "neighbour").read_text()))
    neigh = np.array(body.split(), dtype=np.int64)
    btext = _strip((pm / "boundary").read_text())
    patches = []
    for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", btext):
        b = m.group(2)
        get = lambda k: re.search(rf"\b{k}\s+([^;]+);", b)  # noqa: E731
        grp = get("inGroups")
        patches.append({"name": m.group(1), "type": get("type").group(1).strip(),
                        "inGroups": grp.group(1).strip() if grp else None,
                        "nFaces": int(get("nFaces").group(1)),
                        "startFace": int(get("startFace").group(1))})
    return {"points": pts, "faces": faces, "owner": owner, "neighbour": neigh,
            "patches": patches, "n_cells": int(owner.max()) + 1}


def face_geometry(mesh: dict) -> tuple[np.ndarray, np.ndarray]:
    """Face centres and area vectors (fan triangulation about the vertex mean)."""
    pts = mesh["points"]
    C = np.zeros((len(mesh["faces"]), 3))
    S = np.zeros((len(mesh["faces"]), 3))
    by_n: dict[int, list[int]] = defaultdict(list)
    for i, f in enumerate(mesh["faces"]):
        by_n[len(f)].append(i)
    for k, idx in by_n.items():
        F = np.array([mesh["faces"][i] for i in idx])
        P = pts[F]                                    # (m, k, 3)
        c0 = P.mean(axis=1)
        a = P
        b = np.roll(P, -1, axis=1)
        tri_S = 0.5 * np.cross(a - c0[:, None], b - c0[:, None])
        tri_C = (a + b + c0[:, None]) / 3.0
        tri_A = np.linalg.norm(tri_S, axis=2)
        Ssum = tri_S.sum(axis=1)
        Atot = tri_A.sum(axis=1)
        Cf = (tri_C * tri_A[..., None]).sum(axis=1) / np.where(Atot > 0, Atot, 1)[:, None]
        C[idx], S[idx] = Cf, Ssum
    return C, S


def cell_volumes(mesh: dict, C: np.ndarray, S: np.ndarray) -> np.ndarray:
    term = (C * S).sum(axis=1) / 3.0
    V = np.zeros(mesh["n_cells"])
    np.add.at(V, mesh["owner"], term)
    nI = len(mesh["neighbour"])
    np.add.at(V, mesh["neighbour"], -term[:nI])
    return V


def patch_faces(mesh: dict, name: str) -> range:
    p = next(p for p in mesh["patches"] if p["name"] == name)
    return range(p["startFace"], p["startFace"] + p["nFaces"])


def wall_first_height(mesh: dict, patches: list[str], C, S, V) -> float | None:
    hs = []
    for name in patches:
        for f in patch_faces(mesh, name):
            A = np.linalg.norm(S[f])
            if A > 0:
                hs.append(V[mesh["owner"][f]] / A)
    return float(np.median(hs)) if hs else None


def interior_point(mesh: dict, C: np.ndarray) -> list[float]:
    """Centre of the cell with the most faces seen from cell 0's faces:
    simply the mean of cell 0's face centres (cells are convex)."""
    fs = np.where(mesh["owner"] == 0)[0].tolist() + np.where(mesh["neighbour"] == 0)[0].tolist()
    return C[fs].mean(axis=0).tolist()


def outline_2d(mesh: dict, C: np.ndarray, S: np.ndarray) -> dict:
    """Outline of a one-cell-thick 2D mesh (front/back faces on `empty`
    patches): closed loops in the back plane as lists of [x, y, z, patch]
    vertices (the patch is that of the segment starting at the vertex)."""
    empties = [p for p in mesh["patches"] if p["type"] == "empty"]
    if not empties:
        raise ValueError("no empty patch")
    ef = [f for p in empties for f in patch_faces(mesh, p["name"])]
    n = S[ef] / np.linalg.norm(S[ef], axis=1)[:, None]
    axis = int(np.argmax(np.abs(n).mean(axis=0)))
    coord = C[ef, axis]
    lo, hi = coord.min(), coord.max()
    if hi - lo <= 0:
        raise ValueError("empty faces not on two planes")
    back = [f for f, c in zip(ef, coord) if c < (lo + hi) / 2]
    # patch of each side face, by its in-plane edge on the back plane
    face_patch = {}
    for p in mesh["patches"]:
        if p["type"] == "empty":
            continue
        for f in patch_faces(mesh, p["name"]):
            face_patch[f] = p["name"]
    pts = mesh["points"]
    on_back = set(v for f in back for v in mesh["faces"][f])
    edge_patch = {}
    for f, name in face_patch.items():
        vs = [v for v in mesh["faces"][f] if v in on_back]
        if len(vs) == 2:
            edge_patch[frozenset(vs)] = name
    count = defaultdict(int)
    for f in back:
        fv = mesh["faces"][f]
        for i in range(len(fv)):
            count[frozenset((fv[i], fv[(i + 1) % len(fv)]))] += 1
    bnd = [e for e, c in count.items() if c == 1]
    missing = [e for e in bnd if e not in edge_patch]
    if missing:
        raise ValueError(f"{len(missing)} outline edges without a side patch")
    nbr = defaultdict(list)
    for e in bnd:
        a, b = tuple(e)
        nbr[a].append(b)
        nbr[b].append(a)
    if any(len(v) != 2 for v in nbr.values()):
        raise ValueError("outline is not a set of simple loops")
    loops, seen = [], set()
    for start in nbr:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = nbr[cur][0] if nbr[cur][0] != prev else nbr[cur][1]
            if nxt == start:
                break
            loop.append(nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
        loops.append([[*pts[v].tolist(), edge_patch[frozenset((v, loop[(i + 1) % len(loop)]))]]
                      for i, v in enumerate(loop)])
    # simplify: drop a vertex where the outline is straight and the patch continues
    out = []
    for lp in loops:
        keep = []
        m = len(lp)
        for i in range(m):
            p0, p1, p2 = (np.array(lp[(i - 1) % m][:3]), np.array(lp[i][:3]),
                          np.array(lp[(i + 1) % m][:3]))
            d1, d2 = p1 - p0, p2 - p1
            cosang = d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-300)
            if lp[(i - 1) % m][3] == lp[i][3] and cosang > np.cos(np.radians(0.5)):
                continue
            keep.append(lp[i])
        out.append(keep)
    back_patch = [p["name"] for p in empties
                  if np.mean(C[list(patch_faces(mesh, p["name"])), axis]) < (lo + hi) / 2]
    front_patch = [p["name"] for p in empties
                   if np.mean(C[list(patch_faces(mesh, p["name"])), axis]) >= (lo + hi) / 2]
    return {"axis": axis, "lo": float(lo), "hi": float(hi), "loops": out,
            "back_patch": back_patch[0] if back_patch else empties[0]["name"],
            "front_patch": front_patch[0] if front_patch else empties[0]["name"]}


def boundary_triangles(mesh: dict, name: str) -> np.ndarray:
    """(n, 3, 3) triangles of a patch, faces fan-triangulated."""
    pts = mesh["points"]
    tris = []
    for f in patch_faces(mesh, name):
        fv = mesh["faces"][f]
        for i in range(1, len(fv) - 1):
            tris.append([pts[fv[0]], pts[fv[i]], pts[fv[i + 1]]])
    return np.array(tris)


def write_stl(path: Path, name: str, tris: np.ndarray) -> None:
    with open(path, "w") as f:
        f.write(f"solid {name}\n")
        for t in tris:
            nrm = np.cross(t[1] - t[0], t[2] - t[0])
            nn = np.linalg.norm(nrm)
            nrm = nrm / nn if nn > 0 else nrm
            f.write(f" facet normal {nrm[0]:.9g} {nrm[1]:.9g} {nrm[2]:.9g}\n  outer loop\n")
            for v in t:
                f.write(f"   vertex {v[0]:.12g} {v[1]:.12g} {v[2]:.12g}\n")
            f.write("  endloop\n endfacet\n")
        f.write(f"endsolid {name}\n")


def read_mesh_any(case: Path, scratch: Path) -> dict:
    """read_mesh, converting a binary mesh to ASCII on a scratch copy first
    (foamFormatConvert -constant with writeFormat ascii)."""
    import shutil
    import subprocess
    try:
        return read_mesh(case)
    except (UnicodeDecodeError, AttributeError, ValueError):
        pass
    shutil.rmtree(scratch, ignore_errors=True)
    (scratch / "constant").mkdir(parents=True)
    shutil.copytree(case / "constant" / "polyMesh", scratch / "constant" / "polyMesh")
    shutil.copytree(case / "system", scratch / "system")
    cd = scratch / "system" / "controlDict"
    t = re.sub(r"^\s*writeFormat\s+\w+\s*;", "writeFormat ascii;", cd.read_text(errors="ignore"),
               flags=re.M)
    t = re.sub(r"^\s*writeCompression\s+\w+\s*;", "writeCompression off;", t, flags=re.M)
    cd.write_text(t)
    r = subprocess.run(["foamFormatConvert", "-constant", "-noFunctionObjects"], cwd=scratch,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("foamFormatConvert failed: " + r.stdout[-500:])
    try:
        return read_mesh(scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
