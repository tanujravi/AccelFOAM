"""
jitter_mesh.py

Randomly perturbs the INTERIOR points of an OpenFOAM polyMesh, leaving all
boundary points fixed, to generate badly-conditioned mesh variants with the
domain geometry exactly preserved.

Why this exists (see distortion.md):
  - The grading axis varies aspect/expansion ratio but a graded hex mesh is
    still ORTHOGONAL. Jitter is the only axis that reaches non-orthogonality
    and skewness, which are arguably what hurt GAMG most.
  - No stock OpenFOAM utility does this: transformPoints applies a *uniform*
    transform with no per-point random displacement and no freeze mask. So
    this rewrites constant/polyMesh/points directly.

Design decisions:
  - Boundary points are identified from constant/polyMesh/faces +
    boundary (all points belonging to any boundary face) and are NEVER
    moved -- moving them would change the geometry, which is the whole
    thing we are trying not to do (and is why transformPoints -scale was
    rejected; see distortion.md).
  - 2D CAVEAT: on a 2D case every point lies on the `empty` front/back
    patches, so freezing all boundary points makes jitter a no-op. For such
    cases the out-of-plane component is frozen but IN-PLANE movement of
    those points is allowed. The empty-patch normal direction is detected
    automatically.
  - Two magnitude scalings, selectable, to be compared empirically:
      "domain" : eps * (Lx, Ly, Lz) * U[-1,1]^3   (uniform across the mesh)
      "local"  : eps * h_i * U[-1,1]^3            (h_i = local cell size)
    "local" exists because a single global eps can be harmless in a coarse
    region and destroy cells in a fine one -- cell sizes in a graded mesh
    vary by large factors.
  - Seeded and reproducible: the same (seed, eps, mode) regenerates the
    same mesh exactly. Record the seed in the dataset row.

This script only reads/writes mesh point files. It does NOT run blockMesh,
checkMesh, or any solver -- but it requires a mesh to already exist.
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import numpy as np

from case_provenance import derive, write_provenance


# --------------------------------------------------------------------------
# polyMesh readers / writers
# --------------------------------------------------------------------------

def _find_list_body(text: str) -> tuple[int, int, int]:
    """Locate a FoamFile list body: '<count>\n(\n ... \n)'.
    Returns (count, body_start_index, body_end_index)."""
    m = re.search(r"\n(\d+)\s*\n\(", text)
    if not m:
        raise ValueError("could not locate a '<count>\\n(' list header")
    count = int(m.group(1))
    start = m.end()
    end = text.index("\n)", start)
    return count, start, end


def read_points(points_path: Path) -> tuple[np.ndarray, str, str]:
    """Read constant/polyMesh/points -> (N,3) array, plus the file's
    header and trailer text so it can be rewritten byte-faithfully."""
    text = points_path.read_text(errors="ignore")
    count, start, end = _find_list_body(text)
    body = text[start:end]
    coords = np.array(
        re.findall(r"\(\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\)", body),
        dtype=np.float64,
    )
    if coords.shape[0] != count:
        raise ValueError(
            f"{points_path}: header says {count} points, parsed {coords.shape[0]}"
        )
    return coords, text[:start], text[end:]


def write_points(points_path: Path, coords: np.ndarray, header: str, trailer: str) -> None:
    lines = "\n".join(f"({c[0]:.12g} {c[1]:.12g} {c[2]:.12g})" for c in coords)
    points_path.write_text(header + "\n" + lines + trailer)


def read_faces(faces_path: Path) -> list[np.ndarray]:
    """Read constant/polyMesh/faces -> list of point-index arrays.
    Handles the common ASCII form 'n(p0 p1 ... pn-1)'."""
    text = faces_path.read_text(errors="ignore")
    count, start, end = _find_list_body(text)
    body = text[start:end]
    faces = [
        np.array(m.group(2).split(), dtype=np.int64)
        for m in re.finditer(r"(\d+)\s*\(([\d\s]+?)\)", body)
    ]
    if len(faces) != count:
        raise ValueError(
            f"{faces_path}: header says {count} faces, parsed {len(faces)}"
        )
    return faces


def read_boundary(boundary_path: Path) -> list[dict]:
    """Read constant/polyMesh/boundary -> list of patch dicts with
    name / type / nFaces / startFace."""
    text = boundary_path.read_text(errors="ignore")
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    body_m = re.search(r"\(\s*(.*)\s*\)\s*$", text, re.S)
    if not body_m:
        raise ValueError(f"{boundary_path}: could not find patch list")
    patches = []
    for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", body_m.group(1)):
        name, block = m.group(1), m.group(2)
        t = re.search(r"type\s+(\w+)\s*;", block)
        nf = re.search(r"nFaces\s+(\d+)\s*;", block)
        sf = re.search(r"startFace\s+(\d+)\s*;", block)
        if not (t and nf and sf):
            continue
        patches.append(
            {
                "name": name,
                "type": t.group(1),
                "nFaces": int(nf.group(1)),
                "startFace": int(sf.group(1)),
            }
        )
    return patches


# --------------------------------------------------------------------------
# core jitter logic
# --------------------------------------------------------------------------

def classify_points(
    coords: np.ndarray, faces: list[np.ndarray], patches: list[dict]
) -> tuple[np.ndarray, np.ndarray | None]:
    """Determine which points may move.

    Returns
    -------
    movable : bool array (N,)
        True where the point is NOT on any boundary face.
    empty_normal_axis : int | None
        For a 2D case (an `empty` patch present), the axis index (0/1/2)
        normal to the 2D plane -- points on `empty` patches may move
        in-plane but must not move along this axis. None for a 3D case.
    """
    n_points = coords.shape[0]
    on_boundary = np.zeros(n_points, dtype=bool)
    on_empty_only = np.zeros(n_points, dtype=bool)

    empty_axis = None
    for patch in patches:
        sl = slice(patch["startFace"], patch["startFace"] + patch["nFaces"])
        patch_faces = faces[sl]
        if not patch_faces:
            continue
        idx = np.unique(np.concatenate(patch_faces))
        if patch["type"] == "empty":
            on_empty_only[idx] = True
            # infer the out-of-plane axis: the coordinate with (near) zero
            # extent across this patch's own points is NOT it; the axis
            # along which the two empty patches are separated IS. Use the
            # axis of smallest overall domain extent as a robust proxy.
            if empty_axis is None:
                extents = coords.max(axis=0) - coords.min(axis=0)
                empty_axis = int(np.argmin(extents))
        else:
            on_boundary[idx] = True

    # A point on a real (non-empty) boundary is fully frozen. A point that
    # is ONLY on empty patches (i.e. every 2D point) may move in-plane.
    movable = ~on_boundary
    return movable, empty_axis


def local_cell_size(coords: np.ndarray, faces: list[np.ndarray]) -> np.ndarray:
    """Cheap per-point length scale: the mean edge length of the faces
    touching each point. Used for mode="local". Not exact cell volume, but
    a robust, cheap proxy that tracks local refinement."""
    n_points = coords.shape[0]
    acc = np.zeros(n_points, dtype=np.float64)
    cnt = np.zeros(n_points, dtype=np.int64)
    for f in faces:
        pts = coords[f]
        # edge lengths around the face polygon
        d = np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1)
        mean_edge = float(d.mean())
        acc[f] += mean_edge
        cnt[f] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
    return h


def near_wall_points(n_points: int, faces: list[np.ndarray], patches: list[dict],
                     hops: int) -> np.ndarray:
    """Points within `hops` mesh-edge hops of any `wall` patch point."""
    near = np.zeros(n_points, dtype=bool)
    for patch in patches:
        if patch["type"] == "wall":
            sl = faces[patch["startFace"]: patch["startFace"] + patch["nFaces"]]
            if sl:
                near[np.unique(np.concatenate(sl))] = True
    a = np.concatenate(faces)
    b = np.concatenate([np.roll(f, -1) for f in faces])
    for _ in range(hops):
        hit = near[a] | near[b]
        grown = near.copy()
        grown[a[hit]] = True
        grown[b[hit]] = True
        near = grown
    return near


def min_edge_length(coords: np.ndarray, faces: list[np.ndarray],
                    empty_axis: int | None) -> np.ndarray:
    """Per-point length scale for mode="minedge": the SHORTEST mesh edge
    touching the point.

    Why not the mean ("local"): what inverts a cell is displacement relative
    to its THIN dimension. On high-aspect-ratio cells (graded near-wall hexes,
    sliver-prone tets) the mean edge is several times the thin one, so
    "local" at eps 0.1 already produced inverted face pyramids on the graded
    pitzDaily and the tet squareBend while leaving other meshes barely
    touched -- one eps, very different damage. Scaling by the shortest edge
    makes eps mean the same thing on every mesh.

    In 2D (empty_axis set) the out-of-plane edges are ignored -- points only
    move in-plane, so the extrusion thickness is not a constraint -- and the
    in-plane edge length is used.
    """
    h = np.full(coords.shape[0], np.inf)
    for f in faces:
        a, b = f, np.roll(f, -1)
        e = coords[b] - coords[a]
        if empty_axis is not None:
            e = np.delete(e, empty_axis, axis=1)
        L = np.linalg.norm(e, axis=1)
        keep = L > 0
        np.minimum.at(h, a[keep], L[keep])
        np.minimum.at(h, b[keep], L[keep])
    h[~np.isfinite(h)] = 0.0
    return h


def jitter(
    coords: np.ndarray,
    faces: list[np.ndarray],
    patches: list[dict],
    eps: float,
    mode: str = "local",
    seed: int = 0,
    freeze_wall_layers: int = 0,
) -> tuple[np.ndarray, dict]:
    """Return jittered coordinates plus a stats dict for logging.

    freeze_wall_layers: also freeze every point within this many mesh-edge
    hops of a `wall` patch, so the near-wall cells keep their shape and only
    the core is perturbed. Without it, only points ON the wall are frozen and
    the first interior rows move, distorting exactly the cells the wall
    functions depend on: every jittered mesh of the 2026-10-02 probe then
    stalled or diverged, even at eps 0.1. Real bad meshes typically have a
    clean boundary layer and a messy core, which is what this produces.
    """
    rng = np.random.default_rng(seed)
    movable, empty_axis = classify_points(coords, faces, patches)
    if freeze_wall_layers:
        movable &= ~near_wall_points(coords.shape[0], faces, patches, freeze_wall_layers)

    extents = coords.max(axis=0) - coords.min(axis=0)

    if mode == "domain":
        scale_vec = eps * extents                       # (3,)
        disp = rng.uniform(-1.0, 1.0, size=coords.shape) * scale_vec
    elif mode == "local":
        h = local_cell_size(coords, faces)              # (N,)
        disp = rng.uniform(-1.0, 1.0, size=coords.shape) * (eps * h[:, None])
    elif mode == "minedge":
        h = min_edge_length(coords, faces, empty_axis)  # (N,)
        disp = rng.uniform(-1.0, 1.0, size=coords.shape) * (eps * h[:, None])
    else:
        raise ValueError(f"unknown mode {mode!r}; expected 'domain', 'local' or 'minedge'")

    # 2D: points on empty patches may move in-plane but not out-of-plane.
    # Without this, freezing every boundary point would make jitter a no-op
    # on a 2D case, since ALL points lie on the empty patches.
    #
    # Every 2D point also has a TWIN on the opposite empty plane (same
    # in-plane position). Twins must move together: independent draws twist
    # each one-cell-thick column, making the side faces non-planar with an
    # out-of-plane area component -- a 3D pathology no real 2D mesh has, not
    # the in-plane non-orthogonality this axis is meant to produce. (The
    # step0 jitter run predates this fix; its 170 deg max non-orthogonality
    # likely includes twist.) So draw ONE displacement per in-plane position
    # and give it to every point at that position.
    if empty_axis is not None:
        inplane = np.delete(coords, empty_axis, axis=1)
        tol = 1e-9 * max(float(extents.max()), 1e-300)
        _, group = np.unique(np.round(inplane / tol).astype(np.int64), axis=0,
                             return_inverse=True)
        group = group.ravel()
        first = np.full(group.max() + 1, -1)
        first[group[::-1]] = np.arange(len(group))[::-1]   # first member of each group
        disp = disp[first[group]]
        # a group moves only if ALL its members may move (a twin of a wall
        # point sits on the wall too, so this is a consistency guard)
        group_movable = np.ones(group.max() + 1, dtype=bool)
        np.logical_and.at(group_movable, group, movable)
        movable = group_movable[group]
        disp[:, empty_axis] = 0.0

    # freeze all non-movable (real boundary) points
    disp[~movable] = 0.0

    new_coords = coords + disp
    moved = int((np.abs(disp).sum(axis=1) > 0).sum())
    stats = {
        "eps": eps,
        "mode": mode,
        "seed": seed,
        "n_points": int(coords.shape[0]),
        "n_movable": int(movable.sum()),
        "n_moved": moved,
        "empty_axis": empty_axis,
        "domain_extent": extents.tolist(),
        "max_displacement": float(np.abs(disp).max()),
        "mean_displacement": float(np.linalg.norm(disp, axis=1).mean()),
    }
    return new_coords, stats


def jitter_case(
    src_case: str | Path,
    dst_case: str | Path,
    eps: float,
    mode: str = "local",
    seed: int = 0,
    freeze_wall_layers: int = 0,
) -> dict:
    """Copy a case, jitter the copy's interior mesh points in place, and
    return the stats dict. The source case is never modified."""
    src, dst = Path(src_case), Path(dst_case)
    pm = src / "constant" / "polyMesh"
    for f in ("points", "faces", "boundary"):
        if not (pm / f).exists():
            raise FileNotFoundError(
                f"{pm/f} not found -- has this case's mesh been built (blockMesh)?"
            )

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    dpm = dst / "constant" / "polyMesh"
    coords, header, trailer = read_points(dpm / "points")
    faces = read_faces(dpm / "faces")
    patches = read_boundary(dpm / "boundary")

    new_coords, stats = jitter(coords, faces, patches, eps=eps, mode=mode, seed=seed,
                               freeze_wall_layers=freeze_wall_layers)
    write_points(dpm / "points", new_coords, header, trailer)

    stats["src_case"] = str(src)
    stats["dst_case"] = str(dst)
    write_provenance(
        dst, derive(src, "jitter", {"eps": eps, "mode": mode, "seed": seed,
                                    "freeze_wall_layers": freeze_wall_layers})
    )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src_case")
    ap.add_argument("dst_case")
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--mode", choices=["local", "domain", "minedge"], default="local")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    stats = jitter_case(
        args.src_case, args.dst_case, eps=args.eps, mode=args.mode, seed=args.seed
    )
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
