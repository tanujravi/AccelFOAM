"""
prepare_refinement_study.py

Builds the 12 meshes of the refinement study
(research/mesh_using_GNN/refinement_study/README.md):

    {pitzDaily, squareBend} x {struct, unstruct} x {L0, L1, L2}

  struct    blockMesh, divisions scaled by refine_mesh.py
            pitzDaily  factors 0.5 / 1 / 2     (~3k / 12k / 49k cells)
            squareBend factors 0.5 / 0.75 / 1  (14k / 47k / 112k cells)
  unstruct  gmsh_mesh.py (prisms in 2D, tets in 3D), cell count matched
            to the struct mesh of the same level

Every case of one geometry is built from ONE template, so 0/, constant/
physics and system/ are byte-identical within a geometry and only the mesh
differs. The templates are the step0 tutorial cases with three
normalizations, applied to both geometries alike:

  - residualControl present (pitzDaily's own tutorial values; squareBend
    ships none and just runs 500 iterations). The study scores total time
    to convergence, because relTol/tolerance are searched -- a fixed
    iteration count would reward loose solves for doing less work.
  - endTime raised so convergence, not endTime, ends every normal run.
  - fields written only at the end (writeInterval = endTime): periodic
    writes would put disk I/O inside the timed cost.

Mesh utilities only (blockMesh, gmshToFoam, checkMesh) -- no solver runs.
Runs under the SYSTEM python (gmsh API); OpenFOAM must be sourced.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

from case_provenance import Provenance, write_provenance
from gmsh_mesh import build_case
import numpy as np

from jitter_mesh import _find_list_body, jitter_case, read_boundary, read_faces, read_points
from refine_mesh import refine_case

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
STUDY = HERE.parents[1] / "refinement_study"

GEOMETRIES = {
    "pitzDaily": {"src": DATA / "step0_pitzDaily" / "case", "factors": [0.5, 1.0, 2.0]},
    "squareBend": {"src": DATA / "step0_squareBend" / "case", "factors": [0.5, 0.75, 1.0]},
}
END_TIME = 5000
# Solver settings per GEOMETRY, applied to every mesh of that geometry (both
# families, all levels, jitter variants), so mesh type is never confounded
# with settings. Found one case at a time on 2026-10-02 (see ~/.claude/CFD.md,
# "A tutorial case that converges on its blockMesh mesh diverges ... on a
# tri/tet remesh"): the tutorial relaxation 0.9 diverges or stalls on the
# prism-layer unstructured meshes; 0.7 converges; the 3D tets additionally
# need one non-orthogonal corrector.
CASE_SETTINGS = {
    "pitzDaily": {"relaxation": 0.7, "nNonOrthogonalCorrectors": 0},
    "squareBend": {"relaxation": 0.7, "nNonOrthogonalCorrectors": 1},
}
RESIDUAL_CONTROL = """
    residualControl
    {
        p               1e-2;
        U               1e-3;
        "(k|epsilon|omega|f|v2)" 1e-3;
    }
"""
# Test 2 (jitter): variants of the L1 meshes, interior points perturbed by
# jitter_mesh mode "minedge" (eps x the SHORTEST edge at each point). Mode
# "local" (eps x mean edge) was tried first and inverted cells on the graded
# pitzDaily and the tet squareBend at eps 0.1 while barely touching the
# other two meshes -- see jitter_mesh.min_edge_length. (eps, seed); the
# seed-2 copy at 0.2 is a replicate that separates "the magnitude matters"
# from "this particular random draw matters".
JITTER_VARIANTS = [(0.1, 1), (0.2, 1), (0.2, 2)]
JITTER_LEVEL = 1
JITTER_MODE = "minedge"
# keep the near-wall cells intact (see jitter_mesh.jitter); 3 = the number
# of prism layers on the gmsh meshes, so their layers stay untouched too
JITTER_FREEZE_WALL_LAYERS = 3

_SKIP = re.compile(r"^(\d+(\.\d+)?|processor\d+|postProcessing|pMatrixDump|log\..*)$")


def make_template(name: str, src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for child in src.iterdir():
        if child.name != "0" and _SKIP.match(child.name):
            continue
        (shutil.copytree if child.is_dir() else shutil.copy2)(child, dst / child.name)
    if not (dst / "0").exists() and (dst / "0.orig").exists():
        shutil.copytree(dst / "0.orig", dst / "0")

    cd = dst / "system" / "controlDict"
    t = cd.read_text()
    t = re.sub(r"^endTime\s+[^;]+;", f"endTime         {END_TIME};", t, flags=re.M)
    t = re.sub(r"^writeControl\s+[^;]+;", "writeControl    timeStep;", t, flags=re.M)
    t = re.sub(r"^writeInterval\s+[^;]+;", f"writeInterval   {END_TIME};", t, flags=re.M)
    cd.write_text(t)

    fv = dst / "system" / "fvSolution"
    t = fv.read_text()
    if "residualControl" not in t:
        m = re.search(r"\nSIMPLE\s*\n\{", t)
        if not m:
            raise ValueError(f"{fv}: no SIMPLE block to add residualControl to")
        t = t[:m.end()] + RESIDUAL_CONTROL + t[m.end():]
        fv.write_text(t)

    cfg = CASE_SETTINGS[name]
    t = fv.read_text()
    t = re.sub(r"(relaxationFactors\s*\{.*?\n\})",
               lambda m: re.sub(r"(\s)0\.9\s*;", rf"\g<1>{cfg['relaxation']};", m.group(1)),
               t, flags=re.S)
    m = re.search(r"\nSIMPLE\s*\n\{.*?\n\}", t, re.S)
    block = re.sub(r"nNonOrthogonalCorrectors\s+\d+;",
                   f"nNonOrthogonalCorrectors {cfg['nNonOrthogonalCorrectors']};", m.group(0))
    t = t[:m.start()] + block + t[m.end():]
    fv.write_text(t)

    write_provenance(dst, Provenance(base_case=name, axis="none", param=None,
                                     parent=str(src)))


def run(cmd: list[str], cwd: Path, log: str) -> None:
    with open(cwd / log, "w") as fh:
        subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, check=True)


def n_cells(case: Path) -> int:
    head = (case / "constant" / "polyMesh" / "owner").read_text(errors="ignore")[:2000]
    return int(re.search(r"nCells:(\d+)", head).group(1))


def _read_labels(path: Path) -> np.ndarray:
    text = path.read_text(errors="ignore")
    count, start, end = _find_list_body(text)
    labels = np.array(text[start:end].split(), dtype=np.int64)
    if len(labels) != count:
        raise ValueError(f"{path}: header says {count}, parsed {len(labels)}")
    return labels


def wall_cell_height(case: Path) -> float:
    """Median wall-normal height of the cells touching wall patches.

    Cell centre = mean of the cell's face centres (exact for the hex cells of
    the structured meshes this is measured on); height = 2 x the distance
    from that centre to the wall face's plane. This is what the gmsh prism
    layers' FIRST layer is matched to, so both mesh families present the same
    near-wall cell to the wall functions.
    """
    pm = case / "constant" / "polyMesh"
    pts = read_points(pm / "points")[0]
    faces = read_faces(pm / "faces")
    owner, neigh = _read_labels(pm / "owner"), _read_labels(pm / "neighbour")
    fc = np.array([pts[f].mean(axis=0) for f in faces])
    n_cells = int(max(owner.max(), neigh.max())) + 1
    acc, cnt = np.zeros((n_cells, 3)), np.zeros(n_cells)
    np.add.at(acc, owner, fc)
    np.add.at(cnt, owner, 1)
    np.add.at(acc, neigh, fc[: len(neigh)])
    np.add.at(cnt, neigh, 1)
    cc = acc / cnt[:, None]
    heights = []
    for patch in read_boundary(pm / "boundary"):
        if patch["type"] != "wall":
            continue
        for fi in range(patch["startFace"], patch["startFace"] + patch["nFaces"]):
            p = pts[faces[fi]]
            nrm = np.cross(p[1] - p[0], p[2] - p[0])
            nrm /= np.linalg.norm(nrm)
            heights.append(2 * abs(np.dot(cc[owner[fi]] - fc[fi], nrm)))
    return float(np.median(heights))


def checkmesh_summary(case: Path) -> dict:
    run(["checkMesh"], case, "log.checkMesh")
    t = (case / "log.checkMesh").read_text()

    def num(pat):
        m = re.search(pat, t, re.M)
        return float(m.group(1)) if m else None

    types = {k: int(v) for k, v in re.findall(
        r"^\s+(hexahedra|prisms|wedges|pyramids|tet wedges|tetrahedra|polyhedra):\s+(\d+)",
        t, re.M)}
    return {
        "cells": num(r"^\s+cells:\s+(\d+)"),
        "cell_types": {k: v for k, v in types.items() if v},
        "max_aspect_ratio": num(r"Max aspect ratio = ([\d.eE+-]+)"),
        "non_ortho_max": num(r"non-orthogonality Max: ([\d.eE+-]+)"),
        "non_ortho_avg": num(r"non-orthogonality Max: [\d.eE+-]+ average: ([\d.eE+-]+)"),
        "max_skewness": num(r"Max skewness = ([\d.eE+-]+)"),
        "mesh_ok": "Mesh OK." in t,
    }


def _inverted_pyramids(case: Path) -> int:
    m = re.search(r"face pyramids: (\d+) faces", (case / "log.checkMesh").read_text())
    return int(m.group(1)) if m else 0


def build_jitter_level(base: Path, requested: float, seeds: list[int],
                       manifest: dict) -> list[str]:
    """Build the jitter variants of `base` for one requested eps.

    Rule (fixed in advance, so no eps is hand-picked): use the LARGEST eps
    <= requested, in steps of 0.05, at which EVERY seed gives a mesh with
    no inverted face pyramids. Inverted cells are the hard floor in
    distortion.md -- not a valid discretization -- while a checkMesh
    "failure" otherwise is not a gate. All seeds of a level share one eps,
    so the seed replicate stays a pure same-magnitude comparison. Variants
    are named by the eps actually used; the requested one is recorded.
    """
    eps = requested
    while eps > 1e-9:
        names, ok = [], True
        for seed in seeds:
            dst = STUDY / "data" / f"{base.name}_j{eps:g}s{seed}"
            stats = jitter_case(base, dst, eps=eps, mode=JITTER_MODE, seed=seed,
                                freeze_wall_layers=JITTER_FREEZE_WALL_LAYERS)
            for stale in dst.glob("log.*"):
                stale.unlink()
            m = checkmesh_summary(dst)
            inv = _inverted_pyramids(dst)
            manifest[dst.name] = {
                "geometry": base.name.split("_")[0], "family": base.name.split("_")[1],
                "level": JITTER_LEVEL, "inverted_pyramids": inv, "checkMesh": m,
                "jitter": {"eps": eps, "requested_eps": requested, "seed": seed,
                           "mode": JITTER_MODE, "n_moved": stats["n_moved"],
                           "freeze_wall_layers": JITTER_FREEZE_WALL_LAYERS,
                           "max_displacement": stats["max_displacement"]}}
            names.append(dst.name)
            ok = ok and inv == 0
        if ok:
            return names
        print(f"{base.name}: eps {eps:g} inverts cells, stepping down", flush=True)
        for n in names:
            shutil.rmtree(STUDY / "data" / n)
            manifest.pop(n)
        eps = round(eps - 0.05, 10)
    raise RuntimeError(f"{base.name}: no valid jitter eps <= {requested}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--geometry", choices=sorted(GEOMETRIES), action="append",
                    help="default: both")
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--families", nargs="+", default=["struct", "unstruct"])
    ap.add_argument("--jitter", action="store_true",
                    help="build ONLY the Test 2 jitter variants of the existing L1 meshes")
    args = ap.parse_args()

    manifest_path = STUDY / "data" / "meshes.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    if args.jitter:
        for geom in args.geometry or sorted(GEOMETRIES):
            for fam in args.families:
                base = STUDY / "data" / f"{geom}_{fam}_L{JITTER_LEVEL}"
                for requested in sorted({e for e, _ in JITTER_VARIANTS}):
                    seeds = [s for e, s in JITTER_VARIANTS if e == requested]
                    built = build_jitter_level(base, requested, seeds, manifest)
                    manifest_path.write_text(json.dumps(manifest, indent=2))
                    for name in built:
                        m, j = manifest[name]["checkMesh"], manifest[name]["jitter"]
                        print(f"{name}: requested eps {j['requested_eps']}, "
                              f"nonOrtho max {m['non_ortho_max']} avg {m['non_ortho_avg']}, "
                              f"skew {m['max_skewness']}, ok={m['mesh_ok']}", flush=True)
        return

    for geom in args.geometry or sorted(GEOMETRIES):
        spec = GEOMETRIES[geom]
        template = STUDY / "templates" / geom
        make_template(geom, spec["src"], template)
        for lvl in args.levels:
            factor = spec["factors"][lvl]
            struct = STUDY / "data" / f"{geom}_struct_L{lvl}"
            if "struct" in args.families or not struct.exists():
                refine_case(template, struct, factor)
                run(["blockMesh"], struct, "log.blockMesh")
                manifest[struct.name] = {
                    "geometry": geom, "family": "struct", "level": lvl,
                    "factor": factor, "checkMesh": checkmesh_summary(struct)}
            if "unstruct" in args.families:
                target = n_cells(struct)
                h_wall = wall_cell_height(struct)
                case = STUDY / "data" / f"{geom}_unstruct_L{lvl}"
                info = build_case(geom, template, case, target, bl_first=h_wall)
                manifest[case.name] = {
                    "geometry": geom, "family": "unstruct", "level": lvl,
                    "target_cells": target, "gmsh_h": info["h"],
                    "bl_first": h_wall, "bl_layers": info.get("bl_layers"),
                    "snappy_layers": info.get("layers"),
                    "checkMesh": checkmesh_summary(case)}
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(manifest, indent=2))
            for fam in args.families:
                m = manifest[f"{geom}_{fam}_L{lvl}"]["checkMesh"]
                print(f"{geom}_{fam}_L{lvl}: {int(m['cells'])} cells {m['cell_types']} "
                      f"AR {m['max_aspect_ratio']} nonOrtho {m['non_ortho_max']} "
                      f"ok={m['mesh_ok']}", flush=True)


if __name__ == "__main__":
    main()
