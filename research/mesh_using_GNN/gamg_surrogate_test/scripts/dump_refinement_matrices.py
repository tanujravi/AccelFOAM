"""
dump_refinement_matrices.py

Produces t0 pressure-matrix dumps (solver/simpleFoamDump -dumpPMatrix) for the
refinement-study meshes, so embedding_refinement.py can ask whether mesh
refinement moves the GNN embedding itself.

Why new dumps are needed: the existing scale_pitzDaily_f*/pMatrixDump dirs
are stale copies of the base case (all 12,225 rows, while the meshes have
3,093-110,025 cells). build_case_graph refuses them on the row-count check.

Each mesh is copied (0/, constant/, system/, provenance) into
../data/embed_refine/<mesh>/ and dumped there. refinement_study/data is never
written to. simpleFoamDump stops after the first pEqn assembly, so a run is
seconds, not a solve.

Default is a dry run that prints the commands. Pass --run to execute.

CLI
---
    python dump_refinement_matrices.py            # dry run
    python dump_refinement_matrices.py --run      # copy + dump, cores 0-3
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "refinement_study" / "data"
OUT = HERE.parent / "data" / "embed_refine"
FOAM_BASHRC = "/usr/lib/openfoam/openfoam2406/etc/bashrc"

MESHES = [
    "pitzDaily_struct_L0", "pitzDaily_struct_L1", "pitzDaily_struct_L2",
    "pitzDaily_unstruct_L1", "pitzDaily_unstruct_L2",
    "squareBend_struct_L0", "squareBend_struct_L1", "squareBend_struct_L2",
    "squareBend_unstruct_L1",
    # interior-point jitter variants of the L1 meshes
    "pitzDaily_struct_L1_j0.1s1", "pitzDaily_struct_L1_j0.2s1", "pitzDaily_struct_L1_j0.2s2",
    "pitzDaily_unstruct_L1_j0.1s1", "pitzDaily_unstruct_L1_j0.2s1", "pitzDaily_unstruct_L1_j0.2s2",
    "squareBend_struct_L1_j0.1s1", "squareBend_struct_L1_j0.2s1", "squareBend_struct_L1_j0.2s2",
    "squareBend_unstruct_L1_j0.05s1", "squareBend_unstruct_L1_j0.05s2",
]
COPY = ["0", "constant", "system", "accelfoam_provenance.json"]


def n_cells_header(case: Path) -> int:
    text = (case / "constant" / "polyMesh" / "owner").read_text(errors="replace")[:4000]
    m = re.search(r"nCells:\s*(\d+)", text)
    if not m:
        raise ValueError(f"{case}: no nCells in owner header")
    return int(m.group(1))


def n_rows_dump(case: Path) -> int:
    for line in (case / "pMatrixDump" / "summary.txt").read_text().splitlines():
        if line.startswith("nRows"):
            return int(line.split()[1])
    raise ValueError(f"{case}: no nRows in pMatrixDump/summary.txt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true", help="execute (default: dry run)")
    ap.add_argument("--cores", default="0-3")
    ap.add_argument("--meshes", nargs="*", default=MESHES)
    args = ap.parse_args()

    for mesh in args.meshes:
        src, dst = SRC / mesh, OUT / mesh
        cmd = (f"source {FOAM_BASHRC} >/dev/null 2>&1 && "
               f"taskset -c {args.cores} simpleFoamDump -dumpPMatrix > log.dumpPMatrix 2>&1")
        if not args.run:
            print(f"[dry] copy {src} -> {dst}  ({n_cells_header(src)} cells)")
            print(f"[dry]   (cd {dst} && {cmd})")
            continue

        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for name in COPY:
            s = src / name
            (shutil.copytree if s.is_dir() else shutil.copy2)(s, dst / name)

        proc = subprocess.run(["bash", "-c", cmd], cwd=dst)
        # simpleFoamDump aborts on purpose after dumping, so the return code
        # is not the success signal -- the dump file and its row count are.
        if not (dst / "pMatrixDump" / "summary.txt").exists():
            raise RuntimeError(f"{mesh}: no dump written (rc={proc.returncode}); see {dst}/log.dumpPMatrix")
        rows, cells = n_rows_dump(dst), n_cells_header(dst)
        if rows != cells:
            raise RuntimeError(f"{mesh}: dump has {rows} rows, mesh has {cells} cells")
        print(f"{mesh}: ok, {rows} rows (rc={proc.returncode})")


if __name__ == "__main__":
    main()
