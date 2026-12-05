"""
refine_mesh.py

Generates size-varied mesh variants by scaling the CELL DIVISION COUNTS in a
case's blockMeshDict, leaving the domain geometry, boundary conditions and
physics scalars (Re, L, nu) untouched.

Why this axis exists (see distortion.md and cost_regressor_design.md):

  Per-iteration GAMG cost scales with cell count, and -- more importantly --
  the OPTIMAL CONFIG ITSELF depends on size. `nCellsInCoarsestLevel=500` is
  reasonable on 110k cells and useless on 12k (it barely coarsens at all).
  CLAUDE.md Sec 8 lists "the ranking of settings by cost may not be
  scale-invariant" as the FIRST risk to test, so the corpus must span a size
  range, not just a geometry range.

  Refining WITHIN one case (rather than comparing pitzDaily to squareBend) is
  the cleanest form of this test: geometry, BCs and Reynolds number are held
  exactly fixed, so any change in the optimal config is attributable to size
  alone and nothing else.

What is and is not changed:

  CHANGED:   the (nx ny nz) division counts in each `hex (...)` block entry
  UNCHANGED: `vertices` (geometry), `scale`/`convertToMeters`, all grading
             (`simpleGrading`/`edgeGrading` and any grading variables),
             boundary definitions, and every file outside blockMeshDict

  Note this is the complement of grade_mesh.py, which scales expansion
  ratios and holds cell count fixed. The two axes are deliberately
  orthogonal: grade_mesh.py varies conditioning at constant size, this
  varies size at constant conditioning.

2D vs 3D: a `nz` of 1 marks an extruded-2D direction and is NEVER scaled --
scaling it would turn a 2D case into a 3D one, changing the physics and the
graph degree (4 -> 6, see step0_report.md). Only divisions > 1 are scaled.
Consequence: a 2D case's cell count scales ~quadratically with the factor
(factor 2 -> 4x cells), a 3D case's ~cubically.

This script only rewrites a blockMeshDict. Running blockMesh afterwards to
realize the mesh is a separate, explicit step.
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from case_provenance import derive, write_provenance


def scale_divisions(text: str, factor: float) -> tuple[str, list[tuple]]:
    """Scale the (nx ny nz) division triplet of every `hex (...)` block.

    Returns (new_text, [(old_triplet, new_triplet), ...]).

    A division equal to 1 is treated as an extruded-2D direction and left
    at 1 (see module docstring). Every scaled division is clamped to >= 1.
    """
    changes: list[tuple] = []

    # `hex (v0 v1 ... v7)` optionally followed by a block name, then the
    # division triplet `(nx ny nz)`. The vertex list and any name are
    # captured verbatim and re-emitted untouched.
    pattern = re.compile(
        r"(hex\s*\([\s\d]+\)\s*(?:\w+\s*)?)"     # 1: hex + vertices + optional name
        r"\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)"        # 2,3,4: the divisions
    )

    def repl(m: re.Match) -> str:
        prefix = m.group(1)
        old = tuple(int(m.group(i)) for i in (2, 3, 4))
        new = tuple(
            d if d == 1 else max(1, round(d * factor))
            for d in old
        )
        changes.append((old, new))
        return f"{prefix}({new[0]} {new[1]} {new[2]})"

    return pattern.sub(repl, text), changes


def scale_division_variables(text: str, factor: float) -> tuple[str, list[tuple]]:
    """Variable form of scale_divisions, for dicts like squareBend's

        nxin 20;  ...
        hex (0 1 2 3 10 11 12 13) inlet ($nxin $ny $nz) simpleGrading (1 1 1)

    The divisions are scaled where they are DEFINED (the first `name N;`
    line), not at the use site, so every block sharing a variable stays
    consistent. Only plain integer definitions are touched -- a
    `name #eval{...};` line (squareBend has some inside `#if 0`) is left
    alone. As in scale_divisions, a division equal to 1 stays 1.

    Returns (new_text, [(old_triplet, new_triplet), ...]) per block, with
    variables resolved, so the caller's cell estimate works unchanged.
    """
    block_pat = re.compile(
        r"hex\s*\([\s\d]+\)\s*(?:\w+\s*)?"
        r"\(\s*\$(\w+)\s+\$(\w+)\s+\$(\w+)\s*\)"
    )
    blocks = [m.groups() for m in block_pat.finditer(text)]
    if not blocks:
        return text, []

    old_vals: dict[str, int] = {}
    new_vals: dict[str, int] = {}
    for name in sorted({v for b in blocks for v in b}):
        m = re.search(rf"^(\s*{name}\s+)(\d+)(\s*;)", text, re.M)
        if not m:
            raise ValueError(
                f"division variable ${name} has no plain integer definition; "
                f"refusing to guess its value"
            )
        old = int(m.group(2))
        new = old if old == 1 else max(1, round(old * factor))
        old_vals[name], new_vals[name] = old, new
        text = text[:m.start(2)] + str(new) + text[m.end(2):]

    changes = [
        (tuple(old_vals[v] for v in b), tuple(new_vals[v] for v in b))
        for b in blocks
    ]
    return text, changes


def refine_blockmeshdict(
    src_dict: str | Path, dst_dict: str | Path, factor: float
) -> dict:
    src, dst = Path(src_dict), Path(dst_dict)
    text = src.read_text(errors="ignore")

    new_text, changes = scale_divisions(text, factor)
    if not changes:
        new_text, changes = scale_division_variables(text, factor)
    if not changes:
        raise ValueError(
            f"{src}: no `hex (...) (nx ny nz)` block divisions matched. "
            f"Does this dict use variables for divisions (e.g. $nx)? "
            f"Those need handling explicitly rather than silently skipping."
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(new_text)

    est_cells_before = sum(a * b * c for (a, b, c), _ in changes)
    est_cells_after = sum(a * b * c for _, (a, b, c) in changes)

    return {
        "src_dict": str(src),
        "dst_dict": str(dst),
        "factor": factor,
        "n_blocks": len(changes),
        "divisions": changes,
        "est_cells_before": est_cells_before,
        "est_cells_after": est_cells_after,
        "est_cell_ratio": est_cells_after / est_cells_before,
    }


def refine_case(src_case: str | Path, dst_case: str | Path, factor: float) -> dict:
    """Copy a case and scale its blockMeshDict division counts. Does NOT run
    blockMesh -- the caller must do that explicitly (it is an OpenFOAM
    utility run)."""
    src, dst = Path(src_case), Path(dst_case)

    candidates = [
        src / "system" / "blockMeshDict",
        src / "constant" / "polyMesh" / "blockMeshDict",
    ]
    src_dict = next((c for c in candidates if c.exists()), None)
    if src_dict is None:
        raise FileNotFoundError(
            f"no blockMeshDict found in {src} (looked in system/ and "
            f"constant/polyMesh/). snappyHexMesh cases cannot use this axis."
        )

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    # A stale polyMesh in the copy would be silently inconsistent with the
    # new dict until blockMesh is re-run; remove it so a forgotten
    # blockMesh fails loudly instead of using the wrong mesh.
    stale = dst / "constant" / "polyMesh"
    if stale.exists():
        for f in ("points", "faces", "owner", "neighbour", "boundary"):
            (stale / f).unlink(missing_ok=True)

    rel = src_dict.relative_to(src)
    stats = refine_blockmeshdict(src_dict, dst / rel, factor)
    stats["src_case"] = str(src)
    stats["dst_case"] = str(dst)

    # record provenance so the train/test split can group by base case --
    # without this, a coarse and a fine copy of the same geometry can land
    # on opposite sides of the split and inflate the score
    write_provenance(dst, derive(src, "refine", {"factor": factor}))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src_case")
    ap.add_argument("dst_case")
    ap.add_argument("--factor", type=float, required=True,
                    help="multiply every block division (except 1s) by this")
    args = ap.parse_args()
    stats = refine_case(args.src_case, args.dst_case, args.factor)
    for k, v in stats.items():
        if k == "divisions":
            print("divisions:")
            for old, new in v:
                print(f"    {old} -> {new}")
        else:
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
