"""
grade_mesh.py

Generates conditioning-distorted mesh variants by multiplying the
EXPANSION RATIOS in a case's blockMeshDict, leaving the domain geometry and
the cell count untouched.

Why only the expansion ratio (verified from gradingDescriptor.H):

    blockFraction  - the fraction of the block the section occupies
    nDivFraction   - the fraction of the block's divisions for the section
    expansionRatio - "the ratio of end-size / start-size for the section"

Only `expansionRatio` is touched. `blockFraction` controls domain extent and
`nDivFraction` controls cell allocation -- leaving both alone is precisely
what keeps geometry and cell count fixed, so Re / L / nu are unchanged and a
label difference is attributable to conditioning alone. (Contrast
transformPoints -scale, which changes geometry AND L AND Re -- rejected, see
distortion.md.)

Grading forms handled:
  simpleGrading (ex ey ez)                      - 3 scalars
  simpleGrading ((f n e) (f n e) ...)           - multi-grading lists
  edgeGrading (e1 e2 ... e12)                   - 12 scalars
  named variables, e.g.  posY ( (1 4 2) (2 3 4) );  then  simpleGrading (0.5 $posY 1)

For cases using variable indirection (pitzDaily does: $posY, $negY, $posYR),
editing the VARIABLE DEFINITION is preferred -- one edit propagates to every
block that references it, rather than editing each block entry separately.

LIMITATION: a graded hex mesh is still ORTHOGONAL. This axis varies aspect
ratio and expansion ratio but NOT non-orthogonality -- see jitter_mesh.py
for that.

This script only rewrites a blockMeshDict. Running blockMesh afterwards to
realize the mesh is a separate, explicit step.
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from case_provenance import derive, write_provenance


def _scale_expansion_in_tuple_list(text: str, factor: float) -> tuple[str, int]:
    """Given the inside of a multi-grading list like
    '(1 4 2) (2 3 4) (2 4 0.25)', multiply every THIRD element (the
    expansionRatio) by `factor`, leaving elements 1 and 2 untouched."""
    n = 0

    def repl(m: re.Match) -> str:
        nonlocal n
        f, d, e = m.group(1), m.group(2), m.group(3)
        n += 1
        return f"({f} {d} {float(e) * factor:g})"

    out = re.sub(
        r"\(\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\)", repl, text
    )
    return out, n


# blockMeshDict keywords that hold 3-tuple lists but are NOT grading
# variables. These MUST never be scaled -- `vertices` in particular holds
# the geometry coordinates, and scaling it silently changes the domain
# (caught by a test that asserted vertices are byte-identical).
_NON_GRADING_KEYWORDS = frozenset({
    "vertices", "blocks", "edges", "boundary", "faces", "patches",
    "mergePatchPairs", "convertToMeters", "scale", "transform",
})


def _grading_variable_names(text: str) -> set[str]:
    """Find identifiers actually USED as grading variables, i.e. referenced
    as `$name` inside a simpleGrading/edgeGrading entry. Only these are
    safe to scale -- deriving the set from real usage avoids guessing from
    shape, which is how `vertices` got scaled in an earlier version."""
    names: set[str] = set()
    for m in re.finditer(r"\b(?:simpleGrading|edgeGrading)\s*\(([^;]*?)\)", text):
        names.update(re.findall(r"\$(\w+)", m.group(1)))
    return names


def scale_named_variables(text: str, factor: float) -> tuple[str, list[str]]:
    """Scale expansion ratios inside named grading-variable definitions,
    e.g.:
        posY
        (
            (1 4 2)
            (2 3 4)
        );
    Returns (new_text, [names_edited]).

    Only identifiers that are genuinely referenced as `$name` from a
    grading entry are touched; everything else (notably `vertices`, which
    is also a list of 3-tuples) is left strictly alone.
    """
    edited: list[str] = []
    grading_vars = _grading_variable_names(text)

    # a bare identifier followed by a parenthesised list of 3-tuples, ending in ';'
    pattern = re.compile(
        r"^(?P<name>[A-Za-z_]\w*)\s*\n?\s*\((?P<body>(?:\s*\(\s*[-\d.eE+]+\s+[-\d.eE+]+\s+[-\d.eE+]+\s*\)\s*)+)\)\s*;",
        re.M,
    )

    def repl(m: re.Match) -> str:
        name, body = m.group("name"), m.group("body")
        if name in _NON_GRADING_KEYWORDS or name not in grading_vars:
            return m.group(0)  # leave untouched, verbatim
        new_body, n = _scale_expansion_in_tuple_list(body, factor)
        if n:
            edited.append(name)
        return f"{name}\n(\n{new_body.strip()}\n);"

    return pattern.sub(repl, text), edited


def scale_inline_gradings(text: str, factor: float) -> tuple[str, int]:
    """Scale expansion ratios written inline in block entries.

    Handles:
      simpleGrading (a b c)          -> all three are expansion ratios
      simpleGrading ((f n e) ...)    -> only every third element
      edgeGrading (e1 ... e12)       -> all twelve are expansion ratios

    Entries referencing variables ($posY) are left alone here -- those are
    handled by scale_named_variables().
    """
    count = 0

    def repl_simple(m: re.Match) -> str:
        nonlocal count
        kw, body = m.group(1), m.group(2)
        if "$" in body:
            # mixed form like 'simpleGrading (0.5 $posY 1)': scale only the
            # literal scalars, leave the variable reference for the
            # variable-definition pass to handle.
            def scale_token(tm: re.Match) -> str:
                nonlocal count
                count += 1
                return f"{float(tm.group(0)) * factor:g}"

            # only scale bare numbers, never touch $names
            new_body = re.sub(r"(?<![\w$.])[-\d.]+(?:[eE][-+]?\d+)?(?![\w$])",
                              scale_token, body)
            return f"{kw} ({new_body})"

        if "(" in body:
            new_body, n = _scale_expansion_in_tuple_list(body, factor)
            count += n
            return f"{kw} ({new_body})"

        toks = body.split()
        new_toks = [f"{float(t) * factor:g}" for t in toks]
        count += len(new_toks)
        return f"{kw} ({' '.join(new_toks)})"

    text = re.sub(
        r"\b(simpleGrading|edgeGrading)\s*\(([^;]*?)\)\s*(?=\n|$)",
        repl_simple,
        text,
    )
    return text, count


def scale_blockmeshdict(
    src_dict: str | Path, dst_dict: str | Path, factor: float
) -> dict:
    """Read a blockMeshDict, multiply every expansion ratio by `factor`,
    write the result. Returns a stats dict for logging."""
    src, dst = Path(src_dict), Path(dst_dict)
    text = src.read_text(errors="ignore")

    text, var_names = scale_named_variables(text, factor)
    text, n_inline = scale_inline_gradings(text, factor)

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text)

    return {
        "src_dict": str(src),
        "dst_dict": str(dst),
        "factor": factor,
        "variables_edited": var_names,
        "inline_values_edited": n_inline,
    }


def grade_case(
    src_case: str | Path, dst_case: str | Path, factor: float
) -> dict:
    """Copy a case and scale its blockMeshDict expansion ratios. Does NOT
    run blockMesh -- the caller must do that explicitly (it is an OpenFOAM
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

    rel = src_dict.relative_to(src)
    stats = scale_blockmeshdict(src_dict, dst / rel, factor)
    stats["src_case"] = str(src)
    stats["dst_case"] = str(dst)
    write_provenance(dst, derive(src, "grade", {"factor": factor}))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src_case")
    ap.add_argument("dst_case")
    ap.add_argument("--factor", type=float, required=True,
                    help="multiply every expansionRatio by this")
    args = ap.parse_args()
    for k, v in grade_case(args.src_case, args.dst_case, args.factor).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
