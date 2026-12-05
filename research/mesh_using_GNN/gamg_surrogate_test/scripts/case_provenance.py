"""
case_provenance.py

Records where a mesh variant CAME FROM, so that

  (a) the train/test split can be enforced by BASE CASE rather than by mesh,
      and
  (b) nothing downstream has to infer provenance by parsing directory names.

Why this exists
---------------
The distortion axes (refine_mesh.py, grade_mesh.py, jitter_mesh.py) each turn
one base case into many meshes. Across the pitzDaily refinement ladder, for
example, the model's inputs are:

    input                 3k mesh      110k mesh
    nCells                3,093        110,025      <- differs
    matrix graph          3,093 nodes  110,025      <- differs structurally
    log(Re), log(nu)      identical    identical    <- SAME
    BC node features      same types   same types   <- SAME

so **nothing in the model's input says "these are the same geometry at two
resolutions"**. They look like two unrelated cases that happen to share a
Reynolds number.

That is arguably correct for the MODEL (at deployment a user hands over one
case; there is no family label to look up, and CLAUDE.md's context `c` is
computed from the case, never looked up). But it is NOT acceptable for the
EVALUATION: if a coarse pitzDaily lands in train and a fine pitzDaily in
test, the model has effectively seen the test geometry, test scores inflate,
and we would wrongly conclude it generalizes across geometries when it is
really just recognizing pitzDaily.

Hence: provenance is recorded as *dataset metadata*, kept out of the model's
feature vector, and used only to group cases when splitting.

A related diagnostic this enables (for later, once an encoder exists):
embed every variant and check that variants of one base case cluster
together and separate from other base cases. If refinements of the same
geometry do NOT land near each other, the encoder is keying on resolution
artifacts rather than geometry -- which would directly undermine
cheap->expensive transfer, since that is exactly the ask of recognising a
coarse and a fine case as the same kind of problem.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

PROVENANCE_FILENAME = "accelfoam_provenance.json"


@dataclass
class Provenance:
    """Where a mesh variant came from.

    base_case : the ORIGINAL tutorial case name (e.g. "pitzDaily"). This is
                the grouping key for train/test splits -- every variant
                derived from the same tutorial shares it.
    axis      : which distortion axis produced this variant
                ("refine" | "grade" | "jitter" | "none")
    param     : the axis parameter (e.g. {"factor": 3.0} or
                {"eps": 0.2, "mode": "local", "seed": 1})
    parent    : the immediate source case directory, so chains of distortions
                (e.g. refine then jitter) remain traceable.
    """
    base_case: str
    axis: str = "none"
    param: dict | None = None
    parent: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def write_provenance(case_dir: str | Path, prov: Provenance) -> None:
    path = Path(case_dir) / PROVENANCE_FILENAME
    path.write_text(json.dumps(prov.as_dict(), indent=2))


def read_provenance(case_dir: str | Path) -> Provenance | None:
    """Read provenance, or None if absent.

    Absence is meaningful and must NOT be silently treated as "this is a
    base case" -- a variant whose provenance was never written would then be
    grouped as its own base case and defeat the split. Callers should treat
    None as an error for anything that matters.
    """
    path = Path(case_dir) / PROVENANCE_FILENAME
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return Provenance(**d)


def derive(
    parent_case: str | Path,
    axis: str,
    param: dict,
    base_case: str | None = None,
) -> Provenance:
    """Build the Provenance for a variant derived from parent_case.

    The base_case is inherited from the parent's own provenance when
    available, so a chain (pitzDaily -> refined -> jittered) still reports
    base_case="pitzDaily" rather than the intermediate directory name.
    """
    parent = Path(parent_case)
    parent_prov = read_provenance(parent)

    if base_case is None:
        if parent_prov is not None:
            base_case = parent_prov.base_case
        else:
            # Fall back to the parent directory name, but strip the variant
            # decorations this project's own scripts add, so an un-annotated
            # parent still groups sensibly.
            name = parent.name
            for prefix in ("scale_", "grade_", "jitter_", "step0_"):
                if name.startswith(prefix):
                    name = name[len(prefix):]
            for marker in ("_f", "_graded", "_jitter", "__"):
                if marker in name:
                    name = name.split(marker)[0]
            base_case = name or parent.name

    return Provenance(
        base_case=base_case,
        axis=axis,
        param=param,
        parent=str(parent),
    )


def group_key(case_dir: str | Path) -> str:
    """The train/test grouping key for a case: its base_case if provenance
    exists, else the directory name (with a loud marker so an unannotated
    case is visible in any grouping report rather than silently blending in).
    """
    prov = read_provenance(case_dir)
    if prov is None:
        return f"UNKNOWN_PROVENANCE:{Path(case_dir).name}"
    return prov.base_case
