"""
parse_case_bc.py

Parses an OpenFOAM case's constant/polyMesh/boundary and 0/U, 0/p files
into per-cell boundary-condition node features, for concatenation onto the
pressure-matrix graph built by parse_pmatrix.py.

Rationale for why this exists as PER-CELL (node) features rather than
case-level scalars is in input_map.md, section A -- summary: scalar
aggregates like "inlet area" discard *where* a BC sits, and position is
what drives the physics (an inlet two cells from a wall behaves nothing
like one a hundred cells away).

This module only READS existing case files -- constant/polyMesh/boundary,
constant/polyMesh/owner, 0/U, 0/p. It does not run blockMesh, checkMesh, or
any solver, so it is safe to develop and test without the execution
go-ahead (see the plan's execution hold). It DOES require a case whose
mesh has already been built (constant/polyMesh/ must exist) -- building
that mesh is itself an OpenFOAM utility run and requires go-ahead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# The small, fixed BC-type vocabulary found across the incompressible/
# simpleFoam tutorials this session (see input_map.md, "BC type vocabulary
# is small"). Anything not in this list is bucketed into "other" rather
# than silently ignored or crashing -- an unrecognized type is exactly the
# kind of thing that should be visible, not hidden.
KNOWN_P_TYPES = ["zeroGradient", "empty", "fixedValue", "other"]
KNOWN_U_TYPES = [
    "noSlip", "empty", "zeroGradient", "fixedValue",
    "timeVaryingMappedFixedValue", "other",
]

# Patch geometric roles inferred from patch NAME + FoamFile "type" entry
# (wall / symmetryPlane / empty / patch / cyclic). Name-based inlet/outlet
# detection is a heuristic (OpenFOAM has no dedicated "inlet" patch type),
# consistent with the length-scale fallback chain in input_map.md.
_INLET_NAME_RE = re.compile(r"inlet", re.IGNORECASE)
_OUTLET_NAME_RE = re.compile(r"outlet", re.IGNORECASE)


@dataclass
class BoundaryPatch:
    name: str
    geom_type: str      # from polyMesh/boundary "type" entry (wall/patch/symmetryPlane/empty/...)
    n_faces: int
    start_face: int      # offset into the shared face list (internal faces come first)
    u_bc_type: str = "other"
    p_bc_type: str = "other"
    u_bc_value: np.ndarray | None = None   # uniform (x y z), if fixedValue; else None
    role: str = "other"  # "inlet" | "outlet" | "wall" | "symmetry" | "other"


@dataclass
class CaseBC:
    n_cells: int
    n_internal_faces: int
    patches: list[BoundaryPatch] = field(default_factory=list)

    def patch_by_name(self, name: str) -> BoundaryPatch | None:
        for p in self.patches:
            if p.name == name:
                return p
        return None


def _strip_comments(text: str) -> str:
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return text


def _parse_boundary_file(path: Path) -> list[BoundaryPatch]:
    text = _strip_comments(path.read_text(errors="ignore"))
    # after the leading count, boundary file is a ( name { ... } name { ... } )
    # block list. Find each "name { ... }" at the top level.
    body_match = re.search(r"\(\s*(.*)\s*\)\s*$", text, re.S)
    if not body_match:
        raise ValueError(f"{path}: could not find patch list body")
    body = body_match.group(1)

    patches = []
    for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", body):
        name, block = m.group(1), m.group(2)
        type_m = re.search(r"type\s+(\w+)\s*;", block)
        nfaces_m = re.search(r"nFaces\s+(\d+)\s*;", block)
        start_m = re.search(r"startFace\s+(\d+)\s*;", block)
        if not (type_m and nfaces_m and start_m):
            raise ValueError(f"{path}: patch '{name}' missing type/nFaces/startFace")
        patches.append(
            BoundaryPatch(
                name=name,
                geom_type=type_m.group(1),
                n_faces=int(nfaces_m.group(1)),
                start_face=int(start_m.group(1)),
            )
        )
    return patches


def _parse_field_boundary(path: Path) -> dict[str, tuple[str, np.ndarray | None]]:
    """Parse a 0/U or 0/p style file's boundaryField block into
    {patch_name: (type, uniform_value_or_None)}."""
    text = _strip_comments(path.read_text(errors="ignore"))
    bf_match = re.search(r"boundaryField\s*\{(.*)\}\s*$", text, re.S)
    if not bf_match:
        raise ValueError(f"{path}: could not find boundaryField block")
    body = bf_match.group(1)

    out = {}
    for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", body):
        name, block = m.group(1), m.group(2)
        type_m = re.search(r"type\s+(\w+)\s*;", block)
        if not type_m:
            continue  # malformed sub-block, e.g. nested dict; skip rather than crash
        bctype = type_m.group(1)
        val_m = re.search(
            r"value\s+uniform\s+\(?\s*([-\d.eE+ ]+?)\s*\)?\s*;", block
        )
        value = None
        if val_m:
            nums = [float(x) for x in val_m.group(1).split()]
            value = np.array(nums, dtype=np.float64)
        out[name] = (bctype, value)
    return out


def _classify_role(patch_name: str, geom_type: str) -> str:
    if geom_type in ("empty",):
        return "symmetry"  # 2D marker; treated as symmetry-like for the role bucket
    if geom_type in ("symmetryPlane", "symmetry", "cyclic", "cyclicAMI"):
        return "symmetry"
    if geom_type == "wall":
        return "wall"
    if _INLET_NAME_RE.search(patch_name):
        return "inlet"
    if _OUTLET_NAME_RE.search(patch_name):
        return "outlet"
    return "other"


def load_case_bc(case_dir: str | Path) -> CaseBC:
    """Load boundary-condition structure for a case whose mesh has already
    been built (constant/polyMesh/ must exist). Does NOT run any OpenFOAM
    utility -- pure file parsing."""
    case = Path(case_dir)
    boundary_path = case / "constant" / "polyMesh" / "boundary"
    owner_path = case / "constant" / "polyMesh" / "owner"
    u_path = case / "0" / "U"
    p_path = case / "0" / "p"

    for p in (boundary_path, owner_path):
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found -- has this case's mesh been built (blockMesh)?"
            )

    # owner file header carries "note" with nPoints/nCells/nFaces/nInternalFaces
    # -- exact counts, free, no computation (see gamg_parameter_space.md /
    # the plan's measured facts).
    owner_text = owner_path.read_text(errors="ignore")
    note_m = re.search(r'note\s+"([^"]*)"', owner_text)
    if not note_m:
        raise ValueError(f"{owner_path}: could not find FoamFile 'note' header")
    counts = dict(re.findall(r"(\w+):(\d+)", note_m.group(1)))
    n_cells = int(counts["nCells"])
    n_internal_faces = int(counts["nInternalFaces"])

    patches = _parse_boundary_file(boundary_path)

    u_bc = _parse_field_boundary(u_path) if u_path.exists() else {}
    p_bc = _parse_field_boundary(p_path) if p_path.exists() else {}

    for patch in patches:
        patch.role = _classify_role(patch.name, patch.geom_type)
        if patch.name in u_bc:
            patch.u_bc_type, patch.u_bc_value = u_bc[patch.name]
        if patch.name in p_bc:
            patch.p_bc_type, _ = p_bc[patch.name]

    return CaseBC(n_cells=n_cells, n_internal_faces=n_internal_faces, patches=patches)


def boundary_face_owner_cells(case: CaseBC, owner_path: str | Path) -> dict[str, np.ndarray]:
    """For each patch, return the array of CELL indices (owner cells) that
    touch that patch's boundary faces -- i.e. which graph nodes get that
    patch's BC node features. Reads owner.txt's face->cell mapping for the
    boundary-face range [start_face, start_face+n_faces) of each patch.

    NOTE: boundary faces are NOT included in the internal owner/neighbour
    edge list used to build the graph (parse_pmatrix.py's addressing.txt
    only carries the n_internal_faces used by the lduMatrix) -- this reads
    the FULL owner list (internal + boundary faces) from polyMesh/owner
    directly, which is a different, longer list than addressing.txt.
    """
    owner_text = Path(owner_path).read_text(errors="ignore")
    m = re.search(r"\n(\d+)\s*\n\(", owner_text)
    if not m:
        raise ValueError(f"{owner_path}: could not find owner list")
    start = m.end()
    end = owner_text.index("\n)", start)
    full_owner = np.array(owner_text[start:end].split(), dtype=np.int64)

    out = {}
    for patch in case.patches:
        sl = slice(patch.start_face, patch.start_face + patch.n_faces)
        out[patch.name] = full_owner[sl]
    return out


def build_node_bc_features(
    case: CaseBC, owner_path: str | Path
) -> dict[str, np.ndarray]:
    """Build the per-cell (node) BC feature arrays described in
    input_map.md section A: is_boundary, is_inlet, is_wall, is_outlet,
    is_symmetry, U_bc_magnitude, p_bc_fixed. Interior cells get all-zero
    flags and U_bc_magnitude = 0, matching the "0 for interior cells"
    contract stated in input_map.md.
    """
    n = case.n_cells
    is_boundary = np.zeros(n, dtype=np.float64)
    is_inlet = np.zeros(n, dtype=np.float64)
    is_wall = np.zeros(n, dtype=np.float64)
    is_outlet = np.zeros(n, dtype=np.float64)
    is_symmetry = np.zeros(n, dtype=np.float64)
    u_bc_magnitude = np.zeros(n, dtype=np.float64)
    p_bc_fixed = np.zeros(n, dtype=np.float64)

    patch_cells = boundary_face_owner_cells(case, owner_path)

    for patch in case.patches:
        cells = patch_cells[patch.name]
        if cells.size == 0:
            continue
        is_boundary[cells] = 1.0
        if patch.role == "inlet":
            is_inlet[cells] = 1.0
        elif patch.role == "wall":
            is_wall[cells] = 1.0
        elif patch.role == "outlet":
            is_outlet[cells] = 1.0
        elif patch.role == "symmetry":
            is_symmetry[cells] = 1.0

        if patch.u_bc_value is not None:
            mag = float(np.linalg.norm(patch.u_bc_value))
            # a cell can in principle touch >1 patch (mesh corners); take
            # the max magnitude seen rather than overwrite, so the signal
            # from a fast inlet is never silently clobbered by a later,
            # slower patch touching the same cell.
            u_bc_magnitude[cells] = np.maximum(u_bc_magnitude[cells], mag)

        if patch.p_bc_type == "fixedValue":
            p_bc_fixed[cells] = 1.0

    return {
        "is_boundary": is_boundary,
        "is_inlet": is_inlet,
        "is_wall": is_wall,
        "is_outlet": is_outlet,
        "is_symmetry": is_symmetry,
        "U_bc_magnitude": u_bc_magnitude,
        "p_bc_fixed": p_bc_fixed,
    }
