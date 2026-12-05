"""
parse_case_scalars.py

Extracts the case-level PHYSICS SCALARS described in input_map.md section C
(Reynolds number, nu, 2D/3D flag, nCells/nFaces) -- the "genuinely global"
inputs that have no meaningful spatial location and so are legitimately
aggregated to single numbers, unlike BC type/value which live on graph
nodes (parse_case_bc.py).

Pure file parsing: constant/transportProperties, 0/U, constant/polyMesh/
boundary, constant/polyMesh/owner. No OpenFOAM utility or solver run.

Reynolds number rule (decided; see input_map.md "Reynolds number comes
from the boundary conditions, not the initial field", verified against
pitzDaily's own 0/U: internalField=(0 0 0) while the inlet patch carries
(10 0 0) -- the velocity scale exists ONLY in the boundary condition):

    L = 4 * A_inlet / P_inlet     (inlet hydraulic diameter)
    U = |inlet BC velocity|
    Re = U * L / nu

with the documented fallback chain from input_map.md for cases lacking a
clean named inlet patch (freestream patch for external flow; excluded
entirely for rotation-driven cases with no through-flow).

NOTE: computing A_inlet and P_inlet properly needs face-area and perimeter
geometry from constant/polyMesh/points+faces, which is NOT implemented
here yet (deferred -- this module currently exposes the U/nu extraction
and the fallback-chain classification logic; the geometric hydraulic-
diameter calculation is left as a clearly marked TODO rather than
silently approximated, since a wrong L would silently corrupt every
Reynolds number in the dataset).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from parse_case_bc import CaseBC, load_case_bc


@dataclass
class CaseScalars:
    nu: float
    n_cells: int
    n_faces: int
    n_internal_faces: int
    is_3d: bool               # False if an "empty" patch is present (2D marker)
    l_source: str              # "inlet" | "freestream" | "excluded"
    u_ref: float | None        # reference velocity magnitude, or None if excluded
    inlet_patch_name: str | None
    exclusion_reason: str | None = None


def _strip_comments(text: str) -> str:
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return text


def parse_nu(case_dir: str | Path) -> float:
    path = Path(case_dir) / "constant" / "transportProperties"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    text = _strip_comments(path.read_text(errors="ignore"))
    m = re.search(r"^\s*nu\s+\[?[^\]]*\]?\s+([\d.eE+-]+)\s*;", text, re.M)
    if not m:
        raise ValueError(f"{path}: could not find a scalar 'nu' entry")
    return float(m.group(1))


def parse_owner_counts(case_dir: str | Path) -> dict:
    """Reads the free, exact nCells/nFaces/nInternalFaces from the
    polyMesh/owner FoamFile 'note' header (no computation needed --
    verified this session on real pitzDaily output)."""
    path = Path(case_dir) / "constant" / "polyMesh" / "owner"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- has the mesh been built?")
    text = path.read_text(errors="ignore")
    note_m = re.search(r'note\s+"([^"]*)"', text)
    if not note_m:
        raise ValueError(f"{path}: no FoamFile 'note' header found")
    counts = dict(re.findall(r"(\w+):(\d+)", note_m.group(1)))
    return {k: int(v) for k, v in counts.items()}


def classify_length_scale_source(case: CaseBC) -> tuple[str, str | None, str | None]:
    """Implements the fallback chain from input_map.md's length-scale
    table. Returns (l_source, inlet_patch_name, exclusion_reason).

    Rules, in priority order:
      1. A patch with role == "inlet" (name matched /inlet/i, or an
         explicit non-wall/symmetry patch type) exists -> use it.
      2. No inlet, but role == "outlet" exists and there's a fixedValue-U
         patch elsewhere that looks like a freestream condition (a patch
         whose U type is fixedValue but whose role wasn't classified as
         inlet by name) -> l_source = "freestream".
      3. Only wall/symmetry patches carry a through-flow-shaped U BC
         (rotor/stator, innerWall/outerWall naming with no inlet/outlet at
         all) -> excluded; needs a rotational Reynolds number instead,
         which is a different definition entirely (see input_map.md).
    """
    inlet_patches = [p for p in case.patches if p.role == "inlet"]
    if inlet_patches:
        return "inlet", inlet_patches[0].name, None

    outlet_patches = [p for p in case.patches if p.role == "outlet"]
    fixed_u_patches = [
        p for p in case.patches
        if p.u_bc_type == "fixedValue" and p.u_bc_value is not None
    ]
    if outlet_patches and fixed_u_patches:
        # external-flow shape: an outlet exists and some patch supplies a
        # fixed velocity that isn't named "inlet" (e.g. motorBike's
        # freestream condition) -- use the fastest such patch.
        best = max(fixed_u_patches, key=lambda p: float((p.u_bc_value**2).sum()))
        return "freestream", best.name, None

    return (
        "excluded",
        None,
        "no inlet and no outlet+freestream pattern found -- likely "
        "rotation-driven (rotor/stator or innerWall/outerWall) with no "
        "through-flow; needs a rotational Reynolds number (tip speed), "
        "which is a different definition -- see input_map.md",
    )


def load_case_scalars(case_dir: str | Path) -> CaseScalars:
    case_dir = Path(case_dir)
    case = load_case_bc(case_dir)
    nu = parse_nu(case_dir)
    counts = parse_owner_counts(case_dir)

    is_3d = not any(p.geom_type == "empty" for p in case.patches)

    l_source, patch_name, exclusion_reason = classify_length_scale_source(case)

    u_ref = None
    if patch_name is not None:
        patch = case.patch_by_name(patch_name)
        if patch.u_bc_value is not None:
            u_ref = float((patch.u_bc_value**2).sum() ** 0.5)

    return CaseScalars(
        nu=nu,
        n_cells=counts["nCells"],
        n_faces=counts["nFaces"],
        n_internal_faces=counts["nInternalFaces"],
        is_3d=is_3d,
        l_source=l_source,
        u_ref=u_ref,
        inlet_patch_name=patch_name,
        exclusion_reason=exclusion_reason,
    )
