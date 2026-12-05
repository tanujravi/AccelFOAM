"""
gamg_config.py

Defines the GAMG configuration space, and writes a chosen configuration into
a case's system/fvSolution.

The parameter set and its defaults are taken from OpenFOAM v2406 source
(see gamg_parameter_space.md for the exact file/line references) rather than
from documentation, because the available agglomerators and smoothers differ
between builds:

  - agglomerators built here: faceAreaPair, algebraicPair, dummy
    (MGridGen is NOT built -- including it would fail at runtime)
  - DIC / DICGaussSeidel / FDIC are symmetric-only, which is fine since the
    incompressible pEqn is symmetric (verified in step0_report.md), but it
    means DILU* are near-duplicates of DIC* for this matrix and should not
    consume separate slots in a hand-picked menu.

This module is deliberately separate from the campaign runner so the same
config definitions are shared by BO sampling, the fixed menu, and the
regressor's inference-time candidate set -- if these ever diverge, labels and
model inputs silently disagree.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
import re


# --- the space ------------------------------------------------------------
# Values chosen to bracket the OpenFOAM defaults, and to span the range that
# is plausibly sensible rather than merely legal. `nCellsInCoarsestLevel` in
# particular interacts with mesh size (a value of 500 barely coarsens a 12k
# mesh but is reasonable on 110k), which is exactly the size x config
# interaction the refinement ladder exists to probe.

SMOOTHERS = [
    "GaussSeidel",
    "symGaussSeidel",
    "DIC",
    "DICGaussSeidel",
    "FDIC",
]

AGGLOMERATORS = [
    "faceAreaPair",
    "algebraicPair",
]

N_CELLS_IN_COARSEST = [2, 10, 50, 200, 500]      # default: 10
N_PRE_SWEEPS = [0, 1, 2]                          # default: 0
N_POST_SWEEPS = [0, 1, 2, 3, 4]                   # default: 2
N_FINEST_SWEEPS = [1, 2, 3]                       # default: 2
MERGE_LEVELS = [1, 2]                             # default: 1
CACHE_AGGLOMERATION = [True, False]               # default: True
INTERPOLATE_CORRECTION = [True, False]            # default: False


@dataclass(frozen=True)
class GamgConfig:
    """One point in the GAMG configuration space.

    Defaults here are OpenFOAM v2406's own defaults, so
    `GamgConfig()` is the baseline every relative cost is measured
    against (see cost_regressor_design.md, "The label").

    Note `scaleCorrection` is deliberately absent: its OpenFOAM default is
    `matrix.symmetric()`, i.e. it depends on the matrix rather than being a
    fixed constant, so pinning it would silently change behaviour relative
    to a stock run. Left unset -> OpenFOAM decides, as it would normally.
    """
    smoother: str = "GaussSeidel"
    agglomerator: str = "faceAreaPair"
    nCellsInCoarsestLevel: int = 10
    nPreSweeps: int = 0
    nPostSweeps: int = 2
    nFinestSweeps: int = 2
    mergeLevels: int = 1
    cacheAgglomeration: bool = True
    interpolateCorrection: bool = False

    # solver tolerances -- kept fixed across the campaign by default, since
    # varying them changes the *convergence criterion* and so makes costs
    # incomparable between configs (a looser tolerance is "faster" only
    # because it solves a different problem).
    tolerance: float = 1e-6
    relTol: float = 0.1

    def as_dict(self) -> dict:
        return asdict(self)

    def fvsolution_block(self) -> str:
        """The `p { ... }` solver block body for system/fvSolution."""
        return "\n".join([
            "        solver          GAMG;",
            f"        tolerance       {self.tolerance:g};",
            f"        relTol          {self.relTol:g};",
            f"        smoother        {self.smoother};",
            f"        agglomerator    {self.agglomerator};",
            f"        nCellsInCoarsestLevel {self.nCellsInCoarsestLevel};",
            f"        nPreSweeps      {self.nPreSweeps};",
            f"        nPostSweeps     {self.nPostSweeps};",
            f"        nFinestSweeps   {self.nFinestSweeps};",
            f"        mergeLevels     {self.mergeLevels};",
            f"        cacheAgglomeration {'true' if self.cacheAgglomeration else 'false'};",
            f"        interpolateCorrection {'true' if self.interpolateCorrection else 'false'};",
        ])

    def label(self) -> str:
        """Short, filesystem-safe identifier, stable across runs so a config
        can be matched back to its results."""
        return (
            f"{self.smoother}_{self.agglomerator}"
            f"_c{self.nCellsInCoarsestLevel}"
            f"_pre{self.nPreSweeps}_post{self.nPostSweeps}"
            f"_fin{self.nFinestSweeps}_m{self.mergeLevels}"
            f"_cache{int(self.cacheAgglomeration)}"
            f"_interp{int(self.interpolateCorrection)}"
        )


DEFAULT_CONFIG = GamgConfig()


def write_config(case_dir: str | Path, cfg: GamgConfig) -> None:
    """Rewrite the `p` solver block of case_dir/system/fvSolution in place.

    Only the `p` block is touched -- momentum/turbulence solvers, SIMPLE
    controls, residualControl and relaxationFactors are left exactly as the
    case shipped them, so the only thing varying between runs of one case is
    the GAMG configuration.
    """
    path = Path(case_dir) / "system" / "fvSolution"
    text = path.read_text(errors="ignore")

    # Match the `p { ... }` entry inside `solvers { ... }`. The body is
    # non-greedy up to the first closing brace at the same indent, which is
    # adequate for the flat solver blocks OpenFOAM uses here (no nested
    # sub-dicts inside a `p` GAMG block in any tutorial checked).
    pattern = re.compile(r"(\n    p\s*\n    \{)(.*?)(\n    \})", re.S)
    m = pattern.search(text)
    if not m:
        raise ValueError(
            f"{path}: could not find a `p {{ ... }}` solver block to rewrite. "
            f"Does this case solve for a differently-named pressure field?"
        )

    new_text = text[:m.start(2)] + "\n" + cfg.fvsolution_block() + text[m.end(2):]
    path.write_text(new_text)


def read_config_back(case_dir: str | Path) -> dict:
    """Parse the `p` block back out of fvSolution, for verifying that a run
    actually used the config we intended (cheap guard against a silently
    failed write)."""
    path = Path(case_dir) / "system" / "fvSolution"
    text = path.read_text(errors="ignore")
    m = re.search(r"\n    p\s*\n    \{(.*?)\n    \}", text, re.S)
    if not m:
        raise ValueError(f"{path}: no `p` block found")
    body = m.group(1)
    out = {}
    for key, val in re.findall(r"^\s*(\w+)\s+([^\s;]+)\s*;", body, re.M):
        out[key] = val
    return out
