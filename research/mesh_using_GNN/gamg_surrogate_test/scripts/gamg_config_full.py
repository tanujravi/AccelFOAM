"""
gamg_config_full.py

The FULL GAMG parameter set used by the refinement study
(research/mesh_using_GNN/refinement_study/), matching the solver template
Tanuj specified:

    p
    {
        solver GAMG;  smoother;  tolerance;  relTol;  cacheAgglomeration;
        nCellsInCoarsestLevel;  processorAgglomerator;
        nPreSweeps;  preSweepsLevelMultiplier;  maxPreSweeps;
        nPostSweeps; postSweepsLevelMultiplier; maxPostSweeps;
        nFinestSweeps;  interpolateCorrection;  scaleCorrection;
        directSolveCoarsest;
        coarsestLevelCorr { solver; preconditioner; tolerance; relTol; }
    }
    pFinal { $p; relTol 0; }

Kept separate from gamg_config.py on purpose: GamgConfig is used by the
deployed regressor and the harness (src/accelfoam_tools/gamg.py), and its
label() is the join key to the 618 existing BO rows. Changing its fields
would silently break both.

Defaults, verified against v2406 source (GAMGSolver.C ctor + readControls):
    nPreSweeps 0, preSweepsLevelMultiplier 1, maxPreSweeps 4,
    nPostSweeps 2, postSweepsLevelMultiplier 1, maxPostSweeps 4,
    nFinestSweeps 2, cacheAgglomeration true, interpolateCorrection false,
    scaleCorrection = matrix.symmetric(), directSolveCoarsest false.
    Sweeps on level L = min(nXSweeps + XSweepsLevelMultiplier*L, maxXSweeps)
    (GAMGSolverSolve.C:222, :406).
    coarsestLevelCorr absent -> PCG + DIC with p's OWN tolerance/relTol
    (GAMGSolver.C:283-330).

A field left as None is NOT WRITTEN, so OpenFOAM's own default applies.
That is what makes FullGamgConfig() byte-for-byte a stock run -- the
normalization denominator. Two cases deserve spelling out:

  tolerance / relTol = None   keep the CASE's shipped value (pitzDaily
                              1e-6/0.1, squareBend 1e-7/0.01). The baseline
                              is what the user actually runs, not a
                              project-wide constant. (The old GamgConfig
                              wrote 1e-6/0.1 everywhere, so the earlier
                              squareBend campaign's "default" was not the
                              tutorial's own setting.)
  processorAgglomerator       only read when nProcs > 1
                              (GAMGAgglomeration.C:257). The study runs
                              serially, so it is inert and is not searched.
                              Kept here so the parallel study can use it.

Searching tolerance/relTol changes WHAT a run computes per pressure solve,
so pressure-solve time alone is no longer a fair cost: a loose relTol is
"cheaper" per call and may simply push work into extra SIMPLE iterations
and U/k/epsilon solves. The study therefore scores TOTAL run time to a
fixed residualControl convergence criterion, and treats a run that does not
converge as failed. See the study README.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

SMOOTHERS = ["GaussSeidel", "symGaussSeidel", "DIC", "DICGaussSeidel", "FDIC"]
COARSEST_SOLVERS = ["PCG", "PBiCGStab"]
COARSEST_PRECONDITIONERS = ["DIC", "FDIC", "diagonal", "none"]


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


@dataclass(frozen=True)
class FullGamgConfig:
    smoother: str = "GaussSeidel"
    tolerance: float | None = None
    relTol: float | None = None
    cacheAgglomeration: bool = True
    nCellsInCoarsestLevel: int = 10
    processorAgglomerator: str | None = None
    nPreSweeps: int = 0
    preSweepsLevelMultiplier: int = 1
    maxPreSweeps: int = 4
    nPostSweeps: int = 2
    postSweepsLevelMultiplier: int = 1
    maxPostSweeps: int = 4
    nFinestSweeps: int = 2
    interpolateCorrection: bool = False
    scaleCorrection: bool | None = None
    directSolveCoarsest: bool = False
    # coarsestLevelCorr; all None -> sub-dict omitted (stock PCG + DIC).
    # Ignored by OpenFOAM when directSolveCoarsest is true.
    solverCoarsest: str | None = None
    preconditionerCoarsest: str | None = None
    toleranceCoarsest: float | None = None
    relTolCoarsest: float | None = None
    # added for the scale study (2026-10-05). None = not written (OpenFOAM
    # default) and not in label(), so older labels and output are unchanged.
    #   mergeLevels           pair-agglomeration levels merged per level (default 1)
    #   agglomerator          faceAreaPair (default) | algebraicPair
    #   nProcessorsPerMaster  masterCoarsest: ranks gathered per master
    #   nAgglomeratingCells   procFaces: required by that agglomerator
    mergeLevels: int | None = None
    agglomerator: str | None = None
    nProcessorsPerMaster: int | None = None
    nAgglomeratingCells: int | None = None

    def as_dict(self) -> dict:
        return asdict(self)

    def has_coarsest_dict(self) -> bool:
        return not self.directSolveCoarsest and self.solverCoarsest is not None

    def label(self) -> str:
        """Stable identifier; None prints as `d` (OpenFOAM/case default)."""
        def v(x):
            if x is None:
                return "d"
            if isinstance(x, bool):
                return str(int(x))
            if isinstance(x, float):
                return f"{x:.3g}"
            return str(x)
        coarse = (
            "LU" if self.directSolveCoarsest
            else (f"{self.solverCoarsest}-{self.preconditionerCoarsest}"
                  f"-t{v(self.toleranceCoarsest)}-r{v(self.relTolCoarsest)}"
                  if self.has_coarsest_dict() else "cd")
        )
        return (
            f"{self.smoother}_t{v(self.tolerance)}_r{v(self.relTol)}"
            f"_c{self.nCellsInCoarsestLevel}"
            f"_pre{self.nPreSweeps}x{self.preSweepsLevelMultiplier}m{self.maxPreSweeps}"
            f"_post{self.nPostSweeps}x{self.postSweepsLevelMultiplier}m{self.maxPostSweeps}"
            f"_fin{self.nFinestSweeps}_cache{v(self.cacheAgglomeration)}"
            f"_interp{v(self.interpolateCorrection)}_scale{v(self.scaleCorrection)}"
            f"_pa{v(self.processorAgglomerator)}_{coarse}"
            + "".join(f"_{tag}{v(x)}" for tag, x in (
                ("ml", self.mergeLevels), ("ag", self.agglomerator),
                ("ppm", self.nProcessorsPerMaster), ("nac", self.nAgglomeratingCells))
                if x is not None)
        )

    # ---- writing ------------------------------------------------------
    def fvsolution_block(self, case_tolerance: str, case_reltol: str) -> str:
        tol = _fmt(self.tolerance) if self.tolerance is not None else case_tolerance
        rel = _fmt(self.relTol) if self.relTol is not None else case_reltol
        lines = [
            ("solver", "GAMG"),
            ("smoother", self.smoother),
            ("tolerance", tol),
            ("relTol", rel),
            ("cacheAgglomeration", self.cacheAgglomeration),
            ("nCellsInCoarsestLevel", self.nCellsInCoarsestLevel),
            ("processorAgglomerator", self.processorAgglomerator),
            ("nPreSweeps", self.nPreSweeps),
            ("preSweepsLevelMultiplier", self.preSweepsLevelMultiplier),
            ("maxPreSweeps", self.maxPreSweeps),
            ("nPostSweeps", self.nPostSweeps),
            ("postSweepsLevelMultiplier", self.postSweepsLevelMultiplier),
            ("maxPostSweeps", self.maxPostSweeps),
            ("nFinestSweeps", self.nFinestSweeps),
            ("interpolateCorrection", self.interpolateCorrection),
            ("scaleCorrection", self.scaleCorrection),
            ("directSolveCoarsest", self.directSolveCoarsest),
            ("mergeLevels", self.mergeLevels),
            ("agglomerator", self.agglomerator),
            ("nProcessorsPerMaster", self.nProcessorsPerMaster),
            ("nAgglomeratingCells", self.nAgglomeratingCells),
        ]
        out = [f"        {k:<25s} {_fmt(v)};" for k, v in lines if v is not None]
        if self.has_coarsest_dict():
            out += [
                "        coarsestLevelCorr",
                "        {",
                f"            solver          {self.solverCoarsest};",
                f"            preconditioner  {self.preconditionerCoarsest};",
                f"            tolerance       {_fmt(self.toleranceCoarsest)};",
                f"            relTol          {_fmt(self.relTolCoarsest)};",
                "        }",
            ]
        return "\n".join(out)

    def write_to(self, case_dir: str | Path, field: str = "p",
                 region: str | None = None) -> None:
        """Replace the `<field>` block of system/fvSolution and make sure a
        `<field>Final { $<field>; relTol 0; }` block exists. Everything else
        in the file -- other fields' solvers, SIMPLE/PIMPLE controls,
        relaxation -- is left exactly as the case shipped it.

        `field` is the pressure field's name: `p` for simpleFoam, `p_rgh`
        for the buoyant solvers (family_study). An existing `<field>Final`
        block is left alone; buoyantPimpleFoam cases ship
        `p_rghFinal { $p_rgh; ... relTol 0; }`, which inherits the new
        settings through `$p_rgh`.

        `region`: a multi-region case keeps each region's solver settings
        in system/<region>/fvSolution (../tutorial_corpus/)."""
        path = fvsolution_path(case_dir, region)
        text = path.read_text(errors="ignore")
        block = _block_re(field)
        m = block.search(text)
        if not m:
            raise ValueError(f"{path}: no `{field} {{ ... }}` solver block found")
        body = m.group(2)
        case_tol = _entry(body, "tolerance")
        case_rel = _entry(body, "relTol")
        if case_tol is None or case_rel is None:
            raise ValueError(f"{path}: `{field}` block lacks tolerance/relTol")
        text = (text[:m.start(2)] + "\n" + self.fvsolution_block(case_tol, case_rel)
                + text[m.end(2):])
        if not re.search(rf"\n    {re.escape(field)}Final\s*\n    \{{", text):
            m = block.search(text)
            text = (text[:m.end()] + f"\n\n    {field}Final\n    {{\n        ${field};\n"
                    "        relTol          0;\n    }" + text[m.end():])
        path.write_text(text)


def _block_re(field: str) -> re.Pattern:
    """`<field>` solver block at 4-space indent. The nested coarsestLevelCorr
    closes at 8 spaces, so "\\n    }" cannot match inside it. `\\s*\\n`
    after the name means `p` never matches `p_rgh` or `pFinal`."""
    return re.compile(rf"(\n    {re.escape(field)}\s*\n    \{{)(.*?)(\n    \}})", re.S)


_P_BLOCK = _block_re("p")


def _entry(body: str, key: str) -> str | None:
    m = re.search(rf"^\s*{key}\s+([^\s;]+)\s*;", body, re.M)
    return m.group(1) if m else None


def fvsolution_path(case_dir: str | Path, region: str | None = None) -> Path:
    sysdir = Path(case_dir) / "system"
    return (sysdir / region if region else sysdir) / "fvSolution"


def read_back(case_dir: str | Path, field: str = "p", region: str | None = None) -> dict:
    """Top-level entries of the written `<field>` block (the
    coarsestLevelCorr sub-dict is excluded, since it reuses the names
    tolerance/relTol)."""
    text = fvsolution_path(case_dir, region).read_text(errors="ignore")
    m = _block_re(field).search(text)
    if not m:
        raise ValueError(f"no `{field}` block found")
    body = re.sub(r"coarsestLevelCorr\s*\{.*?\}", "", m.group(2), flags=re.S)
    return dict(re.findall(r"^\s*(\w+)\s+([^\s;]+)\s*;", body, re.M))


DEFAULT_FULL_CONFIG = FullGamgConfig()

# Search ranges, shared by BO (bo_campaign.suggest_full_config) and the LHS
# panel (panel.py) so the two can never sample different spaces.
#   kind: cat | int | logint | logfloat | bool
FULL_SPACE = [
    ("smoother", "cat", SMOOTHERS),
    ("tolerance", "logfloat", (1e-8, 1e-4)),
    # relTol deliberately NOT searched (Tanuj, 2026-10-02): "a tricky
    # parameter, we will take care of that later". It stays at the case's own
    # shipped value (FullGamgConfig.relTol = None). Why it is tricky: it
    # trades per-solve cost against outer-loop accuracy, which a steady case
    # absorbs through residualControl but a PISO-mode PIMPLE case does not
    # (fixed solve count -> cheaper AND less accurate; see ~/.claude/CFD.md
    # "Accumulated continuity error"). Needs an accuracy gate before it can
    # be searched. The field stays on FullGamgConfig so it can be re-enabled.
    ("cacheAgglomeration", "bool", None),
    ("nCellsInCoarsestLevel", "logint", (2, 1000)),
    ("nPreSweeps", "int", (0, 4)),
    ("preSweepsLevelMultiplier", "int", (0, 2)),
    ("maxPreSweeps", "int", (1, 8)),
    ("nPostSweeps", "int", (0, 4)),
    ("postSweepsLevelMultiplier", "int", (0, 2)),
    ("maxPostSweeps", "int", (1, 8)),
    ("nFinestSweeps", "int", (1, 4)),
    ("interpolateCorrection", "bool", None),
    ("scaleCorrection", "bool", None),
    ("directSolveCoarsest", "bool", None),
]
# sampled only when directSolveCoarsest is false
COARSEST_SPACE = [
    ("solverCoarsest", "cat", COARSEST_SOLVERS),
    ("preconditionerCoarsest", "cat", COARSEST_PRECONDITIONERS),
    ("toleranceCoarsest", "logfloat", (1e-10, 1e-4)),
    ("relTolCoarsest", "logfloat", (1e-4, 0.5)),
]
