"""
shipped_config.py

The tutorial's own pressure-solver setup as a run_case config, run once per
campaign as an anchor (ax_batch.py --shipped-anchor). It answers what the
campaign's reference run (stock GAMG with the tutorial's smoother) does not:
how the corpus configs compare with what the tutorial actually ships. That
is its PCG solver in the 77 PCG tutorials, and its exact GAMG block
(agglomerator, mergeLevels, nCellsInCoarsestLevel, ...) in the others.

prepare.py saves the untouched file as system[/<region>]/fvSolution.shipped;
write_to() copies it back over fvSolution. Never a GP observation: it has no
search-space coordinates (ax_params is None).
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gamg_surrogate_test" / "scripts"))
from gamg_config_full import FullGamgConfig, fvsolution_path  # noqa: E402

_NONE_FIELDS = {k: None for k in FullGamgConfig().as_dict()}


@dataclass(frozen=True)
class ShippedConfig:
    solver: str | None = None      # shipped pressure solver, for the record
    smoother: str | None = None    # shipped smoother (None for PCG)

    def label(self) -> str:
        return f"shipped_{self.solver}_{self.smoother}"

    def as_dict(self) -> dict:
        # same keys as FullGamgConfig (None) so row consumers can index them
        return {**_NONE_FIELDS, "smoother": self.smoother, "shipped": True,
                "shipped_solver": self.solver}

    def write_to(self, case_dir: str | Path, field: str = "p", region: str | None = None) -> None:
        dst = fvsolution_path(case_dir, region)
        shutil.copy(dst.with_name("fvSolution.shipped"), dst)

    def verify(self, case_dir: str | Path, field: str = "p", region: str | None = None) -> str | None:
        """None if fvSolution is the shipped file, else an error string."""
        dst = fvsolution_path(case_dir, region)
        if dst.read_bytes() != dst.with_name("fvSolution.shipped").read_bytes():
            return f"fvSolution is not the shipped file ({dst})"
        return None
