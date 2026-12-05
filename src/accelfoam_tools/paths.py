"""Where AccelFOAM's own code and artifacts live.

Separated from the harness's config so this package has no dependency on a
particular front-end: an MCP server, a notebook, or a plain script can import
these tools without dragging an agent loop along.

The research scripts use flat sibling imports (`from model import ...`), so
they are importable only with scripts/ on sys.path. That is done lazily rather
than at import time, so a wrong ACCELFOAM_REPO breaks exactly the tools that
need it and leaves the rest working.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("ACCELFOAM_REPO", Path(__file__).resolve().parents[2]))
GAMG_DIR = REPO / "research" / "mesh_using_GNN" / "gamg_surrogate_test"
SCRIPTS_DIR = GAMG_DIR / "scripts"
CHECKPOINT = Path(os.environ.get("ACCELFOAM_CHECKPOINT", GAMG_DIR / "deploy" / "model.pt"))
LEDGER_PATH = Path(
    os.environ.get("ACCELFOAM_LEDGER", Path.home() / ".accelfoam" / "ledger.jsonl")
)


def scripts_path() -> str:
    """Put the research scripts on sys.path. Idempotent."""
    path = str(SCRIPTS_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
    return path


def problems() -> list[str]:
    """Configuration issues worth reporting, as sentences."""
    issues = []
    if not SCRIPTS_DIR.is_dir():
        issues.append(
            f"AccelFOAM scripts not found at {SCRIPTS_DIR}. "
            f"Set ACCELFOAM_REPO to the repo root."
        )
    if not CHECKPOINT.exists():
        issues.append(
            f"No model checkpoint at {CHECKPOINT}. recommend_gamg will not work; "
            f"set ACCELFOAM_CHECKPOINT or train one with train_deployable.py."
        )
    return issues
