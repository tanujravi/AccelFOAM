"""Live case state, injected into every turn.

The template this harness derives from injects git branch and file-change
notices each turn. That is the right MECHANISM and the wrong CONTENT: what
matters here is not what changed in the repo, it is what is true about the
case the user is working on right now.

The staleness trap this exists to catch
---------------------------------------
`recommend_gamg` needs a pMatrixDump/, which simpleFoamDump writes from the
INITIAL FIELD. If the user then edits 0/U, 0/p, the mesh, or transportProperties,
the dump no longer describes their case -- but it is still sitting there, still
loads, and still produces a confident recommendation about a case that no
longer exists. Nothing in predict.py can detect this; by the time the matrix is
read, the provenance of the field that produced it is gone.

So it is checked here, every turn, by comparing mtimes. A tool the model has
to remember to call would be forgotten exactly when it mattered.

This is injected at send time and never stored in the message history, so the
cached prefix stays byte-identical across turns.
"""
from __future__ import annotations

import time
from pathlib import Path


# Files whose modification invalidates a pMatrixDump: the initial field, the
# mesh the matrix was assembled on, and the properties feeding its coefficients.
_DUMP_INPUTS = [
    "0",
    "constant/polyMesh",
    "constant/transportProperties",
    "constant/turbulenceProperties",
    "system/fvSchemes",
]


def _newest_mtime(root: Path, relative: str) -> float | None:
    path = root / relative
    if not path.exists():
        return None
    if path.is_file():
        return path.stat().st_mtime
    newest = None
    for child in path.rglob("*"):
        if child.is_file():
            mtime = child.stat().st_mtime
            newest = mtime if newest is None else max(newest, mtime)
    return newest


def looks_like_case(path) -> bool:
    root = Path(path)
    return (root / "system").is_dir() and (root / "constant").is_dir()


def dump_status(case_dir) -> dict:
    """Is this case's pMatrixDump present, and is it still valid?"""
    root = Path(case_dir)
    dump = root / "pMatrixDump"
    if not dump.is_dir():
        return {"present": False, "stale": False, "reason": "no pMatrixDump/"}

    dump_mtime = _newest_mtime(root, "pMatrixDump")
    if dump_mtime is None:
        return {"present": False, "stale": False, "reason": "pMatrixDump/ is empty"}

    stale_because = []
    for relative in _DUMP_INPUTS:
        input_mtime = _newest_mtime(root, relative)
        if input_mtime is not None and input_mtime > dump_mtime:
            stale_because.append(relative)

    return {
        "present": True,
        "stale": bool(stale_because),
        "stale_because": stale_because,
        "age_seconds": time.time() - dump_mtime,
        "reason": (
            f"{', '.join(stale_because)} modified after the dump was taken"
            if stale_because else "up to date"
        ),
    }


def snapshot(case_dir) -> dict:
    """Everything worth knowing about a case, cheaply (pure stat/read)."""
    root = Path(case_dir)
    if not looks_like_case(root):
        return {"case_dir": str(root), "is_case": False}

    state = {
        "case_dir": str(root.resolve()),
        "is_case": True,
        "dump": dump_status(root),
        "has_provenance": (root / "accelfoam_provenance.json").exists(),
    }

    # Current p solver, read straight out of fvSolution. Cheap, and it is the
    # thing a recommendation is about to overwrite.
    try:
        from .paths import scripts_path
        scripts_path()
        from gamg_config import read_config_back
        state["current_p_solver"] = read_config_back(root)
    except Exception as exc:
        state["current_p_solver"] = None
        state["current_p_solver_error"] = f"{type(exc).__name__}: {exc}"

    # Has this case been run? Time directories other than 0 are the signal.
    try:
        times = sorted(
            d.name for d in root.iterdir()
            if d.is_dir() and d.name not in ("0", "constant", "system")
            and d.name.replace(".", "").replace("e-", "").replace("e+", "").isdigit()
        )
        state["time_dirs"] = times[:10]
        state["has_run"] = bool(times)
    except OSError:
        state["time_dirs"] = []
        state["has_run"] = False

    return state


def render(case_dir) -> str:
    """The block injected into the model's context each turn.

    Deliberately terse -- it is sent on EVERY request, so it is paying rent in
    the context window continuously. Only facts that change what the model
    should do next earn a line.
    """
    if case_dir is None:
        return ""
    state = snapshot(case_dir)
    if not state.get("is_case"):
        return ""

    lines = [f"case: {state['case_dir']}"]

    dump = state["dump"]
    if not dump["present"]:
        lines.append("pMatrixDump: ABSENT -- recommend_gamg needs prepare_case first")
    elif dump["stale"]:
        lines.append(
            f"pMatrixDump: STALE ({dump['reason']}). "
            f"Any recommendation from it describes the case as it was BEFORE those "
            f"edits. Re-run prepare_case before recommending."
        )
    else:
        lines.append("pMatrixDump: present and up to date")

    if not state.get("has_provenance"):
        lines.append("provenance: absent (prepare_case will write a user_supplied stub)")

    solver = state.get("current_p_solver")
    if solver:
        summary = {
            k: solver[k] for k in
            ("solver", "smoother", "agglomerator", "nCellsInCoarsestLevel")
            if k in solver
        }
        lines.append(f"current p solver: {summary}")

    if state.get("has_run"):
        lines.append(f"time dirs present: {', '.join(state['time_dirs'])}")

    # Unclosed loop from a previous session -- the ledger's whole point.
    try:
        from . import ledger
        rec = ledger.latest_rec_for(case_dir)
        if rec:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(rec["ts"]))
            lines.append(
                f"last recommendation for this case: {when}, "
                f"predicted rel_cost={rec.get('predicted_rel_cost'):.3f}"
                f"{' (ABSTAINED to default)' if rec.get('abstained_to_default') else ''}"
            )
    except Exception:
        pass

    return "<case_state>\n" + "\n".join(lines) + "\n</case_state>"
