"""Reading a case, and preparing it so the recommender can see it.

prepare_case is the only tool here that creates state. It exists because
recommend_gamg needs two things an arbitrary user case does not have:

  pMatrixDump/              written by the custom simpleFoamDump solver, which
                            assembles the pressure matrix at the initial field
                            and then aborts (~0.5s, no solve)
  accelfoam_provenance.json case_provenance.read_provenance raises loudly when
                            this is missing, BY DESIGN -- it is the guard that
                            stops dataset cases leaking across a train/test
                            split

The provenance stub written for a user case is marked axis="user_supplied" so
it can never be mistaken for real dataset provenance. That marker is the only
thing separating a user case from a corpus case on disk, so this refuses to
overwrite an existing provenance file rather than risk relabelling one.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .casestate import dump_status, looks_like_case, snapshot

SOLVER = "simpleFoamDump"

# WITHOUT this flag simpleFoamDump is just simpleFoam and runs the case to
# completion. Found the hard way: a "0.5 second" prepare_case did a full
# 2000-iteration solve (81s) because the flag was missing. The timeout below
# is the backstop, and it is deliberately tight for that reason.
DUMP_FLAG = "-dumpPMatrix"

# A dump aborts at the first pEqn assembly, so it is seconds even on a large
# mesh. Anything beyond this means the flag did not take effect and a real
# solve is under way -- kill it rather than let a CHEAP-tier tool burn hours.
DUMP_TIMEOUT_S = 120


def case_status(case_dir: str) -> str:
    """Everything the harness knows about a case, cheaply."""
    state = snapshot(Path(case_dir).expanduser())
    if not state.get("is_case"):
        return f"{case_dir} is not an OpenFOAM case (needs system/ and constant/)."
    return json.dumps(state, indent=2, default=str)


def read_case(case_dir: str) -> str:
    """Parse a case's boundary conditions, physics scalars and size."""
    root = Path(case_dir).expanduser()
    if not looks_like_case(root):
        return f"{root} is not an OpenFOAM case (needs system/ and constant/)."

    from .paths import scripts_path
    scripts_path()

    out = {"case_dir": str(root.resolve())}
    try:
        from parse_case_scalars import load_case_scalars
        scalars = load_case_scalars(root)
        out["scalars"] = {
            k: v for k, v in vars(scalars).items() if not k.startswith("_")
        }
    except Exception as exc:
        out["scalars_error"] = f"{type(exc).__name__}: {exc}"

    try:
        from parse_case_bc import load_case_bc
        bc = load_case_bc(root)
        patches = getattr(bc, "patches", None)
        out["boundary"] = (
            {name: getattr(p, "type", str(p)) for name, p in patches.items()}
            if isinstance(patches, dict) else str(patches)
        )
    except Exception as exc:
        out["bc_error"] = f"{type(exc).__name__}: {exc}"

    return json.dumps(out, indent=2, default=str)


def inspect_fvsolution(case_dir: str) -> str:
    """The current p solver block, as the case actually has it."""
    root = Path(case_dir).expanduser()
    from .paths import scripts_path
    scripts_path()
    try:
        from gamg_config import read_config_back
        return json.dumps(read_config_back(root), indent=2)
    except Exception as exc:
        return f"could not read the p block -- {type(exc).__name__}: {exc}"


def prepare_case(case_dir: str) -> str:
    """Generate pMatrixDump/ so the case can be scored. ~0.5s, runs no solve."""
    root = Path(case_dir).expanduser().resolve()
    if not looks_like_case(root):
        return f"{root} is not an OpenFOAM case (needs system/ and constant/)."

    status = dump_status(root)
    if status["present"] and not status["stale"]:
        # Still ensure provenance: a case can have a valid dump and no
        # provenance file, and recommend_gamg needs both. Returning early
        # without this check left exactly that gap.
        note = _ensure_provenance(root)
        return (f"{root} already has an up-to-date pMatrixDump/ "
                f"({status['age_seconds'] / 60:.0f} min old). Nothing to do.\n{note}")

    if shutil.which(SOLVER) is None:
        return (
            f"{SOLVER} is not on PATH. It is the custom solver that dumps the "
            f"pressure matrix -- source your OpenFOAM environment "
            f"(e.g. `source ~/OpenFOAM/OpenFOAM-v2406/etc/bashrc`) and try again."
        )

    reason = "refreshing a stale dump" if status["stale"] else "no dump present"
    notes = [f"{reason}; running {SOLVER}"]

    # Run in a COPY, so a solver that misbehaves cannot damage the user's case.
    # Only pMatrixDump/ is copied back.
    with tempfile.TemporaryDirectory(prefix="accelfoam_prep_") as tmp:
        work = Path(tmp) / root.name
        shutil.copytree(root, work, symlinks=True,
                        ignore=shutil.ignore_patterns("pMatrixDump", "processor*"))
        try:
            proc = subprocess.run(
                [SOLVER, "-case", str(work), DUMP_FLAG],
                capture_output=True, text=True, timeout=DUMP_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return (
                f"{SOLVER} {DUMP_FLAG} did not finish within {DUMP_TIMEOUT_S}s and "
                f"was killed. A dump aborts at the first pressure assembly, so this "
                f"means it was running a real solve -- check that this build of "
                f"{SOLVER} supports {DUMP_FLAG}."
            )

        dump = work / "pMatrixDump"
        if not dump.is_dir() or not any(dump.iterdir()):
            log = proc.stderr or proc.stdout or ""
            hint = ""
            if DUMP_FLAG.lstrip("-") in log and "invalid option" in log.lower():
                hint = (f"\nThis build of {SOLVER} does not accept {DUMP_FLAG}. "
                        f"Rebuild it from solver/simpleFoamDump.")
            return (f"{SOLVER} produced no pMatrixDump/. It exited with code "
                    f"{proc.returncode}.{hint}\nLog tail:\n{log[-1200:]}")

        target = root / "pMatrixDump"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(dump, target)
        notes.append(f"wrote {target} ({len(list(target.iterdir()))} files)")

    notes.append(_ensure_provenance(root))
    notes.append("recommend_gamg can now score this case.")
    return "\n".join(notes)


def _ensure_provenance(root: Path) -> str:
    """Write a deployment provenance stub if the case has none.

    case_provenance.read_provenance raises when this file is missing, BY
    DESIGN -- it is the guard that stops dataset cases straddling a train/test
    split. A user case has no real provenance, so it gets a stub that is
    explicitly marked as one.
    """
    provenance = root / "accelfoam_provenance.json"
    if provenance.exists():
        return f"left the existing {provenance.name} untouched"

    # case_provenance.Provenance accepts exactly four fields, so the marker
    # goes in `param` (a free-form dict) rather than a new key -- an unknown
    # key raises TypeError when read_provenance rehydrates it.
    provenance.write_text(json.dumps({
        "base_case": root.name,
        "axis": "user_supplied",
        "param": {
            "written_by": "accelfoam-harness",
            "note": ("Deployment stub for a user-supplied case. NOT dataset "
                     "provenance -- do not use this case in a training corpus "
                     "without deriving real provenance first."),
        },
        "parent": None,
    }, indent=2))
    return (f"wrote {provenance.name}, marked axis=user_supplied "
            f"(a deployment stub, not dataset provenance)")
