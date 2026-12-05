"""Cost tiers: the mechanism that makes CLAUDE.md Sec 3 enforceable.

Sec 3 says the model is frozen at deployment -- no BO, no trial-and-error over
configurations on the user's case. Written in a prompt, that is a rule the
model can reason its way around ("the user really wants this, and a short
campaign is arguably bounded cost"). Written here, it is a `deny` and there is
no argument to be had.

Three tiers:

  FREE       read-only, or milliseconds. Runs without asking.
  CHEAP      seconds, or writes to the user's files. Asks first.
  EXPENSIVE  minutes to hours of solver time. DENIED until /unlock.

The important asymmetry is between CHEAP and EXPENSIVE. An `ask` prompt that
arrives after a confident-sounding model turn invites a reflexive `y` -- so
expensive tools are not merely gated, they are refused outright, and the user
has to type `/unlock` in their own turn. The model cannot unlock anything; it
can only tell the user the command. See commands.unlock.

The bash denylist below is the known soft spot, and it is called out rather
than hidden: bash is FREE, and `bash("simpleFoam")` runs a solver. The
bare-solver rule closes the obvious hole but it is an enumeration, not a
proof. See _SOLVER_RE.
"""
from __future__ import annotations

import fnmatch
import re
import shlex
from pathlib import Path

FREE = "free"
CHEAP = "cheap"
EXPENSIVE = "expensive"

# Tiers and cost estimates are declared by the tools themselves (see
# toolset.METADATA) rather than duplicated here. This module owns the POLICY --
# what to do about a tier -- not the classification.
def _metadata() -> dict:
    from .toolset import METADATA
    return METADATA


def tier_of(name: str) -> str:
    """The declared tier, or CHEAP for an unknown tool (needs approval)."""
    return _metadata().get(name, {}).get("cost_tier", CHEAP)


def cost_of(name: str) -> str:
    return _metadata().get(name, {}).get("cost_estimate", "substantial solver time")


# Mutated only by commands.unlock / commands.lock. Session-scoped on purpose:
# it does not persist, so every session starts locked.
UNLOCKED: set[str] = set()


# --- bash ----------------------------------------------------------------
# Later matches win, so "*" first is the catch-all.
BASH_RULES = {
    "*": "ask",

    # inspection -- the bread and butter of looking at a case
    "ls*": "allow", "cat *": "allow", "head *": "allow", "tail *": "allow",
    "grep *": "allow", "rg *": "allow", "find *": "allow", "wc *": "allow",
    "file *": "allow", "du *": "allow", "stat *": "allow", "diff *": "allow",
    "echo *": "allow", "pwd": "allow", "which *": "allow", "tree*": "allow",

    # OpenFOAM utilities that only read, or that cost seconds
    "checkMesh*": "allow",
    "foamDictionary *": "allow",
    "foamListTimes*": "allow",
    "foamLog *": "allow",
    "postProcess *": "allow",
    "blockMesh*": "allow",

    "git status*": "allow", "git diff*": "allow", "git log*": "allow",

    # meshing / decomposition: minutes, and they rewrite the case
    "snappyHexMesh*": "ask",
    "decomposePar*": "ask",
    "reconstructPar*": "ask",
    "refineMesh*": "ask",
    "mpirun*": "ask",
    "mpiexec*": "ask",

    # destructive or outward-facing: never even asked
    "rm *": "deny", "rmdir *": "deny", "sudo *": "deny",
    "chmod *": "deny", "chown *": "deny", "mkfs*": "deny", "dd *": "deny",
    "curl *": "deny", "wget *": "deny", "ssh *": "deny", "scp *": "deny",
    "git push*": "deny", "git reset*": "deny", "git clean*": "deny",
    "foamCleanTutorials*": "deny", "foamCleanCase*": "deny",
}

# Any OpenFOAM solver invoked through bash is a route around the EXPENSIVE
# tier, so it gets the same treatment regardless of how it is spelled. The
# pattern catches `simpleFoam`, `mpirun -np 8 pimpleFoam -parallel`, an
# absolute path, and `nohup rhoCentralFoam &`.
#
# HONEST LIMIT: this is a regex over a command string, so it sees only what it
# is shown. `./run.sh`, a Makefile target, or a solver renamed by the user all
# slip past it and land on the "*": "ask" default -- which is why the default
# is `ask` and not `allow`. Do not tighten the default without re-checking
# that ordinary inspection still flows.
_SOLVER_RE = re.compile(
    r"(?:^|[\s/])"
    r"(?:[a-zA-Z][a-zA-Z0-9]*)?"
    r"(?:Foam|FOAM)"
    r"(?:\s|$)"
)
# ...but these end in Foam and are harmless utilities, not solvers.
_SOLVER_EXCEPTIONS = {
    "foamDictionary", "foamListTimes", "foamLog", "foamToVTK",
    "foamCleanTutorials", "foamCleanCase", "foamInfo", "foamHelp",
    "foamToNumpy", "numpyToFoam", "numpyPostProcess", "foamVersion",
}


def split_command(command: str) -> list[str]:
    """Split a compound shell command into its parts, respecting quotes.

    A naive split on |;& cuts inside `rg "cap|max"` and would rate the
    fragments of a quoted regex as if they were commands. shlex knows where
    the quotes are; we walk its tokens and break on the operators it reports
    as bare words.
    """
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        # Unbalanced quotes -- can't parse it, so don't pretend to. Treat the
        # whole string as one fragment and let the rules rate it.
        return [command.strip()]

    parts, current = [], []
    for token in tokens:
        if token in ("|", "||", "&&", ";", "&", "|&"):
            if current:
                parts.append(" ".join(current))
                current = []
        else:
            current.append(token)
    if current:
        parts.append(" ".join(current))
    return parts or [command.strip()]


def _looks_like_solver(fragment: str) -> bool:
    for word in fragment.split():
        name = Path(word).name
        if name in _SOLVER_EXCEPTIONS:
            continue
        if _SOLVER_RE.search(f" {name} "):
            return True
    return False


def rate_bash(command: str) -> tuple[str, str]:
    """Rate a bash command. The strictest verdict among its fragments wins."""
    verdicts = []
    for fragment in split_command(command):
        fragment = fragment.strip()
        if not fragment:
            continue

        if _looks_like_solver(fragment):
            verdicts.append((
                "ask",
                f"`{fragment}` looks like an OpenFOAM solver run. That is the same "
                f"cost as the run_case tool, so it gets the same approval."
            ))
            continue

        action = "ask"
        for pattern, rule in BASH_RULES.items():
            if fnmatch.fnmatch(fragment, pattern):
                action = rule
        verdicts.append((action, f"`{fragment}`"))

    if not verdicts:
        return "allow", ""
    for wanted in ("deny", "ask", "allow"):
        for action, reason in verdicts:
            if action == wanted:
                return action, reason
    return "ask", ""


# --- the gate ------------------------------------------------------------
def check(name: str, args: dict) -> tuple[str, str]:
    """Decide what to do about one tool call: allow, ask, or deny.

    Returns (action, reason). The reason is shown to the user on `ask` and
    handed back to the MODEL on `deny` -- so a denial has to explain itself
    well enough that the model stops and tells the user the right command
    instead of casting around for a workaround.
    """
    meta = _metadata().get(name, {})
    tier = meta.get("cost_tier", CHEAP)   # unknown tool: treat as needing approval

    if tier == EXPENSIVE and name not in UNLOCKED:
        cost = meta.get("cost_estimate", "substantial solver time")
        alternative = f" {meta['alternative']}" if meta.get("alternative") else ""
        return "deny", (
            f"{name} is locked. It costs {cost}.{alternative} "
            f"You cannot unlock it. If the user genuinely wants this and has the "
            f"compute, tell them to run:  /unlock {name}"
        )

    if name == "bash":
        return rate_bash(args.get("command", ""))

    if tier == EXPENSIVE:
        return "ask", (f"{name} -- {meta.get('cost_estimate', 'expensive')} "
                       f"(unlocked this session)")

    if tier == CHEAP:
        target = args.get("case_dir") or args.get("path") or ""
        return "ask", f"{name} {target}".strip()

    return "allow", ""


def outside_project(path: str | Path) -> bool:
    """True if a write lands outside the working directory tree."""
    try:
        Path(path).resolve().relative_to(Path.cwd().resolve())
        return False
    except ValueError:
        return True
