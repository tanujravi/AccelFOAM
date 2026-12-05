"""Ordinary agent edits: bash, reading and writing files.

These are what make "change my deltaT to 0.1" work without any of the
recommendation machinery. They are deliberately plain -- str_replace's
match-exactly-once rule is what makes a dictionary edit safe, and is worth
more here than any OpenFOAM-specific cleverness.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from . import history


def bash(command: str, timeout_s: int = 60) -> str:
    """Run a shell command and return its combined stdout and stderr."""
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as expired:
        return (f"Timed out after {expired.timeout}s and was killed. "
                f"If this was a long-running OpenFOAM utility, pass a larger "
                f"timeout_s -- but a SOLVER run belongs in run_case, not here.")
    output = (result.stdout or "") + (result.stderr or "")
    return history.cap(output or "(no output)")


def read_file(path: str) -> str:
    """Read a file."""
    try:
        return history.cap(Path(path).expanduser().read_text(errors="replace"))
    except OSError as exc:
        return f"could not read {path} -- {exc}"


def write_file(path: str, content: str) -> str:
    """Write a file, creating parent directories as needed."""
    target = Path(path).expanduser()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    except OSError as exc:
        return f"could not write {path} -- {exc}"
    return f"wrote {target} ({len(content)} bytes)"


def str_replace(path: str, old_str: str, new_str: str,
                allow_multi_edit: bool = False) -> str:
    """Swap exact text in a file. old_str must match exactly once."""
    target = Path(path).expanduser()
    try:
        content = target.read_text(errors="replace")
    except OSError as exc:
        return f"could not read {path} -- {exc}"

    count = content.count(old_str)
    if count == 0:
        return f"old_str was not found in {path}"
    if count > 1 and not allow_multi_edit:
        return (f"old_str matches {count} times in {path}. Add surrounding lines "
                f"to make it unique, or set allow_multi_edit to replace them all.")

    try:
        target.write_text(content.replace(old_str, new_str))
    except OSError as exc:
        return f"could not write {path} -- {exc}"
    return f"replaced {count} match(es) in {path}"
