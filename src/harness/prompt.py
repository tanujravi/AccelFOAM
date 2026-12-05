"""The input line.

prompt_toolkit rather than input() because input() cannot edit a line that has
wrapped past the screen width, and case paths are long.
"""
from __future__ import annotations

from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory

from . import config

_session = None


def ask() -> str:
    global _session
    if _session is None:
        config.HOME.mkdir(parents=True, exist_ok=True)
        _session = PromptSession(history=FileHistory(str(config.HOME / "history")))
    try:
        return _session.prompt("› ").strip()
    except (EOFError, KeyboardInterrupt):
        return ""
