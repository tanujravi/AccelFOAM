"""Append-only JSONL transcripts, one file per session.

Incremental: a module-level counter tracks how much is already on disk, so
saving after every message appends a line rather than rewriting the file.

Note this is the CHAT transcript, which is a debugging aid. The durable
research record is ledger.py -- structured events, written by the tools
themselves, not reconstructed from prose.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import config

_WRITTEN = 0
_PATH: Path | None = None


def start() -> Path:
    global _PATH, _WRITTEN
    slug = str(Path.cwd()).strip("/").replace("/", "-") or "root"
    directory = config.SESSIONS_DIR / slug
    directory.mkdir(parents=True, exist_ok=True)
    _PATH = directory / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    _WRITTEN = 0
    return _PATH


def save(messages: list) -> None:
    global _WRITTEN
    if _PATH is None:
        return
    try:
        with _PATH.open("a") as handle:
            for message in messages[_WRITTEN:]:
                handle.write(json.dumps(message, default=str) + "\n")
        _WRITTEN = len(messages)
    except OSError:
        pass          # a transcript we cannot write is not worth crashing over


def note_compaction(messages: list) -> None:
    """Record that history was replaced, so a replay reconstructs it."""
    global _WRITTEN
    if _PATH is None:
        return
    try:
        with _PATH.open("a") as handle:
            handle.write(json.dumps({"compacted": messages}, default=str) + "\n")
        _WRITTEN = len(messages)
    except OSError:
        pass
