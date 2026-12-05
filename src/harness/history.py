"""Three tiers of context management, ported from the template.

This matters more for OpenFOAM than for a coding agent: a solver log is
megabytes, and the model needs to grep it, not ingest it.

  cap    when a tool result is CREATED. Excess goes to a temp file whose path
         is given at the cut, so the model can page through it.
  strip  after a turn COMPLETES. Every tool result shrinks to a stub. Applied
         at the tail, so the cached prefix survives.
  fit    last resort BEFORE a request. Drop whole tool results, oldest first,
         until the estimate fits the window.

All three respect a locked prefix: everything up to and including the newest
summary is frozen. That is derived by scanning, not remembered, so it stays
correct across /compact and /clear.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from . import config

CAP = 10_000      # chars a tool result may occupy when created
STUB = 300        # chars it shrinks to once the turn is over
SUMMARY = "<summary>"

_TEMP_FILES: list[Path] = []


def cap(text: str) -> str:
    """Truncate long output, writing the whole thing to a temp file."""
    if len(text) <= CAP:
        return text
    handle = tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", prefix="accelfoam_out_", delete=False)
    handle.write(text)
    handle.close()
    path = Path(handle.name)
    _TEMP_FILES.append(path)
    return (
        text[:CAP]
        + f"\n\n[... truncated {len(text) - CAP} more chars. "
          f"The full output is at {path} for THIS TURN ONLY -- page through it "
          f"with head/tail/sed -n/grep, or re-run the command later.]"
    )


def sweep() -> None:
    """Delete this turn's temp files."""
    while _TEMP_FILES:
        try:
            _TEMP_FILES.pop().unlink(missing_ok=True)
        except OSError:
            pass


def _is_tool_result(message: dict) -> bool:
    content = message.get("content")
    return (
        message.get("role") == "user"
        and isinstance(content, list)
        and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
    )


def locked(messages: list) -> int:
    """Length of the frozen prefix: up to and including the newest summary."""
    for index in range(len(messages) - 1, -1, -1):
        content = messages[index].get("content")
        text = content if isinstance(content, str) else json.dumps(content, default=str)
        if SUMMARY in (text or ""):
            return index + 1
    return 0


def strip(messages: list) -> None:
    """Shrink completed tool results to stubs, in place."""
    start = locked(messages)
    for message in messages[start:]:
        if not _is_tool_result(message):
            continue
        for block in message["content"]:
            if not (isinstance(block, dict) and block.get("type") == "tool_result"):
                continue
            body = block.get("content")
            if isinstance(body, str) and len(body) > STUB:
                block["content"] = body[:STUB] + f"\n[... {len(body) - STUB} chars dropped]"


def estimate(messages: list) -> int:
    """Rough token count. Four chars per token is close enough to decide with."""
    return len(json.dumps(messages, default=str)) // 4


def fit(messages: list) -> bool:
    """Drop whole tool results, oldest first, until the request fits.

    Returns True if anything was dropped, so the caller can say so.
    """
    budget = int(config.CONTEXT_WINDOW * config.COMPACT_AT)
    if estimate(messages) <= budget:
        return False

    dropped = False
    start = locked(messages)
    for message in messages[start:]:
        if estimate(messages) <= budget:
            break
        if not _is_tool_result(message):
            continue
        for block in message["content"]:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                if block.get("content") != "[dropped to make room]":
                    block["content"] = "[dropped to make room]"
                    dropped = True
    return dropped
