"""Summarise an over-long conversation into a handoff note.

The subtle part is safe_boundary: a tool_result block must never be separated
from the assistant tool_use that requested it, or the API rejects the request.
Cutting history at an arbitrary index will eventually do exactly that.
"""
from __future__ import annotations

import json

from . import config, history, llm

SYSTEM_PROMPT = """
You are summarising a conversation so it can continue in a fresh context.

Write a handoff note covering:
  - what the user is trying to accomplish
  - which OpenFOAM cases are involved, and their paths
  - what has been established about them (mesh size, physics, current settings)
  - any recommendation made, whether it was applied, and whether it abstained
  - what remains to be done

Be specific about paths and numbers. Omit conversational filler. This note
replaces the transcript, so anything you leave out is lost.
"""


def needed(usage: dict) -> bool:
    return usage.get("prompt_tokens", 0) > config.CONTEXT_WINDOW * config.COMPACT_AT


def safe_boundary(messages: list, start: int) -> int:
    """The first index at or after `start` where a cut orphans nothing."""
    for index in range(max(start, 1), len(messages)):
        message = messages[index]
        previous = messages[index - 1]
        if history._is_tool_result(message):
            continue
        prev_content = previous.get("content")
        if isinstance(prev_content, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_use" for b in prev_content
        ):
            continue
        return index
    return len(messages)


def compact(messages: list) -> list:
    """Replace history with a summary plus a recent tail."""
    if len(messages) < 4:
        return messages

    keep_from = safe_boundary(messages, int(len(messages) * (1 - config.COMPACT_TO)))
    try:
        data, _ = llm.call_llm(
            messages=messages[:keep_from] + [{
                "role": "user",
                "content": "Summarise this conversation as a handoff note.",
            }],
            system=SYSTEM_PROMPT,
            tools=[],
            max_tokens=2048,
        )
        note = "\n".join(llm.text_blocks(data)) or "(summary unavailable)"
    except Exception as exc:
        note = f"(summary failed: {exc}; older history was dropped)"

    return [
        {"role": "user", "content": f"{history.SUMMARY}\n{note}\n</summary>"},
        {"role": "assistant", "content": "Understood. Continuing from that summary."},
        *messages[keep_from:],
    ]
