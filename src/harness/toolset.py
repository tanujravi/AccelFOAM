"""Assembling the tool surface this harness offers.

Two sources, deliberately kept apart:

  accelfoam_tools   the domain. Knows nothing about agents, and can be used by
                    an MCP server or a script without this package.
  generic.py        agent-shell capabilities (bash, file editing). They belong
                    to the harness, not the domain -- an OpenFOAM MCP server
                    should not be shipping a bash tool.

Cost tiers come from the domain package's own metadata rather than a table
here, so adding a tool means editing one place. The generic tools declare
theirs below, since they have no domain package to declare it for them.
"""
from __future__ import annotations

from accelfoam_tools import IMPLEMENTATIONS as _DOMAIN_IMPLS
from accelfoam_tools import metadata as _domain_metadata
from accelfoam_tools import tool_schemas as _domain_schemas

from .generic import bash, read_file, str_replace, write_file

FREE = "free"
CHEAP = "cheap"
EXPENSIVE = "expensive"

GENERIC_SCHEMAS = [
    {
        "name": "bash",
        "cost_tier": FREE,          # then narrowed per-command by permissions
        "description": (
            "Run a shell command and return stdout+stderr. Use for inspection "
            "(ls, cat, grep, checkMesh, foamDictionary). Destructive commands are "
            "blocked, and invoking an OpenFOAM SOLVER here is gated exactly as "
            "run_case is -- it is not a way around the cost tiers."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The shell command"},
                "timeout_s": {"type": "integer",
                              "description": "Seconds before it is killed (default 60)"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "read_file",
        "cost_tier": FREE,
        "description": "Read a file. Long output is truncated to a temp file you can grep.",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}},
                         "required": ["path"]},
    },
    {
        "name": "write_file",
        "cost_tier": CHEAP,
        "cost_estimate": "writes a file",
        "description": "Write a file, creating parent directories as needed.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
    {
        "name": "str_replace",
        "cost_tier": CHEAP,
        "cost_estimate": "edits a file in place",
        "description": (
            "Swap exact text in a file; old_str must match exactly once. This is the "
            "right tool for ordinary dictionary edits such as changing deltaT, "
            "writeInterval or endTime in system/controlDict."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
                "allow_multi_edit": {"type": "boolean"},
            },
            "required": ["path", "old_str", "new_str"],
        },
    },
]

GENERIC_IMPLS = {
    "bash": bash,
    "read_file": read_file,
    "write_file": write_file,
    "str_replace": str_replace,
}

_LOCAL_KEYS = ("cost_tier", "cost_estimate", "alternative")

TOOLS = {**_DOMAIN_IMPLS, **GENERIC_IMPLS}

TOOL_SCHEMAS = _domain_schemas() + [
    {k: v for k, v in s.items() if k not in _LOCAL_KEYS} for s in GENERIC_SCHEMAS
]

METADATA = {
    **_domain_metadata(),
    **{s["name"]: {k: s[k] for k in _LOCAL_KEYS if k in s} for s in GENERIC_SCHEMAS},
}

# Every tool must declare a tier, or the gate would silently fall back to CHEAP
# and an expensive tool could end up merely asking.
_untiered = {n for n in TOOLS if "cost_tier" not in METADATA.get(n, {})}
assert not _untiered, f"tools with no cost_tier: {_untiered}"


def execute(block: dict, approve=None) -> str:
    """Run one tool_use block through the permission gate.

    A tool call is text the model wrote, so all of it is untrusted: the name
    may not exist, the arguments may not match the signature. Every one of
    those comes back as a string the model can read and retry. None of them is
    allowed to end the session.

    `approve` is a callable (reason) -> bool, supplied by the UI. When it is
    None the gate runs non-interactively and anything needing approval is
    refused rather than assumed.
    """
    from . import permissions

    name = block.get("name", "")
    args = block.get("input", {}) or {}

    if name not in TOOLS:
        return f"Error: no tool named '{name}'. Available: {', '.join(sorted(TOOLS))}."

    try:
        action, reason = permissions.check(name, args)
    except Exception as exc:
        return f"Error: permission check failed for {name} -- {exc}"

    if action == "deny":
        return f"Blocked: {reason}"
    if action == "ask":
        if approve is None:
            return (f"Blocked: {name} needs approval and this session is "
                    f"non-interactive.")
        if not approve(reason):
            return "The user declined this tool call."

    try:
        return TOOLS[name](**args)
    except TypeError as mismatch:
        return f"Error: wrong arguments for {name} ({mismatch})."
    except Exception as failure:
        return f"Error: {name} failed -- {type(failure).__name__}: {failure}"
