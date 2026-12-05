"""The AccelFOAM tool registry: schemas, implementations, and cost tiers.

Each schema carries its own `cost_tier` and `cost_estimate`. The tool knows
what it costs; a front-end decides what to do about that. This harness denies
the expensive ones until /unlock, but an MCP server or a notebook could read
the same field and make a different choice -- the metadata travels with the
tool rather than living in one consumer's policy table.

`cost_tier` values:
  free       read-only, or a forward pass over a frozen model. Milliseconds.
  cheap      seconds, or writes to the user's files.
  expensive  minutes to hours of solver time.

Schemas are the Anthropic flat form. `tool_schemas()` strips the non-standard
metadata keys before they go over the wire.
"""
from __future__ import annotations

from .case import case_status, inspect_fvsolution, prepare_case, read_case
from .expensive import bo_campaign, run_case
from .gamg import ledger_report, recommend_gamg, write_gamg_config

FREE = "free"
CHEAP = "cheap"
EXPENSIVE = "expensive"

_CASE_ARG = {
    "case_dir": {"type": "string", "description": "Path to the OpenFOAM case directory"}
}

SCHEMAS = [
    {
        "name": "recommend_gamg",
        "cost_tier": FREE,
        "description": (
            "Recommend GAMG linear-solver settings for a case, using the frozen "
            "pre-trained cost regressor. THIS IS THE ANSWER to 'optimize/tune my "
            "GAMG settings' or 'what solver settings should I use'. It costs "
            "MILLISECONDS: it scores a candidate menu against a trained model and "
            "takes the argmin. It runs no solver and no search. "
            "Requires an up-to-date pMatrixDump/ -- call prepare_case first if the "
            "case state says it is absent or stale. "
            "Returns predictions, never measurements, and may ABSTAIN to the "
            "OpenFOAM default, which is a success and must be reported as such."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                **_CASE_ARG,
                "top": {"type": "integer",
                        "description": "How many ranked candidates to show (default 5)"},
            },
            "required": ["case_dir"],
        },
    },
    {
        "name": "prepare_case",
        "cost_tier": CHEAP,
        "cost_estimate": "about half a second; runs no simulation",
        "description": (
            "Generate the pMatrixDump/ that recommend_gamg reads, by running the "
            "custom simpleFoamDump solver which assembles the pressure matrix at "
            "the initial field and then aborts. Takes about half a second and runs "
            "NO simulation. Also writes an accelfoam_provenance.json stub if the "
            "case lacks one. Safe to call repeatedly: it is a no-op when the dump "
            "is already up to date."
        ),
        "input_schema": {"type": "object", "properties": _CASE_ARG,
                         "required": ["case_dir"]},
    },
    {
        "name": "case_status",
        "cost_tier": FREE,
        "description": (
            "Report what is known about a case: whether pMatrixDump/ is present and "
            "whether it is STALE relative to the initial field and mesh, the current "
            "p solver settings, whether the case has been run, and any earlier "
            "recommendation. Free and instant. Use it when unsure of state."
        ),
        "input_schema": {"type": "object", "properties": _CASE_ARG,
                         "required": ["case_dir"]},
    },
    {
        "name": "read_case",
        "cost_tier": FREE,
        "description": (
            "Parse a case's boundary conditions, physics scalars (nu, Re) and mesh "
            "size. Read-only. Use for diagnosis-shaped questions such as 'how big is "
            "my mesh' or 'what are my boundary conditions'."
        ),
        "input_schema": {"type": "object", "properties": _CASE_ARG,
                         "required": ["case_dir"]},
    },
    {
        "name": "inspect_fvsolution",
        "cost_tier": FREE,
        "description": "Show the current p solver block from a case's system/fvSolution.",
        "input_schema": {"type": "object", "properties": _CASE_ARG,
                         "required": ["case_dir"]},
    },
    {
        "name": "write_gamg_config",
        "cost_tier": CHEAP,
        "cost_estimate": "rewrites the p block of system/fvSolution",
        "description": (
            "Write a GAMG configuration into a case's system/fvSolution p block, and "
            "verify it by reading it back. Only the p block is touched, and the "
            "case's own tolerance/relTol are preserved unless explicitly overridden. "
            "Use this to apply a recommendation after the user agrees to it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                **_CASE_ARG,
                "config_json": {
                    "type": "string",
                    "description": (
                        "JSON object of GAMG settings, e.g. "
                        '{"smoother":"DIC","agglomerator":"faceAreaPair",'
                        '"nCellsInCoarsestLevel":10}'
                    ),
                },
            },
            "required": ["case_dir", "config_json"],
        },
    },
    {
        "name": "ledger_report",
        "cost_tier": FREE,
        "description": (
            "Summarise the recommendation ledger: how many recommendations have been "
            "made, the abstention rate, how many were applied, and where a real run "
            "has closed the loop, the prediction error."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "run_case",
        "cost_tier": EXPENSIVE,
        "cost_estimate": "one full solver run -- minutes to hours depending on the case",
        "description": (
            "EXPENSIVE. Runs the OpenFOAM solver once to convergence and measures the "
            "real cost -- minutes to hours. This is a MEASUREMENT, not a way to tune "
            "settings. Do not call it to compare configurations; that is what "
            "recommend_gamg is for and it costs milliseconds."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                **_CASE_ARG,
                "config_json": {"type": "string",
                                "description": "GAMG config as JSON; omit for the default"},
                "cores": {"type": "string",
                          "description": "taskset CPU list, e.g. '0,1,2'; omit for no pinning"},
                "timeout_s": {"type": "integer",
                              "description": "Wall-clock bound (default 1800)"},
            },
            "required": ["case_dir"],
        },
    },
    {
        "name": "bo_campaign",
        "cost_tier": EXPENSIVE,
        "cost_estimate": "one solver run PER TRIAL (default 200) -- hours to days",
        "alternative": (
            "If the user asked to have their settings optimized, that is what "
            "recommend_gamg is for and it costs milliseconds -- BO is a TRAINING-time "
            "mechanism (CLAUDE.md Sec 3), not how a user's case is tuned."
        ),
        "description": (
            "EXPENSIVE. Runs a full Bayesian-optimization campaign on one case: one "
            "solver run PER TRIAL, 200 by default, so hours to days. BO is a "
            "TRAINING-TIME mechanism for generating labels offline (CLAUDE.md Sec 3). "
            "It is NOT how a user's case gets tuned. If the user asked to have their "
            "settings optimized, use recommend_gamg."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                **_CASE_ARG,
                "n_trials": {"type": "integer", "description": "BO trials (default 200)"},
                "cores": {"type": "string", "description": "taskset CPU list"},
                "timeout_s": {"type": "integer", "description": "Per-trial bound (default 900)"},
                "out": {"type": "string", "description": "Where to write the trial JSONL"},
            },
            "required": ["case_dir"],
        },
    },
]

IMPLEMENTATIONS = {
    "recommend_gamg": recommend_gamg,
    "write_gamg_config": write_gamg_config,
    "ledger_report": ledger_report,
    "prepare_case": prepare_case,
    "case_status": case_status,
    "read_case": read_case,
    "inspect_fvsolution": inspect_fvsolution,
    "run_case": run_case,
    "bo_campaign": bo_campaign,
}

# Metadata keys that are ours, not the API's.
_LOCAL_KEYS = ("cost_tier", "cost_estimate", "alternative")


def tool_schemas() -> list[dict]:
    """Wire-format schemas, with the local metadata keys stripped."""
    return [{k: v for k, v in s.items() if k not in _LOCAL_KEYS} for s in SCHEMAS]


def metadata() -> dict[str, dict]:
    """name -> {cost_tier, cost_estimate, alternative} for a front-end to gate on."""
    return {
        s["name"]: {k: s[k] for k in _LOCAL_KEYS if k in s}
        for s in SCHEMAS
    }


_missing = set(IMPLEMENTATIONS) ^ {s["name"] for s in SCHEMAS}
assert not _missing, f"schema/implementation mismatch: {_missing}"
