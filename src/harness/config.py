"""Settings: real environment variables first, then ~/.accelfoam/env.

The env file is KEY=VALUE, one per line, # for comments. Real environment
variables win, so a one-off `MODEL=... accelfoam` overrides the file.

Unlike the template this came from, nothing here is a bare os.environ[...]
lookup -- a missing API key should be a sentence at startup, not a KeyError
traceback out of an import.
"""
from __future__ import annotations

import os
from pathlib import Path

HOME = Path.home() / ".accelfoam"

# ~/.agents/env is read as a fallback so an existing OpenRouter/DeepSeek setup
# works without being copied. ~/.accelfoam/env wins where both define a key.
ENV_FILE = HOME / "env"
FALLBACK_ENV_FILES = [ENV_FILE, Path.home() / ".agents" / "env"]

for _env_file in FALLBACK_ENV_FILES:
    if not _env_file.exists():
        continue
    for line in _env_file.read_text().splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


# --- the model -----------------------------------------------------------
# Anthropic Messages API over plain HTTP -- no vendor SDK anywhere in this
# harness (see llm.py for why the wire format is spelled out by hand).
BASE_URL = os.environ.get("BASE_URL", "https://api.anthropic.com").rstrip("/")
API_KEY = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("API_KEY", "")
MODEL = os.environ.get("MODEL", "claude-sonnet-5")

# Gateways such as OpenRouter put /v1 in BASE_URL already and authenticate with
# a bearer token; api.anthropic.com does neither. Detected rather than
# configured, so an existing ~/.agents/env works unchanged.
BEARER_AUTH = "anthropic.com" not in BASE_URL
MESSAGES_URL = (f"{BASE_URL}/messages" if BASE_URL.rstrip("/").endswith("/v1")
                else f"{BASE_URL}/v1/messages")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", 8192))

HTTP_TIMEOUT = float(os.environ.get("HTTP_TIMEOUT", 180))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", 4))

# How much room the model has, and how we spend it.
CONTEXT_WINDOW = int(os.environ.get("CONTEXT_WINDOW", 200_000))
COMPACT_AT = 0.85   # compact once the prompt crosses this much of the window
COMPACT_TO = 0.35   # and cut back to this much, so it does not retrigger soon

# A single tool call here can take minutes, so a runaway loop is expensive in
# a way it is not for a coding agent. The template has no cap at all.
MAX_TOOL_ITERATIONS = int(os.environ.get("MAX_TOOL_ITERATIONS", 25))


# --- where AccelFOAM's own code lives ------------------------------------
# The wrapped scripts use flat sibling imports (`from model import ...`), so
# they are importable only with scripts/ on sys.path. Tools do that lazily
# rather than at import time; see tools/_scripts.py.
# Domain paths (repo, scripts, checkpoint, ledger) belong to accelfoam_tools,
# not here -- the harness is not meant to know where the model lives.
SESSIONS_DIR = HOME / "sessions"


def missing() -> list[str]:
    """Configuration problems worth reporting at startup, as sentences.

    Returned rather than raised so the UI can print them all at once and, for
    the non-fatal ones, carry on -- a missing checkpoint breaks recommend_gamg
    but leaves the rest of the harness perfectly usable.
    """
    problems = []
    if not API_KEY:
        problems.append(
            f"No API key. Put API_KEY=... in {ENV_FILE} (or ~/.agents/env), "
            f"or export ANTHROPIC_API_KEY."
        )
    from accelfoam_tools.paths import problems as domain_problems
    problems.extend(domain_problems())
    return problems
