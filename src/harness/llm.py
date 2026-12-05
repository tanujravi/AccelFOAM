"""The Anthropic Messages API over plain httpx. No vendor SDK.

This is the whole transport layer. It is written out by hand so there is no
question about what goes over the wire, and so the harness has no dependency
on a client library whose release cadence it does not control.

Mapping to the template this harness derives from
-------------------------------------------------
The template used the OpenAI chat-completions shape. Everything below differs
from it in a way that is easy to trip over, so the mapping is spelled out:

  template (OpenAI)                      here (Anthropic)
  ---------------------------------      --------------------------------------
  system is messages[0]                  top-level `system` parameter
  message.tool_calls[]                   content blocks with type=="tool_use"
  args are a JSON *string*               block["input"] is already a *dict*
  {"role":"tool", tool_call_id:...}      {"role":"user", content:[tool_result]}
  one tool message per result            ALL results in ONE user message
  {"type":"function","function":{...}}   flat {name, description, input_schema}
  max_tokens optional                    max_tokens REQUIRED
  no retry                               retry with backoff (see below)

The retry matters more here than in a coding agent: a turn can sit behind a
tool call that already cost real solver time, and losing it to a transient 529
would mean paying that cost twice.
"""
from __future__ import annotations

import json
import time

import httpx

from . import config


class LLMError(RuntimeError):
    """A request that could not be completed, phrased for a human."""


_RETRYABLE = {408, 409, 429, 500, 502, 503, 504, 529}


def call_llm(messages, system, tools, max_tokens=None):
    """One request. Returns (response_dict, usage_dict).

    `messages` is the stored history; `system` may be a string or a list of
    system blocks (the caller uses the list form to attach a cache_control
    marker). Nothing here mutates `messages` -- the per-turn case-state block
    is appended by the caller at send time and deliberately never stored, so
    the cached prefix stays byte-identical between turns.
    """
    if not config.API_KEY:
        raise LLMError(
            f"No API key. Put ANTHROPIC_API_KEY=... in {config.ENV_FILE} "
            f"or export it, then start again."
        )

    body = {
        "model": config.MODEL,
        "max_tokens": max_tokens or config.MAX_TOKENS,
        "messages": messages,
        "system": system,
        "tools": tools,
    }
    # api.anthropic.com wants x-api-key + a version header; OpenAI-compatible
    # gateways serving the same Messages shape (OpenRouter) want a bearer
    # token and reject the version header. config detects which.
    headers = {"content-type": "application/json"}
    if config.BEARER_AUTH:
        headers["Authorization"] = f"Bearer {config.API_KEY}"
    else:
        headers["x-api-key"] = config.API_KEY
        headers["anthropic-version"] = "2023-06-01"

    last_error = None
    for attempt in range(config.MAX_RETRIES):
        try:
            response = httpx.post(
                config.MESSAGES_URL,
                headers=headers,
                json=body,
                timeout=config.HTTP_TIMEOUT,
            )
        except httpx.RequestError as exc:
            last_error = f"network error: {exc}"
            time.sleep(min(2 ** attempt, 30))
            continue

        if response.status_code in _RETRYABLE:
            last_error = f"HTTP {response.status_code}: {response.text[:300]}"
            # Honour Retry-After when the server sends one; it knows better
            # than our backoff curve does.
            wait = response.headers.get("retry-after")
            time.sleep(float(wait) if wait and wait.isdigit() else min(2 ** attempt, 30))
            continue

        if response.status_code >= 400:
            # Not retryable -- a bad request will be bad the second time too.
            try:
                detail = response.json().get("error", {}).get("message", response.text)
            except (json.JSONDecodeError, ValueError):
                detail = response.text[:500]
            raise LLMError(f"HTTP {response.status_code} from the API: {detail}")

        data = response.json()
        raw = data.get("usage", {})
        usage = {
            "prompt_tokens": raw.get("input_tokens", 0),
            "completion_tokens": raw.get("output_tokens", 0),
            "cached_tokens": raw.get("cache_read_input_tokens"),
            "cache_write_tokens": raw.get("cache_creation_input_tokens"),
        }
        return data, usage

    raise LLMError(
        f"Gave up after {config.MAX_RETRIES} attempts. Last error -- {last_error}"
    )


def text_blocks(data) -> list[str]:
    return [b["text"] for b in data.get("content", []) if b.get("type") == "text"]


def tool_uses(data) -> list[dict]:
    return [b for b in data.get("content", []) if b.get("type") == "tool_use"]
