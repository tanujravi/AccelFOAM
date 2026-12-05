"""Entry point and the main loop.

Outer loop = one user turn. Inner loop = tool ping-pong until the model stops
asking for tools. The shape is the template's; the Anthropic content-block
model and two AccelFOAM-specific additions are the differences:

  case-state injection   appended at SEND time and never stored, so the cached
                         prefix stays byte-identical. This is where the stale-
                         pMatrixDump check reaches the model without the model
                         having to remember to look.

  MAX_TOOL_ITERATIONS    the template has no cap. Here a single tool call can
                         take minutes, so a runaway loop is expensive rather
                         than merely annoying.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from accelfoam_tools import casestate

from . import commands, compact, config, history, llm, prompt, session
from .prompts import system_prompt
from .toolset import TOOL_SCHEMAS, execute
from .ui import ui


def _find_case(text: str, current: str | None) -> str | None:
    """Best-effort: which case is the user talking about?

    Only used to decide what state to inject, so a wrong guess costs a few
    tokens, not correctness. Any path-like token that looks like a case wins;
    otherwise the previous case sticks, and failing that the cwd if it is one.
    """
    for token in text.replace(",", " ").split():
        candidate = Path(token.strip("'\"")).expanduser()
        if candidate.is_dir() and casestate.looks_like_case(candidate):
            return str(candidate.resolve())
    if current:
        return current
    return str(Path.cwd()) if casestate.looks_like_case(Path.cwd()) else None


def main() -> None:
    parser = argparse.ArgumentParser(prog="accelfoam")
    parser.add_argument("--case", help="case directory to start focused on")
    parser.add_argument("--debug", action="store_true", help="show raw API responses")
    cli = parser.parse_args()

    ui.banner(config.MODEL, config.missing())
    session.start()

    # A cache_control marker on the system prompt: it is ~4k chars and static,
    # so it is worth not re-reading it on every request.
    system = [{
        "type": "text",
        "text": system_prompt(),
        "cache_control": {"type": "ephemeral"},
    }]

    messages: list = []
    case_dir = cli.case or (str(Path.cwd()) if casestate.looks_like_case(Path.cwd()) else None)

    while True:                                   # ---- one user turn
        try:
            user_input = prompt.ask()
        except KeyboardInterrupt:
            break
        if not user_input:
            break

        if user_input.startswith("/"):
            messages = commands.handle(user_input, messages)
            continue

        case_dir = _find_case(user_input, case_dir)
        messages.append({"role": "user", "content": user_input})

        for _ in range(config.MAX_TOOL_ITERATIONS):
            if history.fit(messages):
                ui.note("dropped old tool output to make this request fit")

            # Injected, shown, and then deliberately NOT stored.
            state_block = casestate.render(case_dir)
            ui.case_state(state_block)
            outgoing = messages + (
                [{"role": "user", "content": state_block}] if state_block else []
            )

            try:
                with ui.working():
                    data, usage = llm.call_llm(outgoing, system, TOOL_SCHEMAS)
            except llm.LLMError as exc:
                ui.error(str(exc))
                break

            if cli.debug:
                ui.note(str(data)[:2000])

            messages.append({"role": "assistant", "content": data["content"]})
            session.save(messages)
            ui.usage(usage)

            for text in llm.text_blocks(data):
                ui.agent(text)

            tool_uses = llm.tool_uses(data)
            if not tool_uses:
                break                              # ---- termination

            results = []
            for block in tool_uses:
                result = execute(block, approve=ui.approve)
                ui.tool(block["name"], block.get("input", {}), result)
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": result,
                })
            # All results for one assistant turn go in ONE user message.
            messages.append({"role": "user", "content": results})
            session.save(messages)
        else:
            ui.error(
                f"Stopped after {config.MAX_TOOL_ITERATIONS} tool calls in one turn. "
                f"Say 'continue' if that was expected."
            )

        history.sweep()
        history.strip(messages)

        try:
            if compact.needed(usage):
                messages = compact.compact(messages)
                session.note_compaction(messages)
                ui.note("compacted the conversation to free context")
        except NameError:
            pass

    ui.summary()


if __name__ == "__main__":
    main()
