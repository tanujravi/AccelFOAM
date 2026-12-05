"""Terminal rendering. Knows nothing about LLMs, providers or tools.

Trimmed from the template: no replay, no resume banner, no per-turn injection
echo. What was added is cost-aware approval -- an `ask` for an expensive tool
shows what it will cost before the prompt, because "approve? y/N" with no
number attached is how people approve things they did not mean to.
"""
from __future__ import annotations

import json

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

ACCENT = "#7aa2f7"
USER = "#9ece6a"
TOOL = "#e0af68"
MUTED = "#565f89"
ALERT = "#f7768e"

MAX_TOOL_LINES = 14


class UI:
    def __init__(self) -> None:
        self.console = Console()
        self.totals = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}

    def banner(self, model: str, problems: list[str]) -> None:
        self.console.print(
            Panel(
                Text.from_markup(
                    f"[bold {ACCENT}]AccelFOAM[/] — OpenFOAM acceleration assistant\n"
                    f"[{MUTED}]model: {model} · /help for commands · "
                    f"expensive tools are locked until /unlock[/]"
                ),
                border_style=ACCENT,
            )
        )
        for problem in problems:
            self.console.print(f"[{ALERT}]![/] {problem}")
        if problems:
            self.console.print()

    def agent(self, text: str) -> None:
        self.console.print(Markdown(text))
        self.console.print()

    def note(self, text: str) -> None:
        self.console.print(f"[{MUTED}]{text}[/]")

    def error(self, text: str) -> None:
        self.console.print(f"[{ALERT}]{text}[/]")

    def case_state(self, block: str) -> None:
        if not block:
            return
        body = block.replace("<case_state>", "").replace("</case_state>", "").strip()
        style = ALERT if "STALE" in body or "ABSENT" in body else MUTED
        self.console.print(f"[{style}]{body}[/]")

    def tool(self, name: str, args: dict, result: str) -> None:
        shown = {k: v for k, v in (args or {}).items()}
        for key, value in shown.items():
            if isinstance(value, str) and len(value) > 120:
                shown[key] = value[:120] + "…"
        header = f"{name}({json.dumps(shown, default=str)[:160]})"

        lines = (result or "").splitlines()
        body = "\n".join(lines[:MAX_TOOL_LINES])
        if len(lines) > MAX_TOOL_LINES:
            body += f"\n[{MUTED}]… {len(lines) - MAX_TOOL_LINES} more lines[/]"

        border = ALERT if result.startswith(("Blocked:", "Error:", "REFUSING")) else TOOL
        self.console.print(Panel(body or "(no output)", title=header,
                                 title_align="left", border_style=border))

    def approve(self, reason: str) -> bool:
        self.console.print(Panel(reason, title="approval needed",
                                 title_align="left", border_style=ALERT))
        try:
            answer = self.console.input(f"[{ALERT}]allow this? [y/N][/] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return answer in ("y", "yes")

    def usage(self, usage: dict) -> None:
        for key in self.totals:
            self.totals[key] += usage.get(key) or 0
        cached = usage.get("cached_tokens") or 0
        self.console.print(
            f"[{MUTED}]  {usage.get('prompt_tokens', 0)} in / "
            f"{usage.get('completion_tokens', 0)} out"
            f"{f' ({cached} cached)' if cached else ''}[/]"
        )

    def summary(self) -> None:
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_row("prompt tokens", str(self.totals["prompt_tokens"]))
        table.add_row("completion tokens", str(self.totals["completion_tokens"]))
        table.add_row("cached", str(self.totals["cached_tokens"]))
        self.console.print()
        self.console.print(Panel(table, title="session totals", title_align="left",
                                 border_style=MUTED))

    def working(self, label: str = "thinking"):
        return self.console.status(f"[{ACCENT}]{label}[/]", spinner="dots")


ui = UI()
