"""Slash commands. /unlock is the important one.

Expensive tools are denied outright until the user unlocks them HERE, in their
own turn, by typing the tool name. That is deliberate friction: an approval
prompt arriving right after a confident model turn ("I'll just run a quick
campaign to check") gets a reflexive yes. Typing `/unlock bo_campaign` does not
happen by accident.

The model has no route to these functions. They are dispatched from the input
line before the model is ever called.
"""
from __future__ import annotations

from . import compact as _compact
from . import permissions
from .toolset import TOOLS
from .ui import ui

HELP = """
  /unlock <tool>   allow an expensive tool for this session
  /lock <tool>     take it back
  /locks           what is currently unlocked
  /tools           every tool and its cost tier
  /ledger          recommendation ledger summary
  /compact         summarise the conversation to free context
  /clear           start over with an empty history
  /help            this
  ctrl-d           quit
"""


def handle(line: str, messages: list) -> list:
    parts = line.split()
    command, args = parts[0], parts[1:]

    if command == "/help":
        ui.console.print(HELP)

    elif command == "/tools":
        for name in sorted(TOOLS):
            tier = permissions.TIERS.get(name, "?")
            state = ""
            if tier == permissions.EXPENSIVE:
                state = " [UNLOCKED]" if name in permissions.UNLOCKED else " [locked]"
            ui.console.print(f"  {name:22} {tier}{state}")

    elif command == "/locks":
        if permissions.UNLOCKED:
            ui.console.print("  unlocked: " + ", ".join(sorted(permissions.UNLOCKED)))
        else:
            ui.console.print("  nothing unlocked; all expensive tools are denied")

    elif command == "/unlock":
        if not args:
            ui.error("usage: /unlock <tool>")
            return messages
        name = args[0]
        if permissions.TIERS.get(name) != permissions.EXPENSIVE:
            ui.error(f"{name} is not an expensive tool; nothing to unlock.")
            return messages
        cost = permissions.COST_ESTIMATE.get(name, "substantial solver time")
        ui.console.print(f"  [bold]{name}[/] costs: {cost}")
        ui.console.print("  It will still ask before each call.")
        permissions.UNLOCKED.add(name)
        ui.console.print(f"  [bold]{name} unlocked for this session.[/]")

    elif command == "/lock":
        if args:
            permissions.UNLOCKED.discard(args[0])
            ui.console.print(f"  {args[0]} locked again.")

    elif command == "/ledger":
        from accelfoam_tools.gamg import ledger_report
        ui.console.print(ledger_report())

    elif command == "/compact":
        messages = _compact.compact(messages)
        ui.note("compacted.")

    elif command == "/clear":
        messages = []
        ui.note("history cleared.")

    else:
        ui.error(f"unknown command {command}. /help for the list.")

    return messages
