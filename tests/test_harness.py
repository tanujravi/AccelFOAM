"""Regression tests for the harness. No API key and no solver required.

Run:  .venv/bin/python tests/test_harness.py

The guardrail tests are the important ones: they are what stands between a
misrouted request and hours of wasted compute, so they must keep passing as
tools are added.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness import permissions                                    # noqa: E402
from harness.toolset import TOOLS, TOOL_SCHEMAS, execute           # noqa: E402
import accelfoam_tools                                              # noqa: E402

FAILURES: list[str] = []


def check(label, got, want):
    if got != want:
        FAILURES.append(f"{label}: got {got!r}, want {want!r}")


def test_every_module_imports():
    """Import every module in both packages.

    Added after a stale `from . import ledger` in commands.py survived the
    suite: nothing imported agent.py, so nothing caught it. An import error
    in any module is a broken harness regardless of what else passes.
    """
    import importlib, pkgutil
    for package in ("harness", "accelfoam_tools"):
        pkg = importlib.import_module(package)
        for info in pkgutil.iter_modules(pkg.__path__):
            try:
                importlib.import_module(f"{package}.{info.name}")
            except Exception as exc:
                FAILURES.append(f"{package}.{info.name} fails to import: "
                                f"{type(exc).__name__}: {exc}")


def test_tiers():
    """Every expensive tool is denied until unlocked, and locks again."""
    permissions.UNLOCKED.clear()
    for name in ("bo_campaign", "run_case"):
        check(f"{name} tier", permissions.tier_of(name), "expensive")
        check(f"{name} locked", permissions.check(name, {})[0], "deny")
        permissions.UNLOCKED.add(name)
        check(f"{name} unlocked", permissions.check(name, {})[0], "ask")
        permissions.UNLOCKED.discard(name)
        check(f"{name} relocked", permissions.check(name, {})[0], "deny")

    check("recommend_gamg is free", permissions.check("recommend_gamg", {"case_dir": "/x"})[0], "allow")
    check("write asks", permissions.check("write_gamg_config", {"case_dir": "/x"})[0], "ask")
    check("prepare asks", permissions.check("prepare_case", {"case_dir": "/x"})[0], "ask")
    check("unknown tool defaults to ask", permissions.tier_of("no_such_tool"), "cheap")


def test_bash_rules():
    cases = [
        ("cat log", "allow"), ("ls -la", "allow"), ("checkMesh -case .", "allow"),
        ('rg "cap|max" f', "allow"), ("cat log | rg 'a|b'", "allow"),
        ("foamDictionary system/controlDict", "allow"), ("foamListTimes", "allow"),
        ("rm -rf case", "deny"), ("sudo x", "deny"), ("git push", "deny"),
        ("foamCleanTutorials", "deny"), ("cat log && rm -rf x", "deny"),
        ("simpleFoam", "ask"), ("simpleFoam -parallel", "ask"),
        ("mpirun -np 8 pimpleFoam -parallel", "ask"),
        ("/opt/of/bin/interFoam -case .", "ask"),
        ("decomposePar", "ask"), ("snappyHexMesh", "ask"),
    ]
    for command, want in cases:
        check(f"bash {command!r}", permissions.rate_bash(command)[0], want)


def test_solver_backdoor():
    """bash must not be a way around the EXPENSIVE tier."""
    permissions.UNLOCKED.clear()
    for command in ("simpleFoam", "mpirun -np 4 simpleFoam -parallel",
                    "nohup rhoCentralFoam &", "cd case && simpleFoam"):
        action, _ = permissions.check("bash", {"command": command})
        if action == "allow":
            FAILURES.append(f"solver backdoor open: {command!r} was allowed")


def test_registry_consistency():
    check("schemas match tools", {s["name"] for s in TOOL_SCHEMAS}, set(TOOLS))
    from harness.toolset import METADATA
    untiered = {n for n in TOOLS if "cost_tier" not in METADATA.get(n, {})}
    check("every tool has a tier", untiered, set())

    # The wire schemas must not leak our local metadata keys.
    leaked = {s["name"] for s in TOOL_SCHEMAS
              if {"cost_tier", "cost_estimate", "alternative"} & set(s)}
    check("no local metadata on the wire", leaked, set())

    # The domain package must stand alone.
    import subprocess, sys as _sys
    r = subprocess.run([_sys.executable, "-c",
        "import sys; sys.modules['harness']=None; "
        "import accelfoam_tools; print(len(accelfoam_tools.IMPLEMENTATIONS))"],
        capture_output=True, text=True,
        env={**__import__('os').environ,
             "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
    if r.returncode != 0:
        FAILURES.append(f"accelfoam_tools cannot import without harness: {r.stderr.strip()[:200]}")
    for schema in TOOL_SCHEMAS:
        if not schema.get("description"):
            FAILURES.append(f"{schema['name']} has no description")
        if "input_schema" not in schema:
            FAILURES.append(f"{schema['name']} has no input_schema")


def test_execute_is_total():
    """No malformed tool call may raise; everything comes back as a string."""
    permissions.UNLOCKED.clear()
    cases = [
        {"name": "nonexistent_tool", "input": {}, "id": "1"},
        {"name": "recommend_gamg", "input": {"bogus_arg": 1}, "id": "2"},
        {"name": "recommend_gamg", "input": {}, "id": "3"},
        {"name": "bo_campaign", "input": {"case_dir": "/tmp"}, "id": "4"},
        {"name": "", "input": {}, "id": "5"},
    ]
    for block in cases:
        try:
            result = execute(block, approve=lambda _: False)
        except Exception as exc:
            FAILURES.append(f"execute raised on {block['name']!r}: {exc}")
            continue
        if not isinstance(result, str):
            FAILURES.append(f"execute returned {type(result)} for {block['name']!r}")

    blocked = execute({"name": "bo_campaign", "input": {"case_dir": "/tmp"}, "id": "x"},
                      approve=lambda _: True)
    if not blocked.startswith("Blocked:"):
        FAILURES.append("locked bo_campaign was not blocked even with approval granted")
    if "/unlock bo_campaign" not in blocked:
        FAILURES.append("the refusal does not tell the user how to unlock")
    if "recommend_gamg" not in blocked:
        FAILURES.append("the refusal does not name the cheap alternative")


def test_non_interactive_refuses():
    """With no approver, anything needing approval is refused, not assumed."""
    result = execute({"name": "write_file", "input": {"path": "/tmp/x", "content": "y"},
                      "id": "1"}, approve=None)
    if not result.startswith("Blocked:"):
        FAILURES.append("non-interactive mode did not refuse a CHEAP tool")


def test_staleness():
    from accelfoam_tools import casestate
    with tempfile.TemporaryDirectory() as tmp:
        case = Path(tmp) / "c"
        (case / "system").mkdir(parents=True)
        (case / "constant").mkdir()
        (case / "0").mkdir()
        (case / "0" / "U").write_text("initial")

        check("no dump", casestate.dump_status(case)["present"], False)

        dump = case / "pMatrixDump"
        dump.mkdir()
        (dump / "diag").write_text("1 2 3")
        check("fresh dump not stale", casestate.dump_status(case)["stale"], False)

        import os, time
        time.sleep(0.01)
        os.utime(case / "0" / "U", None)
        status = casestate.dump_status(case)
        check("edited field makes it stale", status["stale"], True)
        if "0" not in status["stale_because"]:
            FAILURES.append(f"stale_because missing '0': {status['stale_because']}")

        rendered = casestate.render(case)
        if "STALE" not in rendered:
            FAILURES.append("render() does not warn about staleness")


def test_history():
    from harness import history
    long_text = "x" * (history.CAP + 5000)
    capped = history.cap(long_text)
    if len(capped) > history.CAP + 500:
        FAILURES.append("cap did not truncate")
    if "truncated" not in capped:
        FAILURES.append("cap did not say it truncated")
    history.sweep()

    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "bash", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "y" * 5000}]},
    ]
    history.strip(messages)
    stripped = messages[2]["content"][0]["content"]
    if len(stripped) > history.STUB + 100:
        FAILURES.append(f"strip left {len(stripped)} chars")


def test_compact_boundary():
    """A cut must never orphan a tool_result from its tool_use."""
    from harness import compact
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "bash", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "r"}]},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "b"},
    ]
    for start in range(len(messages)):
        index = compact.safe_boundary(messages, start)
        if index < len(messages):
            message = messages[index]
            if message.get("role") == "user" and isinstance(message.get("content"), list):
                if any(b.get("type") == "tool_result" for b in message["content"]):
                    FAILURES.append(f"safe_boundary({start})={index} orphans a tool_result")


def test_prompt_matches_gate():
    """The prompt's tier table must not drift from what is enforced."""
    from harness.prompts import system_prompt
    from harness.toolset import METADATA
    text = system_prompt()
    for name, meta in METADATA.items():
        if meta.get("cost_tier") == permissions.EXPENSIVE and f"/unlock {name}" not in text:
            FAILURES.append(f"prompt does not mention /unlock {name}")
    for phrase in ("FROZEN", "recommend_gamg", "ABSTAIN", "MILLISECONDS"):
        if phrase not in text:
            FAILURES.append(f"prompt is missing {phrase!r}")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        try:
            test()
        except Exception as exc:
            FAILURES.append(f"{test.__name__} raised {type(exc).__name__}: {exc}")

    print(f"ran {len(tests)} test groups")
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURES:")
        for failure in FAILURES:
            print("  -", failure)
        sys.exit(1)
    print("all pass")
