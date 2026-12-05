"""
fvsolution_norm.py

Make a tutorial's system/fvSolution writable by FullGamgConfig.write_to
(../gamg_surrogate_test/scripts/gamg_config_full.py) without changing what
the tutorial computes. write_to is deliberately left alone, because the
refinement, family and BC study results depend on its exact output.

write_to needs:
  (a) a literal `<field>` block at 4-space indent, holding tolerance and relTol;
  (b) a `<field>Final` that reaches the new settings. write_to leaves an
      existing Final block alone, so it has to inherit via `$<field>`.

Tutorials break (a) with regex keys (`"p.*"`, `"(p|pa)"`) or other
indentation, and (b) with a standalone `pFinal { solver GAMG; ... }`
(TJunction, the MPPIC cases, ...). In the second case a GAMG config would
only reach the non-final pressure solves.

normalize() rewrites only what is needed:
  - `<field>`: a literal block holding the field's EFFECTIVE entries
    (regex resolved, `$ref`s inlined). It replaces an existing literal block
    in place. Otherwise it goes just before the regex key that matched,
    which keeps it ahead of any `$` reference to that key.
  - `<field>Final`, if it is a linear solve (GAMG, or PCG etc., which the
    campaign replaces by GAMG too): becomes
    `{ $<field>; tolerance <own>; relTol <own>; }` (plus its own
    minIter/maxIter if it had them). Any other GAMG
    parameter in which Final differed from `<field>` is overridden, and
    reported in `final_overrides`, so the reference run is known to differ
    from the shipped tutorial exactly there. (The shipped setup itself is
    kept as system/fvSolution.shipped and run once per campaign as an
    anchor, see shipped_config.py.)
A file that already satisfies (a) and (b) is not touched (byte-identical).
A rewritten file loses its comments.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gamg_surrogate_test" / "scripts"))

from gamg_config_full import _block_re, fvsolution_path  # noqa: E402
from inventory import PRESSURE_SOLVERS, resolve_key, strip_comments  # noqa: E402

# entries a Final block keeps as its own: convergence controls, not GAMG settings
FINAL_OWN = ("tolerance", "relTol", "minIter", "maxIter")

KEY_RE = re.compile(r'"[^"]*"|[^\s{};"]+')


# ---------------------------------------------------------------- scanning

def _match_brace(s: str, i: int) -> int:
    """Index just past the `}` matching the `{` at s[i]."""
    depth = 0
    while i < len(s):
        depth += s[i] == "{"
        depth -= s[i] == "}"
        i += 1
        if depth == 0:
            return i
    raise ValueError("unbalanced braces")


def entries(body: str) -> list[tuple[str, str, int, int]]:
    """Top-level entries of a dict body as (kind, key, start, end):
    kind 'dict' (key { ... }), 'value' (key v...;) or 'ref' ($name;).
    For 'dict', the text between the braces is body[start:end] trimmed
    (see block_inner)."""
    out = []
    i, n = 0, len(body)
    while i < n:
        while i < n and body[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        start = i
        if body[i] == "$":
            m = re.compile(r'\$("[^"]*"|[^\s;{}]+)').match(body, i)
            i = m.end()
            out.append(("ref", m.group(1), start, i))
            continue
        if body[i] == "#":  # directive, e.g. #include: keep as a value line
            j = body.find("\n", i)
            j = n if j == -1 else j
            out.append(("value", body[i:j].strip(), start, j))
            i = j
            continue
        m = KEY_RE.match(body, i)
        if not m:
            i += 1
            continue
        key, i = m.group(0), m.end()
        while i < n and body[i] in " \t\r\n":
            i += 1
        if i < n and body[i] == "{":
            end = _match_brace(body, i)
            out.append(("dict", key, start, end))
            i = end
        else:
            depth, j = 0, i
            while j < n and not (body[j] == ";" and depth == 0):
                depth += body[j] in "({["
                depth -= body[j] in ")}]"
                j += 1
            out.append(("value", key, start, j + 1))
            i = j + 1
    return out


def block_inner(body: str, start: int, end: int) -> str:
    seg = body[start:end]
    return seg[seg.index("{") + 1: seg.rindex("}")]


def solvers_span(text: str) -> tuple[int, int]:
    """(start, end) of the solvers dict's inner text in `text`."""
    for kind, key, s, e in entries(text):
        if kind == "dict" and key == "solvers":
            seg = text[s:e]
            return s + seg.index("{") + 1, s + seg.rindex("}")
    raise ValueError("no solvers dict")


def solver_blocks(sol: str) -> dict[str, tuple[int, int]]:
    return {k: (s, e) for kind, k, s, e in entries(sol) if kind == "dict"}


def effective(sol: str, key: str, depth: int = 0) -> dict[str, str]:
    """Effective entries of solvers block `key`, `$ref`s inlined in order
    (later entries override earlier ones). Sub-dicts are kept as raw text."""
    blocks = solver_blocks(sol)
    s, e = blocks[key]
    inner = block_inner(sol, s, e)
    out: dict[str, str] = {}
    for kind, k, ks, ke in entries(inner):
        if kind == "ref":
            rk = resolve_key({b: "" for b in blocks}, k.strip('"'))
            if rk is None or depth > 8:
                raise ValueError(f"unresolved ${k} in {key}")
            out.update(effective(sol, rk, depth + 1))
        elif kind == "dict":
            out[k] = "{" + block_inner(inner, ks, ke) + "}"
        else:
            seg = inner[ks:ke].strip().rstrip(";")
            out[k] = seg[len(k):].strip()
    return out


def render(name: str, ents: dict[str, str]) -> str:
    lines = [f"    {name}", "    {"]
    for k, v in ents.items():
        if k.startswith("#"):
            lines.append(f"        {k}")
        elif v.startswith("{"):
            body = "\n".join("            " + ln.strip() for ln in v[1:-1].strip().splitlines() if ln.strip())
            lines += [f"        {k}", "        {", body, "        }"]
        else:
            lines.append(f"        {k:<25s} {v};")
    lines.append("    }")
    return "\n".join(lines)


# ---------------------------------------------------------------- main API

def _needs(text: str, field: str) -> bool:
    """True unless write_to can already handle the file."""
    if not _block_re(field).search(text):
        return True
    clean = strip_comments(text)
    a, b = solvers_span(clean)
    sol = clean[a:b]
    blocks = solver_blocks(sol)
    fk = resolve_key({k: "" for k in blocks}, field + "Final")
    if fk is None:
        return False
    eff = effective(sol, fk)
    if eff.get("solver") not in PRESSURE_SOLVERS:
        return False
    inner = block_inner(sol, *blocks[fk])
    if fk != field + "Final" or not re.search(rf"\${re.escape(field)}\s*;", inner):
        return True
    # inherits $field but sets solver settings of its own, which would
    # override whatever config is written into <field> later -- even when they
    # equal the shipped value today (windshieldCondensation/cabin:
    # `p_rghFinal { $p_rgh; smoother GaussSeidel; relTol 0; }`)
    return any(kind != "ref" and k not in FINAL_OWN for kind, k, _, _ in entries(inner))


def normalize(case_dir: str | Path, field: str, region: str | None = None) -> dict:
    """Normalise case_dir/system[/<region>]/fvSolution in place for `field`.
    Returns a report dict (also meant to be stored with the case)."""
    path = fvsolution_path(case_dir, region)
    text = path.read_text(errors="ignore")
    report = {"field": field, "region": region, "rewritten": False, "field_key_was": None,
              "final_key_was": None, "final_tuned": None, "final_overrides": {}}
    clean = strip_comments(text)
    a, b = solvers_span(clean)
    sol = clean[a:b]
    blocks = solver_blocks(sol)
    names = {k: "" for k in blocks}
    fkey = resolve_key(names, field)
    if fkey is None:
        raise ValueError(f"{path}: no solver entry matches {field}")
    finkey = resolve_key(names, field + "Final")
    report["field_key_was"], report["final_key_was"] = fkey, finkey
    eff_f = effective(sol, fkey)
    eff_fin = effective(sol, finkey) if finkey else None
    # every linear pressure solve becomes GAMG, the Final corrector included
    # (14 multiphase tutorials ship p_rgh GAMG + p_rghFinal PCG)
    report["shipped_solver"] = eff_f.get("solver")
    report["shipped_final_solver"] = eff_fin.get("solver") if eff_fin else None
    report["final_tuned"] = bool(eff_fin and eff_fin.get("solver") in PRESSURE_SOLVERS)

    if not _needs(text, field):
        return report
    if "tolerance" not in eff_f or "relTol" not in eff_f:
        raise ValueError(f"{path}: {field} lacks tolerance/relTol")

    new_f = render(field, eff_f)
    new_fin = None
    if report["final_tuned"]:
        ignore = set(FINAL_OWN)
        report["final_overrides"] = {
            k: [eff_fin.get(k), eff_f.get(k)]
            for k in sorted((set(eff_f) | set(eff_fin)) - ignore)
            if eff_fin.get(k) != eff_f.get(k)}
        new_fin = render(field + "Final", {f"${field}": "",
                                           **{k: eff_fin[k] for k in FINAL_OWN if k in eff_fin}})
        new_fin = new_fin.replace(f"        ${field:<24s} ;", f"        ${field};")

    # edits, applied back to front: (start, end, replacement). Each starts
    # at the beginning of its line, so the 4-space indent is the block's own.
    def bol(i: int) -> int:
        return sol.rfind("\n", 0, i) + 1

    pair = new_f + ("\n\n" + new_fin if new_fin else "")
    edits = []
    if fkey == field:
        s, e = blocks[fkey]
        edits.append((bol(s), e, pair))
    else:
        s, _ = blocks[fkey]
        edits.append((bol(s), bol(s), pair + "\n\n"))
    if new_fin and finkey == field + "Final":
        s, e = blocks[finkey]
        edits.append((bol(s), e, ""))
    for s, e, rep in sorted(edits, key=lambda x: x[0], reverse=True):
        sol = sol[:s] + rep + sol[e:]
    path.write_text(clean[:a] + sol + clean[b:])
    report["rewritten"] = True
    return report
