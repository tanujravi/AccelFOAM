"""
build_confirm_sets.py

Writes refinement_study/confirm/<mesh>.json: the candidate configs that
confirm.py re-measures on each mesh. Groups (the comparisons the study makes):

  refinement  one geometry, all un-varied meshes (both families, all levels)
  variants    one geometry/family/level: the base mesh + its jitter and
              strategy variants

A group is built only when every member has a finished campaign and clean
data (re-measured where its campaign spanned the first-night restart).
Candidates of a group = union of each member's top-K configs (clean data,
median relative cost) + the stock default; a mesh in several groups gets the
union of their sets. Sets only grow: a file is rewritten when its set gains
configs, and confirm.py then measures just the new ones.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import analyse_refinement as A
from gamg_config_full import DEFAULT_FULL_CONFIG, FullGamgConfig

STUDY = A.STUDY
TOP_K = 3


def ready(name: str) -> bool:
    logs = STUDY / "logs"
    from remeasure import restart_boundary
    clean = restart_boundary(name) == 0 or (logs / f"{name}.remeasure.done").exists()
    return (logs / f"{name}.campaign.done").exists() and clean


def main() -> None:
    names = sorted(p.name for p in (STUDY / "data").iterdir()
                   if p.is_dir() and A.MESH_RE.match(p.name))
    groups: dict[str, list[str]] = defaultdict(list)
    for n in names:
        m = A.MESH_RE.match(n)
        if not m.group("jit") and not m.group("var"):
            groups[f"refinement:{m.group('geom')}"].append(n)
        if m.group("lvl") == "1":
            groups[f"variants:{m.group('geom')}_{m.group('fam')}"].append(n)
    # variant groups only make sense with at least one variant
    groups = {g: ms for g, ms in groups.items()
              if not g.startswith("variants:") or len(ms) > 1}

    meshes = {m.name: m for m in A.load(STUDY)}
    out_dir = STUDY / "confirm"
    out_dir.mkdir(exist_ok=True)
    per_mesh: dict[str, dict[str, dict]] = defaultdict(dict)
    built = []
    for g, members in sorted(groups.items()):
        if not all(ready(n) and n in meshes for n in members):
            continue
        cand: dict[str, dict] = {}
        for n in members:
            m = meshes[n]
            for lab in sorted(m.rel, key=m.rel.get)[:TOP_K]:
                cand[lab] = m.config_of[lab]
        cand[DEFAULT_FULL_CONFIG.label()] = DEFAULT_FULL_CONFIG.as_dict()
        for n in members:
            per_mesh[n].update(cand)
        built.append((g, len(members), len(cand)))
    (out_dir / "groups.json").write_text(json.dumps(
        {g: ms for g, ms in groups.items()}, indent=1))
    for n, cand in per_mesh.items():
        f = out_dir / f"{n}.json"
        old = {FullGamgConfig(**c).label() for c in json.loads(f.read_text())} if f.exists() else set()
        if set(cand) - old:
            f.write_text(json.dumps(list(cand.values()), indent=1))
            print(f"{n}: {len(cand)} candidates ({len(set(cand) - old)} new)")
    for g, nm, nc in built:
        print(f"group {g}: {nm} meshes, {nc} candidates")


if __name__ == "__main__":
    sys.exit(main())
