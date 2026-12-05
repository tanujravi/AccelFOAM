#!/usr/bin/env python3
"""
pair_mesh.py

Step 3 helper (application check): put the SAME mesh into both members of
an application pair, so that the application is the only difference.

    python pair_mesh.py <src_case_id> <dst_case_id>

Both cases must already be prepared (prepare.py), and both must be serial
(every Step-3 pair is). It:
  - compares the two polyMeshes (points/faces/owner/neighbour, byte-wise). If
    they are already identical, nothing is copied;
  - otherwise checks that the boundary patches agree in name and type, in
    order, since dst's 0/ fields refer to them by name; then replaces dst's
    constant/polyMesh with src's, zones and sets included;
  - records what it did in meta/<dst>/prepare.json under "paired_mesh".
"""
from __future__ import annotations

import argparse
import filecmp
import json
import re
import shutil
import sys
from pathlib import Path

MESH_FILES = ["points", "faces", "owner", "neighbour", "boundary"]


def patches(case: Path) -> list[tuple[str, str]]:
    text = (case / "constant" / "polyMesh" / "boundary").read_text(errors="ignore")
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
    body = text[text.index("(") + 1: text.rindex(")")]
    return re.findall(r"(\w+)\s*\{[^}]*?\btype\s+(\w+)\s*;", body, re.S)


def mesh_file(case: Path, name: str) -> Path:
    p = case / "constant" / "polyMesh" / name
    return p if p.exists() else p.with_suffix(".gz")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    src, dst = here / "meta" / a.src, here / "meta" / a.dst
    sc, dc = here / "data" / a.src, here / "data" / a.dst
    rep = json.loads((dst / "prepare.json").read_text())
    for root in (src, dst):
        if json.loads((root / "prepare.json").read_text()).get("n_procs", 1) != 1:
            print(f"{root.name}: parallel case, not supported", file=sys.stderr)
            return 1

    same = all(filecmp.cmp(mesh_file(sc, f), mesh_file(dc, f), shallow=False)
               for f in MESH_FILES[:4])
    info = {"src": src.name, "identical_already": same}
    if not same:
        ps, pd = patches(sc), patches(dc)
        if ps != pd:
            print(f"patch mismatch:\n  src {ps}\n  dst {pd}", file=sys.stderr)
            return 1
        shutil.rmtree(dc / "constant" / "polyMesh")
        shutil.copytree(sc / "constant" / "polyMesh", dc / "constant" / "polyMesh")
        info["patches"] = ps
        info["n_cells_was"] = rep.get("n_cells")
        rep["n_cells"] = json.loads((src / "prepare.json").read_text())["n_cells"]
    rep["paired_mesh"] = info
    (dst / "prepare.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
