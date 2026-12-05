#!/usr/bin/env python3
"""
prepare_cases.py

Copies the r0.5 micro-channel thermalShell cases (one per channel shape) out
of the SHK mesh-independence study into family_study/data/<shape>_r05/,
shortened to t = 0 -> 1 s, for the GAMG geometry-family study (README.md).

The SHK directory is only read. Copied per case:
    constant/   mesh + finite-area faMesh, already built at case level
    system/
    0.orig/     run_case.py restores it to 0/, as the case's serial Allrun does

Edits to the copy's system/controlDict:
    endTime 1        (was 10)
    writeInterval 1  one write at the end; nothing in between is read
deltaT stays adjustable (maxCo 3), as shipped -- see README.md for why and
how the step count is checked instead.

CLI
---
    python prepare_cases.py            # dry run
    python prepare_cases.py --write
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path("/home/tanuj/SHK/Fluid_Mechanics/micro_channel/simulations/case_files/"
           "thermalShell/parametrization/study/03_mesh_independence")
SHAPES = {
    "nominal": "nominal_case",
    "extreme": "extreme_case",
    "case125": "case125_scaled_mdot",
    "case1": "case1_scaled_mdot",
}
LEVEL = "r0.5"
END_TIME = "1"
COPY = ["constant", "system", "0.orig"]


def set_entry(text: str, key: str, value: str) -> str:
    """Set a top-level `key value;` entry; refuse if it is not there exactly once."""
    pat = re.compile(rf"^({key}\s+)[^;]+;", re.M)
    if len(pat.findall(text)) != 1:
        raise ValueError(f"controlDict: expected exactly one top-level `{key}` entry")
    return pat.sub(rf"\g<1>{value};", text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="copy (default: dry run)")
    ap.add_argument("--shapes", nargs="*", default=list(SHAPES))
    args = ap.parse_args()

    for shape in args.shapes:
        src = SRC / SHAPES[shape] / "cases" / LEVEL
        dst = HERE / "data" / f"{shape}_r05"
        for name in COPY:
            if not (src / name).exists():
                raise FileNotFoundError(src / name)
        if not args.write:
            print(f"[dry] {src} -> {dst}")
            continue

        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for name in COPY:
            shutil.copytree(src / name, dst / name)

        cd = dst / "system" / "controlDict"
        text = cd.read_text()
        text = set_entry(text, "endTime", END_TIME)
        text = set_entry(text, "writeInterval", END_TIME)
        cd.write_text(text)

        (dst / "accelfoam_provenance.json").write_text(json.dumps({
            "base_case": shape,
            "axis": "geometry_family",
            "param": {"family": "microchannel_thermalShell", "level": LEVEL,
                      "endTime": float(END_TIME)},
            "parent": str(src),
        }, indent=2) + "\n")
        print(f"{shape}: {dst}")


if __name__ == "__main__":
    main()
