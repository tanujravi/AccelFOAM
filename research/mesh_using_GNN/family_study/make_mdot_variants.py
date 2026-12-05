#!/usr/bin/env python3
"""
make_mdot_variants.py

Mass-flow variants of the family-study cases: same mesh, same everything,
only `mdotIn` in 0.orig/flowOscillationParams changes. Tests whether the
inlet mass flow alone moves the GAMG optimum.

Why these variants: in the family campaigns, case125 and case1 ran at the
SHK study's "scaled" mass flow (proportional to fluid area), which puts
every shape at nominal's mean velocity (0.553 m/s). Their different optima
are therefore geometry at equal velocity -- unless flow rate matters. Here
the flow rate is varied on a FIXED geometry:

  nominal_r05_m<f>    nominal geometry at f x template mdot, f in
                      0.091 (case1's scaled factor), 0.3, 3.47 (case125's)
  case125_r05_mtpl    case125 geometry at the template mdot (0.29 x its
                      scaled flow, U ~ 0.16 m/s)

Not built: case1 at the template mdot. That is 11x its velocity (U ~ 6.1
m/s); at the Courant limit ~11x the steps (~40k for 0-1 s) on the most
expensive case, i.e. hours per run.

CLI
---
    python make_mdot_variants.py           # dry run
    python make_mdot_variants.py --write
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE_MDOT = 8.507e-7
VARIANTS = {
    "nominal_r05_m0.091": ("nominal_r05", 0.091 * TEMPLATE_MDOT),
    "nominal_r05_m0.3": ("nominal_r05", 0.3 * TEMPLATE_MDOT),
    "nominal_r05_m3.47": ("nominal_r05", 3.47 * TEMPLATE_MDOT),
    "case125_r05_mtpl": ("case125_r05", TEMPLATE_MDOT),
}
_MDOT = re.compile(r'"mdotIn\s*=\s*([0-9.eE+-]+)"')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    for name, (base, mdot) in VARIANTS.items():
        src, dst = HERE / "data" / base, HERE / "data" / name
        params = (src / "0.orig" / "flowOscillationParams").read_text()
        old = _MDOT.findall(params)
        if len(old) != 1:
            raise ValueError(f"{src}: expected one mdotIn entry, found {len(old)}")
        print(f"{'' if a.write else '[dry] '}{name}: {base} mdotIn {old[0]} -> {mdot:.6e} "
              f"({mdot / float(old[0]):.3f}x the base case)")
        if not a.write:
            continue
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        p = dst / "0.orig" / "flowOscillationParams"
        p.write_text(_MDOT.sub(f'"mdotIn = {mdot:.6e}"', params))
        prov = json.loads((src / "accelfoam_provenance.json").read_text())
        prov.update(axis="mdot", parent=str(src))
        prov["param"] = {**prov["param"], "mdotIn": mdot, "mdot_over_template": mdot / TEMPLATE_MDOT}
        (dst / "accelfoam_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")


if __name__ == "__main__":
    main()
