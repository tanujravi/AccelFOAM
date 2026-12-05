#!/usr/bin/env python3
"""
prepare_variants.py

Builds the pitzDaily boundary-condition variants for the BC study
(README.md). Every variant has the SAME mesh, viscosity and solver
settings; only inlet/outlet boundary conditions differ.

Sources (read only):
  steady     refinement_study/data/pitzDaily_struct_L1   simpleFoam
  transient  0/ and constant/ from the same case, system/ from the
             pimpleFoam/RAS/pitzDaily tutorial (identical blockMeshDict and
             0/ fields, so the transient case is the same mesh)

Variants
--------
  steady_U<f>      inlet U x f, f in 0.1 0.3 1 3 10
  transient_U<f>   inlet U x f, f in 0.1 0.3 1 3 5; endTime = 0.3/f and
                   initial deltaT = 1e-4/f, so every variant covers the
                   same number of flow-through times, starts at the same
                   Courant number and, at a Courant-limited deltaT, takes a
                   similar number of steps. f = 10 is NOT feasible
                   transient: the impulsive 100 m/s start (fluid at rest)
                   blows up the tutorial's PISO loop (1 outer, 2 correctors)
                   in the first steps -- Co ~11-90, deltaT collapses to
                   ~1e-33 -- with either initial deltaT. Fixing it needs
                   different solver settings or an inlet ramp, i.e. more
                   than an inlet-speed change, so it was replaced by f = 5
                   (2026-10-04).
  transient_osc<A> inlet U = (10 + A sin(2 pi t / 0.1)) m/s, A in 5 15;
                   endTime 0.3 = 3 periods. A=5: +-50 %, never reverses.
                   A=15: the inlet flow reverses each period, as in the
                   micro-channel.

Inlet turbulence follows the inlet speed at constant intensity and length
scale: k x f^2, epsilon x f^3 (the oscillating variants keep the base k,
epsilon, since the speed varies in time).

Transient outlet: U, k, epsilon use inletOutlet in ALL transient variants
(not only the oscillating ones), so the steady-inlet and oscillating
variants differ in the inlet alone. inletOutlet equals zeroGradient while
the flow leaves; it only matters when it re-enters.

CLI
---
    python prepare_variants.py           # dry run
    python prepare_variants.py --write
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "refinement_study" / "data" / "pitzDaily_struct_L1"
TUT = Path("/usr/lib/openfoam/openfoam2406/tutorials/incompressible/pimpleFoam/RAS/pitzDaily")

FACTORS = [0.1, 0.3, 1, 3, 10]            # steady
T_FACTORS = [0.1, 0.3, 1, 3, 5]           # transient, see docstring
DT0 = 1e-4                                # tutorial's initial deltaT at f = 1
OSC_AMPLITUDES = [5, 15]
OSC_PERIOD = 0.1
U0, K0, EPS0 = 10.0, 0.375, 14.855
T_END0 = 0.3


def _fmt(x: float) -> str:
    return f"{x:.6g}"


def patch_block(text: str, patch: str, new_body: str) -> str:
    """Replace the body of boundaryField/<patch> { ... } (4-space indent)."""
    pat = re.compile(rf"(\n    {patch}\s*\n    \{{)(.*?)(\n    \}})", re.S)
    if len(pat.findall(text)) != 1:
        raise ValueError(f"expected exactly one `{patch}` block")
    return pat.sub(lambda m: m.group(1) + "\n" + new_body + m.group(3), text)


def set_top(text: str, key: str, value: str) -> str:
    pat = re.compile(rf"^({key}\s+)[^;]+;", re.M)
    if len(pat.findall(text)) != 1:
        raise ValueError(f"controlDict: expected one `{key}`")
    return pat.sub(rf"\g<1>{value};", text)


def fixed(value: str) -> str:
    return f"        type            fixedValue;\n        value           uniform {value};"


def inlet_outlet(inlet_value: str) -> str:
    return (f"        type            inletOutlet;\n        inletValue      uniform {inlet_value};\n"
            f"        value           uniform {inlet_value};")


def osc_inlet(amp: float) -> str:
    return ("        type            uniformFixedValue;\n"
            "        uniformValue\n        {\n"
            "            type        sine;\n"
            f"            period      {_fmt(OSC_PERIOD)};\n"
            f"            scale       ({_fmt(amp)} 0 0);\n"
            f"            level       ({_fmt(U0)} 0 0);\n"
            "        }")


def make(name: str, kind: str, factor: float | None, amp: float | None, write: bool) -> None:
    dst = HERE / "data" / name
    print(f"{'' if write else '[dry] '}{name}: {kind} factor={factor} amp={amp}")
    if not write:
        return
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.copytree(BASE / "0", dst / "0")
    shutil.copytree(BASE / "constant", dst / "constant")
    shutil.copytree((BASE if kind == "steady" else TUT) / "system", dst / "system")

    f = factor if factor is not None else 1.0
    u = dst / "0" / "U"
    t = u.read_text()
    t = patch_block(t, "inlet", osc_inlet(amp) if amp is not None else fixed(f"({_fmt(U0 * f)} 0 0)"))
    if kind == "transient":
        t = patch_block(t, "outlet", inlet_outlet("(0 0 0)"))
    u.write_text(t)
    for field, base, power in (("k", K0, 2), ("epsilon", EPS0, 3)):
        p = dst / "0" / field
        val = base * (f ** power if amp is None else 1.0)
        t = patch_block(p.read_text(), "inlet", fixed(_fmt(val)))
        if kind == "transient":
            t = patch_block(t, "outlet", inlet_outlet(_fmt(val)))
        p.write_text(t)

    if kind == "transient":
        cd = dst / "system" / "controlDict"
        t_end = T_END0 / f if amp is None else T_END0
        t = set_top(cd.read_text(), "endTime", _fmt(t_end))
        t = set_top(t, "writeInterval", _fmt(t_end))   # one write, at the end
        t = set_top(t, "deltaT", _fmt(DT0 / f if amp is None else DT0))
        cd.write_text(t)

    (dst / "accelfoam_provenance.json").write_text(json.dumps({
        "base_case": "pitzDaily",
        "axis": "bc_inlet",
        "param": {"solver": "simpleFoam" if kind == "steady" else "pimpleFoam",
                  "inlet_factor": factor, "osc_amplitude": amp,
                  "osc_period": OSC_PERIOD if amp is not None else None},
        "parent": str(BASE),
    }, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    for f in FACTORS:
        make(f"steady_U{_fmt(f)}", "steady", f, None, a.write)
    for f in T_FACTORS:
        make(f"transient_U{_fmt(f)}", "transient", f, None, a.write)
    for amp in OSC_AMPLITUDES:
        make(f"transient_osc{_fmt(amp)}", "transient", None, amp, a.write)


if __name__ == "__main__":
    main()
