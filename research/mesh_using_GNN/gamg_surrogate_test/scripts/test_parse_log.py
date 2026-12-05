"""
test_parse_log.py

Tests for run_case.parse_log, in particular the divergence detection.

Motivation: the first version of the divergence regex matched OpenFOAM's
own startup banner --

    trapFpe: Floating point exception trapping enabled (FOAM_SIGFPE)

-- and therefore flagged EVERY run as diverged, including cleanly converged
ones. That would have silently poisoned the entire dataset (every label
marked unusable) without any run visibly failing. These tests pin both
directions so that cannot regress.

Run: python3 test_parse_log.py
"""
from __future__ import annotations

import sys

from run_case import parse_log


# A trimmed but faithful excerpt of a real, cleanly-converged pitzDaily log,
# including the banner line that caused the false positive.
GOOD_LOG = """\
/*---------------------------------------------------------------------------*\\
| =========                 |                                                 |
\\*---------------------------------------------------------------------------*/
Build  : openfoam-2406
Exec   : simpleFoam
trapFpe: Floating point exception trapping enabled (FOAM_SIGFPE).
fileModificationChecking : Monitoring run-time modified files

Starting time loop

Time = 1

smoothSolver:  Solving for Ux, Initial residual = 1, Final residual = 0.0538, No Iterations 1
GAMG:  Solving for p, Initial residual = 1, Final residual = 0.0793, No Iterations 4
time step continuity errors : sum local = 0.0017, global = -1.9e-05
ExecutionTime = 0.05 s  ClockTime = 0 s

Time = 2

smoothSolver:  Solving for Ux, Initial residual = 0.226, Final residual = 0.0155, No Iterations 2
GAMG:  Solving for p, Initial residual = 0.109, Final residual = 0.0093, No Iterations 6
ExecutionTime = 0.09 s  ClockTime = 0 s

SIMPLE solution converged in 2 iterations

End
"""

# A diverging run: residuals blow up to nan. Also carries the same banner,
# so this asserts the banner is not what makes the difference.
DIVERGED_NAN_LOG = """\
Exec   : simpleFoam
trapFpe: Floating point exception trapping enabled (FOAM_SIGFPE).

Starting time loop

Time = 1

GAMG:  Solving for p, Initial residual = 1, Final residual = 0.08, No Iterations 4
ExecutionTime = 0.05 s  ClockTime = 0 s

Time = 2

GAMG:  Solving for p, Initial residual = nan, Final residual = nan, No Iterations 1000
bounding k, min: -nan max: nan average: nan
ExecutionTime = 0.11 s  ClockTime = 0 s
"""

# A run killed by a genuine fatal error.
DIVERGED_FATAL_LOG = """\
Exec   : simpleFoam
trapFpe: Floating point exception trapping enabled (FOAM_SIGFPE).

Starting time loop

Time = 1

GAMG:  Solving for p, Initial residual = 1, Final residual = 0.08, No Iterations 4
ExecutionTime = 0.05 s  ClockTime = 0 s

--> FOAM FATAL ERROR: (openfoam-2406 patch=241212)
    Maximum number of iterations exceeded
FOAM exiting
"""


def check(name: str, cond: bool) -> bool:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    return cond


# Excerpt of a real buoyantPimpleFoam log (micro-channel thermalShell,
# family_study): field p_rgh, a transient run that ends with "End" rather
# than "SIMPLE solution converged". Two time steps, trimmed to 2 PISO
# correctors each; iteration counts as in the original.
BUOYANT_LOG = """\
Build  : _9bfe8264-20241212 OPENFOAM=2406 patch=241212 version=2406
Exec   : buoyantPimpleFoam
trapFpe: Floating point exception trapping enabled (FOAM_SIGFPE).

Starting time loop

Courant Number mean: 0.105 max: 2.99
deltaT = 0.000471
Time = 0.5

PIMPLE: iteration 1
DILUPBiCGStab:  Solving for Ux, Initial residual = 5.42201e-05, Final residual = 5.56387e-08, No Iterations 2
Evolving thermalShell for region region0
DICPBiCGStab:  Solving for Ts_outerShell, Initial residual = 0.000585966, Final residual = 7.88778e-08, No Iterations 5
Ts_outerShell min/max   = (287.1 289.4)
DILUPBiCGStab:  Solving for h, Initial residual = 0.00032988, Final residual = 7.68066e-08, No Iterations 3
GAMG:  Solving for p_rgh, Initial residual = 9.68863e-05, Final residual = 9.50396e-07, No Iterations 38
GAMG:  Solving for p_rgh, Initial residual = 2.6406e-05, Final residual = 9.75961e-07, No Iterations 4
diagonal:  Solving for rho, Initial residual = 0, Final residual = 0, No Iterations 0
time step continuity errors : sum local = 4.60994e-08, global = 6.57029e-12, cumulative = 1.17405e-07
GAMG:  Solving for p_rgh, Initial residual = 1.09049e-06, Final residual = 9.96569e-07, No Iterations 1
GAMG:  Solving for p_rgh, Initial residual = 8.77775e-07, Final residual = 8.77775e-07, No Iterations 0
ExecutionTime = 89.91 s  ClockTime = 90 s

Time = 0.500471

PIMPLE: iteration 1
GAMG:  Solving for p_rgh, Initial residual = 9.1e-05, Final residual = 9.4e-07, No Iterations 37
GAMG:  Solving for p_rgh, Initial residual = 2.5e-05, Final residual = 9.7e-07, No Iterations 5
ExecutionTime = 90.05 s  ClockTime = 90 s

    min/max/integ(thermalShell) = -1079.38, 1101.19, -0.0035974
End

"""


def main() -> int:
    ok = True
    print("GOOD_LOG (cleanly converged, contains the FPE-trapping banner):")
    g = parse_log(GOOD_LOG)
    ok &= check("not flagged as diverged (the regression this guards)",
                g["diverged"] is False)
    ok &= check("converged detected", g["converged"] is True)
    ok &= check("p_iterations_total == 4 + 6 == 10",
                g["p_iterations_total"] == 10)
    ok &= check("simple_iterations == 2", g["simple_iterations"] == 2)
    ok &= check("execution_time is the LAST value (0.09)",
                g["execution_time"] == 0.09)

    print("\nDIVERGED_NAN_LOG:")
    d = parse_log(DIVERGED_NAN_LOG)
    ok &= check("flagged as diverged", d["diverged"] is True)
    ok &= check("not flagged as converged", d["converged"] is False)

    print("\nDIVERGED_FATAL_LOG:")
    f = parse_log(DIVERGED_FATAL_LOG)
    ok &= check("flagged as diverged", f["diverged"] is True)

    print("\nBUOYANT_LOG (field p_rgh, criterion endTime):")
    b = parse_log(BUOYANT_LOG, field="p_rgh", criterion="endTime")
    ok &= check("not flagged as diverged", b["diverged"] is False)
    ok &= check("reached End -> converged", b["converged"] is True)
    ok &= check("p_rgh iterations == 38+4+1+0+37+5 == 85",
                b["p_iterations_total"] == 85)
    ok &= check("time steps == 2", b["simple_iterations"] == 2)
    ok &= check("execution_time is the LAST value (90.05)",
                b["execution_time"] == 90.05)
    bp = parse_log(BUOYANT_LOG)  # defaults: field p, residualControl
    ok &= check("field p does NOT match p_rgh lines", bp["p_iterations_total"] is None)
    ok &= check("residualControl criterion: not converged", bp["converged"] is False)
    bt = parse_log(BUOYANT_LOG.replace("\nEnd\n", "\n"), field="p_rgh", criterion="endTime")
    ok &= check("truncated run (no End) -> not converged", bt["converged"] is False)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
