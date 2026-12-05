"""
run_case.py

Runs one (case, GAMG config) pair and extracts the cost metrics from the
solver log.

Metrics extracted, per cost_regressor_design.md ("The label"):

  p_iterations_total  - summed GAMG "No Iterations" over the whole run.
                        EXACT and deterministic: unaffected by machine
                        contention, so it is valid to collect on a busy
                        machine.
  execution_time      - OpenFOAM's own ExecutionTime (CPU-ish seconds).
  wall_time           - measured here, end to end.
  simple_iterations   - number of SIMPLE outer iterations reached.
  converged           - whether residualControl convergence was reported.

Both iteration counts and timings are recorded because they DISAGREE, and
the disagreement is itself the signal: a config with fewer, more expensive
V-cycles can lose on time while winning on iterations (measured on
pitzDaily: nPostSweeps=0 gave +36% iterations but only +5% wall clock).
Iteration counts alone would therefore optimize the wrong thing; timings
alone need a quiet machine. Logging both defers the choice to analysis.

TIMING CAVEAT: wall_time and execution_time are only trustworthy on an
otherwise-idle machine. Collect iteration counts freely; treat timings from
a contended run as indicative only.

Nothing here modifies the source case -- each run happens in its own copied
working directory so runs are independent and reproducible.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from gamg_config import GamgConfig, write_config, read_config_back
from case_provenance import read_provenance


# functionObjects that exist for post-processing and are irrelevant (and
# occasionally fatal -- squareBend's `sampled.plane1` lookup failed when the
# run was truncated) to cost measurement. Disabled per-run so they neither
# crash the run nor contribute to its measured time.
_FUNCTIONS_STANZA = re.compile(r"\nfunctions\s*\{.*?\n\}", re.S)


@dataclass
class RunResult:
    case: str
    config_label: str
    config: dict
    ok: bool
    converged: bool
    diverged: bool
    simple_iterations: int | None
    p_iterations_total: int | None
    p_iterations_mean: float | None
    execution_time: float | None
    wall_time: float
    p_solve_time: float | None      # isolated fvMatrix::solve.p totalTime
    p_solve_calls: int | None
    profiling: dict | None
    n_cells: int | None
    returncode: int
    # MPI ranks; for n_procs > 1, p_solve_time is the max over ranks of
    # fvMatrix::solve.<field> and p_solve_time_mean the mean over ranks
    n_procs: int = 1
    p_solve_time_mean: float | None = None
    # dataset metadata, NOT model features: base_case is the train/test
    # grouping key so variants of one geometry cannot straddle the split
    # 1-min load average at start/end of the run -- the timing target is
    # only meaningful on a quiet machine, so record how quiet it was
    loadavg_start: float | None = None
    loadavg_end: float | None = None
    base_case: str | None = None
    variant_axis: str | None = None
    variant_param: dict | None = None
    error: str | None = None

    def to_json(self) -> str:
        return json.dumps(self.__dict__)


_TIME_DIR = re.compile(r"\d+(\.\d+)?(e[+-]?\d+)?")


def _start_dir(case: Path, parent: Path) -> str | None:
    """The time directory a run starts from, which must survive the stale-
    result cleanup. Tutorials that map fields from another case start at a
    non-zero time (icoFoam/cavity/cavityClipped: startTime 0.5). startFrom
    latestTime -> the latest dir in `parent`; startTime -> the startTime
    entry; firstTime -> the earliest dir."""
    cd = case / "system" / "controlDict"
    if not cd.exists():
        return None
    text = re.sub(r"//[^\n]*", "", cd.read_text(errors="ignore"))
    sf = re.search(r"^\s*startFrom\s+(\w+)\s*;", text, re.M)
    sf = sf.group(1) if sf else "startTime"
    dirs = sorted((d.name for d in parent.iterdir()
                   if d.is_dir() and _TIME_DIR.fullmatch(d.name)), key=float)
    if not dirs:
        return None
    if sf == "latestTime":
        return dirs[-1]
    if sf == "firstTime":
        return dirs[0]
    st = re.search(r"^\s*startTime\s+([^;\s]+)\s*;", text, re.M)
    if st:
        try:
            return next((d for d in dirs if float(d) == float(st.group(1))), None)
        except ValueError:
            return None
    return None


def _strip_functions(case: Path) -> None:
    """Remove the `functions { ... }` stanza from controlDict for this run."""
    cd = case / "system" / "controlDict"
    if not cd.exists():
        return
    text = cd.read_text(errors="ignore")
    new = _FUNCTIONS_STANZA.sub("\n", text)
    # also drop #includeFunc lines, which pull in the same machinery
    new = re.sub(r"^\s*#includeFunc.*$", "", new, flags=re.M)
    if new != text:
        cd.write_text(new)


_PROFILING_STANZA = """
profiling
{
    active  true;
    cpuInfo true;
}
"""


def _enable_profiling(case: Path) -> None:
    """Append OpenFOAM's built-in profiling block to controlDict.

    This is what isolates PRESSURE-SOLVE time from everything else.
    `fvScalarMatrix.C:75` registers the trigger as
    `addProfiling(solve, "fvMatrix::solve.", regionName, psi_.name())`,
    i.e. named per field -- so the output contains a separate
    `fvMatrix::solve.p` timer, distinct from `.U`, `.k`, `.epsilon`.

    This matters because total wall clock badly dilutes the GAMG signal:
    measured on pitzDaily at default settings, `fvMatrix::solve.p` was
    1.12s of a 3.63s run (31%), which is why a deliberately-bad GAMG
    config moved total wall clock only 5% while moving pressure iterations
    36%. Targeting the isolated pressure-solve time removes that dilution.

    (Stock OpenFOAM functionality -- no custom solver needed for this.)
    """
    cd = case / "system" / "controlDict"
    if not cd.exists():
        return
    text = cd.read_text(errors="ignore")
    if re.search(r"^\s*profiling\s*$", text, re.M):
        return  # already present; don't double-add
    cd.write_text(text.rstrip() + "\n" + _PROFILING_STANZA)


def _read_profiling_parallel(case: Path) -> dict:
    """Profiling of a decomposed run: each processor*/ directory holds its
    own <t>/uniform/profiling. Per timer, totalTime/childTime are the MAX
    over ranks (the wall-clock-relevant one, since ranks synchronise in
    every solve) and totalTime_mean the mean. {} if any rank has none."""
    per_rank = [_read_profiling(d) for d in sorted(case.glob("processor[0-9]*"))]
    if not per_rank or not all(per_rank):
        return {}
    out: dict[str, dict] = {}
    for desc in per_rank[0]:
        vals = [r[desc] for r in per_rank if desc in r]
        tot = [v["totalTime"] for v in vals if v["totalTime"] is not None]
        child = [v["childTime"] for v in vals if v["childTime"] is not None]
        out[desc] = {
            "calls": vals[0]["calls"],
            "totalTime": max(tot) if tot else None,
            "childTime": max(child) if child else None,
            "totalTime_mean": sum(tot) / len(tot) if tot else None,
        }
    return out


def _read_profiling(case: Path) -> dict:
    """Read the latest time directory's uniform/profiling and return
    {description: {calls, totalTime, childTime}}.

    Returns {} if profiling produced nothing (e.g. the run died before the
    first write), which the caller must treat as "no timing available"
    rather than as zero time.
    """
    prof_files = sorted(
        case.glob("*/uniform/profiling"),
        key=lambda p: float(p.parent.parent.name),
    )
    if not prof_files:
        return {}
    text = prof_files[-1].read_text(errors="ignore")

    out: dict[str, dict] = {}
    for blk in re.finditer(
        r"description\s+\"([^\"]+)\";\s*"
        r"(?:.*?calls\s+(\d+);)?\s*"
        r"(?:.*?totalTime\s+([\d.eE+-]+);)?\s*"
        r"(?:.*?childTime\s+([\d.eE+-]+);)?",
        text, re.S,
    ):
        desc, calls, total, child = blk.groups()
        if desc in out:
            continue
        out[desc] = {
            "calls": int(calls) if calls else None,
            "totalTime": float(total) if total else None,
            "childTime": float(child) if child else None,
        }
    return out


def _n_cells(case: Path, mesh_root: bool = False) -> int | None:
    """Cells of case/constant/polyMesh, or of case/polyMesh if mesh_root
    (a region's mesh lives in constant/<region>/polyMesh)."""
    owner = (case if mesh_root else case / "constant") / "polyMesh" / "owner"
    if not owner.exists():
        return None
    m = re.search(r"nCells:(\d+)", owner.read_text(errors="ignore")[:2000])
    return int(m.group(1)) if m else None


def parse_log(log_text: str, field: str = "p", criterion: str = "residualControl") -> dict:
    """Extract cost metrics from a solver log.

    `field` is the pressure field (`p`, or `p_rgh` for buoyant solvers). The
    match is anchored on "Solving for <field>," so `p` cannot pick up
    `p_rgh` lines.

    `criterion` decides what `converged` means:
      residualControl  steady run: "SIMPLE solution converged" was printed
      endTime          transient run: the solver reached its final "End"
    `simple_iterations` counts "Time = " lines, i.e. time steps for a
    transient run.
    """
    p_iters = [
        int(x) for x in
        re.findall(rf"GAMG:\s+Solving for {re.escape(field)},.*?No Iterations (\d+)", log_text)
    ]

    simple_iters = len(re.findall(r"^Time = ", log_text, re.M))

    if criterion == "residualControl":
        conv = re.search(r"SIMPLE solution converged in (\d+) iterations", log_text)
    elif criterion == "endTime":
        conv = re.search(r"^End\s*$", log_text, re.M)
    else:
        raise ValueError(f"unknown criterion {criterion!r}")

    exec_times = re.findall(r"ExecutionTime = ([\d.]+) s", log_text)

    # Divergence signatures. OpenFOAM does not always exit non-zero on a
    # diverging run -- it can happily print growing residuals until endTime,
    # or bound fields repeatedly -- so these are checked explicitly rather
    # than relying on the return code.
    #
    # Each pattern below is deliberately narrow. An earlier, looser version
    # matched OpenFOAM's own startup banner
    #   "trapFpe: Floating point exception trapping enabled (FOAM_SIGFPE)"
    # and so flagged EVERY run as diverged -- including cleanly converged
    # ones. Caught by a smoke test that asserted a known-good run is not
    # diverged; worth keeping that assertion (see test_run_case.py).
    diverged = bool(
        # a real fatal error, not the "trapping enabled" notice
        re.search(r"-->\s*FOAM FATAL", log_text)
        # an actual raised FPE, not the notice that trapping is on
        or re.search(r"^Foam::sigFpe::", log_text, re.M)
        or re.search(r"Floating point exception\s*\(core dumped\)", log_text)
        # nan/inf appearing in a residual or field value. Requires the token
        # to sit next to a number-ish context so the word cannot match
        # inside an unrelated identifier or path.
        or re.search(r"(residual|Residual|min|max|average)\s*[:=]?\s*-?(nan|inf)\b",
                     log_text)
        or re.search(r"\b-?nan\b(?!\w)", log_text) and "trapping enabled" not in log_text
    )

    return {
        "p_iterations_total": sum(p_iters) if p_iters else None,
        "p_iterations_mean": (sum(p_iters) / len(p_iters)) if p_iters else None,
        "simple_iterations": simple_iters or None,
        "converged": bool(conv),
        "diverged": diverged,
        "execution_time": float(exec_times[-1]) if exec_times else None,
    }


def run_case(
    src_case: str | Path,
    work_dir: str | Path,
    cfg: GamgConfig,
    cores: str | None = None,
    nice: int = 19,
    timeout_s: int = 1800,
    solver: str = "simpleFoam",
    keep_case: bool = False,
    field: str = "p",
    criterion: str = "residualControl",
    n_procs: int = 1,
    regions: list[str] | None = None,
    strip_functions: bool = True,
) -> RunResult:
    """Copy src_case into work_dir, apply cfg, run the solver, parse metrics.

    `cores` is a taskset CPU list (e.g. "0,1,2"); None means no pinning.
    `timeout_s` bounds a pathological run -- a config that neither converges
    nor crashes would otherwise burn the full endTime.
    `field` / `criterion`: see parse_log. Non-default values need a
    FullGamgConfig (the old GamgConfig writer only knows `p`).
    `n_procs` > 1 runs `mpirun -np n_procs <solver> -parallel`, with ranks
    bound to the cores in `cores`. src_case must then already be decomposed
    (processor*/ with 0/ and constant/polyMesh): every config reuses the
    same decomposition. The GAMG settings go into the case-level
    system/fvSolution, which is what a parallel run reads.
    `regions`: a multi-region case (chtMultiRegion*): the config goes into
    system/<region>/fvSolution of every listed (fluid) region, and the cost
    is the sum over those regions of fvMatrix::solve.<region>::<field>.
    `strip_functions=False` keeps controlDict's function objects, for cases
    whose BCs or sources read their output (rhoPimpleFoam/laminar/
    sineWaveDamping: a BC looks up `UMean` from fieldAverage).
    A config with a verify() method (shipped_config.ShippedConfig) checks
    itself instead of the GAMG read-back.
    """
    if field != "p" and not hasattr(cfg, "write_to"):
        raise ValueError(f"field={field!r} needs a FullGamgConfig")
    src, work = Path(src_case), Path(work_dir)
    try:
        return _run_case(src, work, cfg, cores, nice, timeout_s, solver, field,
                         criterion, n_procs, regions, strip_functions)
    finally:
        # results (fields, time dirs) are never kept unless asked for
        if not keep_case:
            shutil.rmtree(work, ignore_errors=True)


def _run_case(src: Path, work: Path, cfg, cores, nice, timeout_s, solver, field,
              criterion, n_procs, regions, strip_functions=True) -> RunResult:
    targets = regions or [None]
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(src, work)

    # remove any previous results / dumps so parsing can't pick up stale data
    for parent in [work, *work.glob("processor[0-9]*")]:
        keep = {"0", _start_dir(work, parent)}
        for child in parent.iterdir():
            if re.fullmatch(r"\d+(\.\d+)?(e[+-]?\d+)?", child.name) and child.name not in keep:
                shutil.rmtree(child, ignore_errors=True)
    shutil.rmtree(work / "pMatrixDump", ignore_errors=True)
    for log in work.glob("log.*"):
        log.unlink()

    # some tutorials ship 0.orig/ rather than 0/ (their Allrun calls
    # restore0Dir); handle that here so the campaign does not silently skip
    # those cases -- see step0_report.md "Outstanding items"
    if not (work / "0").exists() and (work / "0.orig").exists():
        shutil.copytree(work / "0.orig", work / "0")

    if strip_functions:
        _strip_functions(work)
    _enable_profiling(work)
    # FullGamgConfig (refinement study) writes itself, including pFinal
    # and coarsestLevelCorr; the original GamgConfig goes through
    # gamg_config.write_config exactly as before
    if hasattr(cfg, "write_to"):
        for reg in targets:
            if reg is None:
                cfg.write_to(work, field=field)
            else:
                cfg.write_to(work, field=field, region=reg)
    else:
        write_config(work, cfg)

    cmd = []
    if n_procs > 1:
        if len(list(work.glob("processor[0-9]*"))) != n_procs:
            raise ValueError(f"{src}: expected {n_procs} processor dirs")
        cmd += ["nice", "-n", str(nice), "mpirun", "-np", str(n_procs)]
        if cores:
            # one rank per listed logical CPU, in order. (--cpu-set with
            # --bind-to core leaves ranks unbound on this OpenMPI 4.1.6.)
            cmd += ["--cpu-list", cores, "--bind-to", "cpu-list:ordered"]
        cmd += [solver, "-parallel"]
    else:
        if cores:
            cmd += ["taskset", "-c", cores]
        cmd += ["nice", "-n", str(nice), solver]

    env = os.environ.copy()
    log_path = work / f"log.{solver}"

    load0 = os.getloadavg()[0]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, cwd=work, env=env, capture_output=True, text=True,
            timeout=timeout_s,
        )
        wall = time.perf_counter() - t0
        log_text = proc.stdout + proc.stderr
        log_path.write_text(log_text)
        rc = proc.returncode
        err = None

        # A NEGATIVE returncode from subprocess.run means the process was
        # killed by signal `-rc` (Python's convention for Popen/run), not
        # that it exited normally with a negative status. Without this, a
        # row like {ok:false, diverged:false, error:null, returncode:-8}
        # gives no indication of what happened -- found when
        # symGaussSeidel + nCellsInCoarsestLevel=267 on backwardFacingStep2D
        # triggered OpenFOAM's own SIGFPE trap (trapFpe, enabled by default)
        # during the real BO campaign; the log showed no FOAM FATAL text at
        # all, so `diverged` correctly stayed False and the row looked
        # unexplained. This is a distinct failure mode from a clean FOAM
        # FATAL ERROR (which exits with rc>0) and from a hung/timeout run
        # (handled separately below) -- signals include SIGFPE (8), SIGSEGV
        # (11), and an OOM kill (SIGKILL, 9), each worth telling apart later.
        if rc < 0:
            import signal as _signal
            try:
                sig_name = _signal.Signals(-rc).name
            except ValueError:
                sig_name = f"signal {-rc}"
            err = f"killed by {sig_name} (returncode {rc})"
    except subprocess.TimeoutExpired as e:
        wall = time.perf_counter() - t0
        # NB: on timeout, subprocess returns stdout/stderr as BYTES even when
        # text=True was requested, so each part must be decoded individually
        # before concatenation. Concatenating them first raised
        # "can't concat str to bytes" and lost 7 of 8 runs at the largest
        # mesh size in the first scale-invariance sweep.
        def _dec(x) -> str:
            if x is None:
                return ""
            return x.decode(errors="ignore") if isinstance(x, bytes) else x

        log_text = _dec(e.stdout) + _dec(e.stderr)
        log_path.write_text(log_text)
        rc = -1
        err = f"timeout after {timeout_s}s"

    metrics = parse_log(log_text, field=field, criterion=criterion)

    # isolated pressure-solve time -- the regressor's actual target, see
    # _enable_profiling() for why total wall clock is too diluted to use
    prof = _read_profiling_parallel(work) if n_procs > 1 else _read_profiling(work)
    if regions:
        # summed over the fluid regions; a region with no timer counts as missing
        keys = [f"fvMatrix::solve.{reg}::{field}" for reg in regions]
        parts = [prof.get(k) for k in keys]
        p_solve = {} if not all(parts) else {
            "totalTime": sum(p["totalTime"] or 0 for p in parts),
            "calls": sum(p["calls"] or 0 for p in parts),
            "totalTime_mean": (sum(p.get("totalTime_mean") or 0 for p in parts)
                               if n_procs > 1 else None)}
    else:
        p_solve = prof.get(f"fvMatrix::solve.{field}", {})

    # verify the config actually landed -- guards against a silently failed
    # fvSolution rewrite producing results attributed to the wrong config
    try:
        for reg in targets:
            if hasattr(cfg, "verify"):
                bad = cfg.verify(work, field, reg)
                if bad:
                    err = (err or "") + f" {bad}"
                continue
            if hasattr(cfg, "write_to"):
                from gamg_config_full import read_back
                written = (read_back(work, field=field) if reg is None
                           else read_back(work, field=field, region=reg))
            else:
                written = read_config_back(work)
            if written.get("smoother") != cfg.smoother:
                err = (err or "") + (
                    f" config mismatch: wrote smoother={cfg.smoother} but "
                    f"fvSolution has {written.get('smoother')}"
                    + (f" (region {reg})" if reg else "")
                )
    except Exception as e:  # noqa: BLE001 - diagnostic only
        err = (err or "") + f" config readback failed: {e}"

    prov = read_provenance(src)

    result = RunResult(
        case=str(src),
        config_label=cfg.label(),
        config=cfg.as_dict(),
        ok=(rc == 0 and not metrics["diverged"] and err is None),
        converged=metrics["converged"],
        diverged=metrics["diverged"],
        simple_iterations=metrics["simple_iterations"],
        p_iterations_total=metrics["p_iterations_total"],
        p_iterations_mean=metrics["p_iterations_mean"],
        execution_time=metrics["execution_time"],
        wall_time=wall,
        p_solve_time=p_solve.get("totalTime"),
        p_solve_calls=p_solve.get("calls"),
        profiling={k: v for k, v in prof.items() if k.startswith("fvMatrix::solve.")} or None,
        n_cells=(sum(_n_cells(work / "constant" / reg, mesh_root=True) or 0 for reg in regions)
                 if regions else _n_cells(work)),
        returncode=rc,
        n_procs=n_procs,
        p_solve_time_mean=p_solve.get("totalTime_mean"),
        loadavg_start=load0,
        loadavg_end=os.getloadavg()[0],
        base_case=(prov.base_case if prov else None),
        variant_axis=(prov.axis if prov else None),
        variant_param=(prov.param if prov else None),
        error=err,
    )

    return result
