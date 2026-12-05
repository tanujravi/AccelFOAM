#!/usr/bin/env python3
"""
prepare.py

Step 2a of the tutorial corpus: turn one tutorial into a prepared case that
ax_batch.py / run_case.py can run with any GAMG config, and that is archived
for later feature extraction (mesh, 0/, constant/, system/).

    data/<case_id>/               the prepared case (run_case copies it per run;
                                  ax_batch/confirm use the dir name as case name)
    meta/<case_id>/prepare.json   provenance: what was done, and the choices made
    meta/<case_id>/prep_logs/     logs of the tutorial's own pre-processing

Steps:
  1. Copy the tutorial.
  2. Run its own pre-processing: Allrun (which usually calls Allrun.pre) up
     to, but not including, the first launch of the case's application. The
     stop is made by a shim executable named after the application, first
     on PATH. When Allrun reaches it, the shim records the call and kills
     Allrun's process group. Whatever the tutorial does before the solver
     (blockMesh, snappyHexMesh, setFields, potentialFoam, decomposePar, ...)
     therefore runs exactly as shipped, if/fi structure and all. A case
     without an Allrun gets blockMesh.
  3. 0.orig -> 0 if needed.
  4. fvsolution_norm.normalize(): makes the pressure block writable by
     FullGamgConfig.write_to without changing what it computes.
  5. controlDict: fields are written only at the end (writeInterval = the
     run length). Profiling, the cost measurement, is read from the LAST
     written time directory, so a final write is required; it also cuts
     disk I/O when 14 runs share the machine. The run length (startTime,
     endTime, residualControl) is left as shipped.
  6. Parallel or serial: keep the tutorial's own choice. A decomposition
     into more than MAX_PROCS ranks is redone with scotch at MAX_PROCS, so
     that a batch always holds the reference run plus at least one trial
     within 14 worker cores.

The criterion is provisional (steady + residualControl -> residualControl,
otherwise endTime). smoke.py confirms it against the shipped default.

CLI (needs the OpenFOAM environment; mesh utilities run, no flow solver):
    python prepare.py incompressible/pimpleFoam/RAS/TJunction [--cores 0-11]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from fvsolution_norm import fvsolution_path, normalize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gamg_surrogate_test" / "scripts"))
from refine_mesh import refine_blockmeshdict  # noqa: E402

HERE = Path(__file__).resolve().parent
TUT = Path(os.environ.get("FOAM_TUTORIALS", "/usr/lib/openfoam/openfoam2406/tutorials"))
MAX_PROCS = 3      # 10-core budget (2026-10-05): 9 workers -> 3 slots of 3 ranks (ref + 2 trials)
PREP_TIMEOUT = 3600

SHIM = """#!/bin/sh
# accelfoam prepare.py: the tutorial reached its solver -- stop here
echo "$0 $@" > "$PWD/.solver_reached"
kill -TERM -"$ACCELFOAM_PGID"
"""


def case_id(tut_path: str) -> str:
    return tut_path.strip("/").replace("/", "__")


def inventory_row(tut_path: str) -> dict:
    for r in csv.DictReader(open(HERE / "inventory.csv")):
        if r["path"] == tut_path:
            return r
    raise SystemExit(f"{tut_path} not in inventory.csv")


def foam_dict(path: Path, entry: str) -> str | None:
    r = subprocess.run(["foamDictionary", "-entry", entry, "-value", str(path)],
                       capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        return r.stdout.strip()
    # macros / #eval (planarContraction's endTime): expand first, then look up
    exp = path.with_name(path.name + ".expanded")
    with open(exp, "w") as f:
        subprocess.run(["foamDictionary", "-expand", str(path)], stdout=f,
                       stderr=subprocess.DEVNULL)
    r = subprocess.run(["foamDictionary", "-entry", entry, "-value", str(exp)],
                       capture_output=True, text=True)
    exp.unlink(missing_ok=True)
    if r.returncode == 0 and r.stdout.strip():
        return r.stdout.strip()
    # foamDictionary cannot parse the file at all (an `#includeFunc graphs`
    # in planarContraction's controlDict): plain top-level entry, by text
    m = re.search(rf"^{re.escape(entry)}\s+([^;{{}}]+);", path.read_text(errors="ignore"), re.M)
    return m.group(1).strip() if m else None


def foam_set(path: Path, entry: str, value: str) -> None:
    r = subprocess.run(["foamDictionary", "-entry", entry, "-set", value, str(path)],
                       capture_output=True, text=True)
    if r.returncode == 0:
        return
    # same text fallback as foam_dict, for top-level entries only
    text = path.read_text(errors="ignore")
    new, n = re.subn(rf"^({re.escape(entry)}\s+)[^;{{}}]+;", rf"\g<1>{value};", text, count=1,
                     flags=re.M)
    if n != 1:
        raise RuntimeError(f"cannot set {entry} in {path}")
    path.write_text(new)


def run_preprocessing(case: Path, app: str, cores: str, logdir: Path) -> dict:
    """Run Allrun until the application is launched. Returns what happened."""
    allrun = case / "Allrun"
    info = {"allrun": allrun.exists(), "solver_reached": False, "returncode": None,
            "wall_time": None, "steps": []}
    t0 = time.perf_counter()
    if not allrun.exists():
        r = subprocess.run(["taskset", "-c", cores, "blockMesh"], cwd=case,
                           capture_output=True, text=True)
        (case / "log.blockMesh").write_text(r.stdout + r.stderr)
        info["returncode"] = r.returncode
        info["steps"] = ["blockMesh"]
        info["solver_reached"] = r.returncode == 0  # nothing else to run
    else:
        shim_dir = case.parent / f".shim_{case.name}"
        shim_dir.mkdir(exist_ok=True)
        shim = shim_dir / app
        shim.write_text(SHIM)
        shim.chmod(0o755)
        env = os.environ.copy()
        env["PATH"] = f"{shim_dir}:{env['PATH']}"
        # the shim needs Allrun's process-group id: start a shell that
        # exports its own pid (= the new session's pgid), then execs Allrun
        wrapper = ("export ACCELFOAM_PGID=$$; exec taskset -c " + cores + " bash ./Allrun")
        proc = subprocess.Popen(["bash", "-c", wrapper], cwd=case, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=PREP_TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out, _ = proc.communicate()
            info["error"] = f"pre-processing timeout after {PREP_TIMEOUT}s"
        (logdir / "Allrun.out").write_text(out or "")
        info["returncode"] = proc.returncode
        marker = case / ".solver_reached"
        if marker.exists():
            info["solver_reached"] = True
            info["solver_call"] = marker.read_text().strip()
            marker.unlink()
        shutil.rmtree(shim_dir, ignore_errors=True)
        info["steps"] = sorted({p.name[4:] for p in case.glob("log.*")})
    info["wall_time"] = time.perf_counter() - t0
    for log in case.glob("log.*"):
        shutil.move(str(log), logdir / log.name)
    # a log of the application itself would be the shim's, if runApplication
    # created one before the kill; it is empty and misleading, drop it
    (logdir / f"log.{app}").unlink(missing_ok=True)
    return info


def parent_depth(case: Path) -> int:
    """Deepest `../` reach of the case's Allrun / Allrun.pre (0 if none)."""
    text = "\n".join(f.read_text(errors="ignore") for f in
                     (case / "Allrun.pre", case / "Allrun") if f.is_file())
    code = "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("#"))
    hits = re.findall(r"((?:\.\./)+)", code)
    return max((len(h) // 3 for h in hits), default=0)


ZERO = {"scalar": "0", "vector": "(0 0 0)", "symmTensor": "(0 0 0 0 0 0)",
        "tensor": "(0 0 0 0 0 0 0 0 0)", "sphericalTensor": "0"}


def uniformize(text: str) -> str:
    """Replace every `nonuniform List<T> [N] ( ... );` (or `N{v}`) by
    `uniform <zero>;` so a field written for the unrefined mesh can be read
    on the refined one; mapFields then overwrites the values."""
    out, i = [], 0
    pat = re.compile(r"nonuniform\s+List<(\w+)>\s*(\d*)\s*")
    while True:
        m = pat.search(text, i)
        if not m:
            out.append(text[i:])
            return "".join(out)
        out.append(text[i:m.start()])
        j = m.end()
        if j < len(text) and text[j] == "{":           # compact N{value}
            k = text.index("}", j)
            out.append(f"uniform {text[j + 1:k].strip()}")
            i = k + 1
            continue
        if text[j] != "(":
            raise ValueError(f"unexpected nonuniform list at {m.start()}")
        depth, k = 0, j
        while True:
            depth += text[k] == "("
            depth -= text[k] == ")"
            k += 1
            if depth == 0:
                break
        out.append(f"uniform {ZERO.get(m.group(1), '0')}")
        i = k


def mesh_quality(case: Path) -> dict:
    """checkMesh summary: max non-orthogonality, max skewness, failed checks."""
    r = subprocess.run(["checkMesh"], cwd=case, capture_output=True, text=True)
    t = r.stdout
    no = re.search(r"non-orthogonality Max:\s*([\d.eE+-]+)", t)
    sk = re.search(r"Max skewness = ([\d.eE+-]+)", t)
    fl = re.search(r"Failed (\d+) mesh checks", t)
    return {"max_non_ortho": float(no.group(1)) if no else None,
            "max_skewness": float(sk.group(1)) if sk else None,
            "failed_checks": int(fl.group(1)) if fl else 0}


MAX_NON_ORTHO_INCREASE = 10.0   # degrees; refineMesh on non-hex cells can wreck quality


def refine_with_refinemesh(case: Path, logdir: Path) -> dict:
    """Split every cell once (refineMesh -all: 2x per direction, in-plane only
    for 2D meshes), then map the initial fields from an unrefined copy
    (refineMesh does not map fields)."""
    src = case.parent / f".unrefined_{case.name}"
    shutil.rmtree(src, ignore_errors=True)
    shutil.copytree(case, src, symlinks=True)
    try:
        for d in case.glob("processor[0-9]*"):
            shutil.rmtree(d)
        q0 = mesh_quality(src)
        r = subprocess.run(["refineMesh", "-all", "-overwrite"], cwd=case,
                           capture_output=True, text=True)
        (logdir / "log.refineMesh").write_text(r.stdout + r.stderr)
        if r.returncode != 0:
            raise RuntimeError("refineMesh failed")
        shutil.rmtree(case / "0" / "polyMesh", ignore_errors=True)   # cellMap left by refineMesh
        q1 = mesh_quality(case)
        if q1["failed_checks"] > q0["failed_checks"] or (
                q0["max_non_ortho"] is not None and q1["max_non_ortho"] is not None
                and q1["max_non_ortho"] - q0["max_non_ortho"] > MAX_NON_ORTHO_INCREASE):
            raise RuntimeError(f"refined mesh quality degraded: {q0} -> {q1}")
        for f in (case / "0").rglob("*"):
            if f.is_file():
                t = f.read_text(errors="ignore")
                if "nonuniform" in t:
                    f.write_text(uniformize(t))
        r = subprocess.run(["mapFields", str(src), "-consistent", "-sourceTime", "latestTime"],
                           cwd=case, capture_output=True, text=True)
        (logdir / "log.mapFields").write_text(r.stdout + r.stderr)
        if r.returncode != 0:
            raise RuntimeError("mapFields failed")
        return {"before": q0, "after": q1}
    finally:
        shutil.rmtree(src, ignore_errors=True)


def n_cells(case: Path, region: str | None = None) -> int | None:
    """Cells of the case (or region) mesh; summed over processor*/ when the
    tutorial meshes in parallel and never reconstructs (airFoil2D, the
    snappyMultiRegionHeater cases)."""
    owner = case / "constant" / (region or "") / "polyMesh" / "owner"
    if not owner.exists():
        procs = sorted(case.glob("processor[0-9]*"))
        parts = [n_cells(p, region) for p in procs]
        return sum(parts) if procs and all(parts) else None
    m = re.search(r"nCells:\s*(\d+)", owner.read_text(errors="ignore")[:4000])
    return int(m.group(1)) if m else None


def set_final_write_only(case: Path) -> dict:
    cd = case / "system" / "controlDict"
    start = float(foam_dict(cd, "startTime") or 0)
    end = float(foam_dict(cd, "endTime"))
    wc = foam_dict(cd, "writeControl") or "timeStep"
    wi = foam_dict(cd, "writeInterval")
    # `adjustable` is an alias of adjustableRunTime
    new_wc = "adjustableRunTime" if wc in ("adjustable", "adjustableRunTime") else "runTime"
    span = end - start
    foam_set(cd, "writeControl", new_wc)
    foam_set(cd, "writeInterval", f"{span:.12g}")
    return {"writeControl_was": wc, "writeInterval_was": wi,
            "writeControl": new_wc, "writeInterval": span, "startTime": start, "endTime": end}


def decompose(case: Path, n: int, logdir: Path) -> None:
    for d in case.glob("processor[0-9]*"):
        shutil.rmtree(d)
    dpd = case / "system" / "decomposeParDict"
    dpd.write_text(
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class dictionary;\n"
        "    object decomposeParDict;\n}\n\n"
        f"numberOfSubdomains {n};\n\nmethod scotch;\n")
    r = subprocess.run(["decomposePar", "-force"], cwd=case, capture_output=True, text=True)
    (logdir / "log.decomposePar.accelfoam").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"decomposePar failed, see {logdir}")


def twin_route(row: dict, refine: float) -> str | None:
    """How a refined twin is built. 'blockMesh': scale the divisions, then
    the tutorial's own pre-processing runs on the fine mesh (fields come out
    right by construction). 'refineMesh': split every cell of the final mesh
    (factor 2 only) and map the initial fields across. None: not possible."""
    if refine == 1.0:
        return None
    if row.get("regions"):
        return None                       # per-region refinement not implemented
    if row["mesh_source"] == "blockMesh" and (TUT / row["path"] / "system" / "blockMeshDict").exists():
        return "blockMesh"
    return "refineMesh" if refine == 2.0 else None


def prepare(tut_path: str, out_root: Path, cores: str, refine: float = 1.0,
            twin_procs: int = 1) -> dict:
    """refine != 1 builds the refined twin <case_id>__ref<f> (see twin_route),
    decomposed with scotch into twin_procs ranks."""
    row = inventory_row(tut_path)
    app, field = row["application"], row["field"]
    cid = case_id(tut_path) + (f"__ref{refine:g}" if refine != 1.0 else "")
    route = twin_route(row, refine)
    case = out_root / "data" / cid
    root = out_root / "meta" / cid
    logdir = root / "prep_logs"
    for d in (case, root):
        if d.exists():
            shutil.rmtree(d)
    logdir.mkdir(parents=True)
    # An Allrun that reaches into sibling dirs (angledDuct: `cp -rf
    # ../common/0.orig 0`) runs in a staged copy of the needed ancestor;
    # the finished case is then moved to data/<case_id>.
    up = parent_depth(TUT / tut_path)
    stage = None
    if up:
        stage = out_root / "data" / f".stage_{cid}"
        shutil.rmtree(stage, ignore_errors=True)
        anc = Path(tut_path)
        for _ in range(up):
            anc = anc.parent
        shutil.copytree(TUT / anc, stage, symlinks=True)
        work = stage / Path(tut_path).relative_to(anc)
    else:
        shutil.copytree(TUT / tut_path, case, symlinks=True)
        work = case

    rep: dict = {"tutorial": tut_path, "case_id": cid, "application": app,
                 "field": field, "steady": row["steady"], "dim": row["dim"],
                 "status": "ok", "notes": []}
    if refine != 1.0:
        rep["refine"] = {"factor": refine, "route": route, "base_case_id": case_id(tut_path)}
        if route is None:
            rep["status"] = "no_twin"
            rep["notes"].append(f"no refinement route for factor {refine:g}")
            (root / "prepare.json").write_text(json.dumps(rep, indent=1))
            shutil.rmtree(stage or case, ignore_errors=True)
            return rep
        if route == "blockMesh":
            bm = work / "system" / "blockMeshDict"
            try:
                rep["refine"]["divisions"] = refine_blockmeshdict(bm, bm, refine)["divisions"]
            except Exception as e:  # noqa: BLE001 -- e.g. divisions from #eval
                rep["status"] = "refine_failed"
                rep["notes"].append(f"blockMeshDict divisions not scalable: {e}")
                (root / "prepare.json").write_text(json.dumps(rep, indent=1))
                shutil.rmtree(stage or case, ignore_errors=True)
                return rep
    pre = run_preprocessing(work, app, cores, logdir)
    rep["preprocessing"] = pre
    if stage is not None:
        shutil.copytree(work, case, symlinks=True)
        shutil.rmtree(stage)
        rep["notes"].append(f"Allrun uses {'../' * up}: pre-processed in a staged copy")
    if not pre["solver_reached"]:
        rep["status"] = "prep_failed"
        rep["notes"].append("Allrun ended without launching the application")
    if not (case / "0").exists() and (case / "0.orig").exists():
        shutil.copytree(case / "0.orig", case / "0")
    if rep["status"] == "ok" and route == "refineMesh":
        if n_cells(case) is None or not (case / "constant" / "polyMesh" / "owner").exists():
            rep["status"] = "refine_failed"
            rep["notes"].append("refineMesh route needs a reconstructed (case-level) mesh")
        else:
            try:
                rep["refine"]["mesh_quality"] = refine_with_refinemesh(case, logdir)
            except Exception as e:  # noqa: BLE001
                rep["status"] = "refine_failed"
                rep["notes"].append(f"refineMesh/mapFields failed: {e}")
    regions = [x for x in row.get("regions", "").split(",") if x]
    rep["regions"] = regions
    rep["n_cells"] = (sum(n_cells(case, reg) or 0 for reg in regions) or None
                      if regions else n_cells(case))
    if rep["n_cells"] is None and rep["status"] == "ok":
        rep["status"] = "prep_failed"
        rep["notes"].append("no mesh after pre-processing")
    if rep["status"] != "ok":
        (root / "prepare.json").write_text(json.dumps(rep, indent=1))
        return rep

    from inventory import solvers_dict, resolve_key, resolved_entry  # noqa: E402
    rep["fvsolution"], rep["shipped_p_block"] = [], {}
    for reg in regions or [None]:
        fvs = fvsolution_path(case, reg)
        shutil.copy(fvs, fvs.with_name("fvSolution.shipped"))   # for the shipped anchor
        sol = solvers_dict(fvs)
        key = resolve_key(sol, field)
        rep["shipped_p_block"][reg or "-"] = dict(re.findall(
            r"^\s*(\w+)\s+([^;]+);", sol.get(key, ""), re.M))
        rep["fvsolution"].append(normalize(case, field, reg))
    first = rep["fvsolution"][0]
    rep["shipped_solver"] = first["shipped_solver"]
    shipped_sm = rep["shipped_p_block"][regions[0] if regions else "-"].get("smoother")
    rep["shipped_smoother"] = shipped_sm
    # the batch reference: stock GAMG with the shipped smoother, or with stock
    # GaussSeidel where the tutorial ships PCG / PBiCGStab
    rep["default_smoother"] = shipped_sm if first["shipped_solver"] == "GAMG" and shipped_sm \
        else "GaussSeidel"
    if first["shipped_solver"] != "GAMG":
        rep["notes"].append(f"tutorial solves {field} with {first['shipped_solver']}; "
                            "switched to GAMG (shipped setup kept as an anchor)")
    stock_keys = {"solver", "smoother", "tolerance", "relTol", "preconditioner"}
    extra = sorted({k for b in rep["shipped_p_block"].values() for k in b} - stock_keys)
    if extra and first["shipped_solver"] == "GAMG":
        rep["notes"].append(f"shipped {field} block sets {extra}; the reference "
                            "run uses stock values for these (the shipped anchor does not)")
    rep["write"] = set_final_write_only(case)
    rep["criterion"] = ("residualControl" if row["steady"] == "steady"
                        and row["has_residualControl"] == "yes" else "endTime")

    procs = sorted(case.glob("processor[0-9]*"))
    if refine != 1.0:
        # a twin's ranks are chosen per case (run_corpus.py), not the tutorial's
        for d in procs:
            shutil.rmtree(d)
        if twin_procs > 1:
            decompose(case, twin_procs, logdir)
        procs = sorted(case.glob("processor[0-9]*"))
    elif procs and len(procs) > MAX_PROCS and regions:
        rep["status"] = "needs_decision"
        rep["notes"].append(f"multi-region case decomposes into {len(procs)} > {MAX_PROCS}; "
                            "per-region re-decomposition not implemented")
    elif procs and len(procs) > MAX_PROCS:
        rep["notes"].append(f"tutorial decomposes into {len(procs)}; redone with scotch "
                            f"into {MAX_PROCS}")
        decompose(case, MAX_PROCS, logdir)
        procs = sorted(case.glob("processor[0-9]*"))
    rep["n_procs"] = len(procs) or 1
    if procs:
        rep["decomposition_method"] = foam_dict(case / "system" / "decomposeParDict", "method")
    (root / "prepare.json").write_text(json.dumps(rep, indent=1))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tutorials", nargs="+", help="paths relative to $FOAM_TUTORIALS")
    ap.add_argument("--out", default=str(HERE), help="root holding data/ and meta/")
    ap.add_argument("--cores", default="0-11", help="taskset list for pre-processing")
    a = ap.parse_args()
    for t in a.tutorials:
        rep = prepare(t, Path(a.out), a.cores)
        print(json.dumps({k: rep.get(k) for k in
                          ("case_id", "status", "n_cells", "n_procs", "criterion",
                           "default_smoother", "notes")}))


if __name__ == "__main__":
    main()
