"""
build_dataset.py

Joins the per-case GRAPH + SCALAR features against the per-row
(config, cost) results of the BO campaign, producing the training dataset
for the cost regressor (cost_regressor_design.md).

The join is the piece TODO.md flagged as missing: nothing previously
connected a pMatrixDump/ directory to its campaign rows.

Join key and why it is safe
---------------------------
The matrix is dumped at the INITIAL FIELD, before any solve, and the GAMG
configuration only affects how the pressure system is SOLVED, never how it
is ASSEMBLED. So the matrix is a property of the case alone, not of
(case, config): ONE dump per base case is joined to all 206 of that case's
rows. This is exactly the cheap route TODO.md's "Missing piece" note
proposed as option (a).

Two consequences worth stating, since neither is obvious:

  - Graph features are CONSTANT within a case. All within-case variation in
    the target comes from the config features. A model that sees only the
    graph path therefore cannot do better than predicting each case's mean
    cost -- that is not a bug, it is the ablation the README describes, and
    it is why the scalars-only / graph-only / both comparison is the
    headline experiment rather than an afterthought.
  - With 3 base cases there are effectively 3 distinct graphs. Anything the
    graph path learns is fitted to 3 points. Leave-one-case-out is the only
    honest evaluation here (see split_leave_one_case_out below), and even
    that is n=3.

What is emitted
---------------
An .npz per base case holding the graph (node features, edge index, edge
features), plus a single rows.jsonl holding one record per campaign trial
with its config vector, target, and a pointer to its case's graph.

Feature contract follows input_map.md exactly:

  node features (7):  alpha/(alpha+1), is_inlet, is_wall, is_outlet,
                      is_symmetry, U_bc_magnitude (normalized by u_ref),
                      p_bc_fixed
  edge features (1):  A_ij, normalized per-case by mean|A_ij|
  scalars (4):        log(Re), log(nu), is_3d, log(nCells)
  config (12):        see encode_config below

`is_boundary` from build_node_bc_features is deliberately DROPPED: it is
the OR of the four role flags, so it carries no information they do not,
and a redundant input is a free way to make an ablation harder to read.

Normalization choices, and why
------------------------------
  - `A_ij / mean|A_ij|` per case, not a global scale. Absolute coefficient
    magnitude tracks cell size and nu (pitzDaily's maxAbsDiag is 4e-05,
    backwardFacingStep2D's is 2.7 -- five orders of magnitude apart), and
    that scale is already carried explicitly by log(nCells) and log(nu) in
    the scalar path. Leaving it in the edge features too would let the GNN
    key on case identity through a back door, which is precisely the
    leakage case_provenance.py exists to prevent on the split side.
  - `U_bc_magnitude / u_ref` makes the inlet flag binary-ish rather than
    encoding 10 m/s vs 44.2 m/s, which again lives in the scalar path
    (log Re). Same argument.
  - alpha/(alpha+1) is Tang et al.'s mapping, applied as-is.

CLI
---
    python build_dataset.py --out ../data/dataset
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from parse_pmatrix import load_pmatrix
from parse_case_bc import load_case_bc, build_node_bc_features
from parse_case_scalars import load_case_scalars
from case_provenance import read_provenance


# --- the campaign inventory ----------------------------------------------
# Explicit rather than globbed: a silently-picked-up stray results file would
# quietly change the dataset. `case_dir` is where the mesh and pMatrixDump
# live; `results` is the campaign jsonl whose rows all share that case.
CAMPAIGN = [
    ("../results/bo_pitzDaily.jsonl", "../data/step0_pitzDaily/case"),
    ("../results/bo_backwardFacingStep2D.jsonl", "../data/geom_backwardFacingStep2D"),
    ("../results/bo_squareBend.jsonl", "../data/step0_squareBend/case"),
]

NODE_FEATURE_NAMES = [
    "alpha_mapped", "is_inlet", "is_wall", "is_outlet", "is_symmetry",
    "U_bc_rel", "p_bc_fixed",
]
EDGE_FEATURE_NAMES = ["A_ij_rel"]
SCALAR_FEATURE_NAMES = ["log_Re", "log_nu", "is_3d", "log_nCells"]

# Config encoding. Categoricals are one-hot (no ordinal relationship between
# smoothers); integers are log- or range-scaled so no single knob dominates
# the input scale. Order is fixed here and must not be permuted -- a trained
# model's weights are positional.
SMOOTHERS = ["GaussSeidel", "symGaussSeidel", "DIC", "DICGaussSeidel", "FDIC"]
AGGLOMERATORS = ["faceAreaPair", "algebraicPair"]

CONFIG_FEATURE_NAMES = (
    [f"smoother_{s}" for s in SMOOTHERS]
    + [f"agglom_{a}" for a in AGGLOMERATORS]
    + ["log_nCellsInCoarsestLevel", "nPreSweeps", "nPostSweeps",
       "nFinestSweeps", "mergeLevels", "cacheAgglomeration",
       "interpolateCorrection"]
)


def encode_config(cfg: dict) -> np.ndarray:
    """One config dict -> fixed-length float vector.

    An unknown smoother/agglomerator raises rather than encoding as
    all-zeros: a silent all-zero one-hot would be indistinguishable from a
    legitimate row and would poison training invisibly.
    """
    smoother = cfg["smoother"]
    agglom = cfg["agglomerator"]
    if smoother not in SMOOTHERS:
        raise ValueError(f"unknown smoother {smoother!r}; extend SMOOTHERS deliberately")
    if agglom not in AGGLOMERATORS:
        raise ValueError(f"unknown agglomerator {agglom!r}; extend AGGLOMERATORS deliberately")

    vec = [1.0 if smoother == s else 0.0 for s in SMOOTHERS]
    vec += [1.0 if agglom == a else 0.0 for a in AGGLOMERATORS]
    vec += [
        math.log(cfg["nCellsInCoarsestLevel"]),
        float(cfg["nPreSweeps"]),
        float(cfg["nPostSweeps"]),
        float(cfg["nFinestSweeps"]),
        float(cfg["mergeLevels"]),
        1.0 if cfg["cacheAgglomeration"] else 0.0,
        1.0 if cfg["interpolateCorrection"] else 0.0,
    ]
    return np.array(vec, dtype=np.float32)


@dataclass
class CaseGraph:
    base_case: str
    node_features: np.ndarray    # (n_nodes, 7)
    edge_index: np.ndarray       # (2, n_edges) -- undirected, both directions
    edge_features: np.ndarray    # (n_edges, 1)
    scalars: np.ndarray          # (4,)
    meta: dict


def build_case_graph(case_dir: str | Path) -> CaseGraph:
    """Build one case's graph + scalar features from its dumped matrix and
    its case files. No solver run -- pure parsing of existing output."""
    case_dir = Path(case_dir)
    pm = load_pmatrix(case_dir / "pMatrixDump")
    bc = load_case_bc(case_dir)
    node_bc = build_node_bc_features(bc, case_dir / "constant" / "polyMesh" / "owner")
    sc = load_case_scalars(case_dir)

    # read_provenance returns None when the file is absent, and its own
    # docstring is explicit that absence must not be treated as "this is a
    # base case" -- that would silently defeat the train/test grouping.
    prov = read_provenance(case_dir)
    if prov is None:
        raise ValueError(
            f"{case_dir}: no {'accelfoam_provenance.json'} -- cannot determine "
            f"base_case, and guessing one would defeat the leakage-safe split"
        )

    if pm.n_rows != bc.n_cells:
        raise ValueError(
            f"{case_dir}: matrix has {pm.n_rows} rows but the mesh has "
            f"{bc.n_cells} cells -- the dump and the mesh are out of sync "
            f"(was the mesh rebuilt after the dump?)"
        )
    if sc.l_source == "excluded":
        raise ValueError(f"{case_dir}: excluded by length-scale rule: {sc.exclusion_reason}")

    # --- node features
    alpha = pm.alpha()
    if not np.isfinite(alpha).all():
        # isolated rows (zero off-diagonal sum) -> alpha=inf. parse_pmatrix
        # documents that the caller must handle this explicitly rather than
        # let inf/(inf+1)=nan through.
        n_bad = int((~np.isfinite(alpha)).sum())
        raise ValueError(
            f"{case_dir}: {n_bad} rows have zero off-diagonal sum (alpha=inf). "
            f"These are structurally isolated cells; the graph is malformed."
        )
    alpha_mapped = alpha / (alpha + 1.0)

    u_ref = sc.u_ref if sc.u_ref else 1.0
    node_features = np.stack([
        alpha_mapped,
        node_bc["is_inlet"],
        node_bc["is_wall"],
        node_bc["is_outlet"],
        node_bc["is_symmetry"],
        node_bc["U_bc_magnitude"] / u_ref,
        node_bc["p_bc_fixed"],
    ], axis=1).astype(np.float32)

    # --- edges: symmetric matrix -> emit both directions so message passing
    # is genuinely bidirectional (a one-directional edge list would make the
    # graph a DAG and silently halve each node's receptive field).
    owner, neigh = pm.owner, pm.neighbour
    lower = pm.upper if pm.lower is None else pm.lower
    edge_index = np.concatenate(
        [np.stack([owner, neigh]), np.stack([neigh, owner])], axis=1
    ).astype(np.int64)

    a_scale = float(np.abs(pm.upper).mean())
    if a_scale == 0.0:
        raise ValueError(f"{case_dir}: all off-diagonal coefficients are zero")
    edge_features = np.concatenate([pm.upper, lower]).reshape(-1, 1) / a_scale
    edge_features = edge_features.astype(np.float32)

    # --- scalars
    re = u_ref * _length_scale(sc) / sc.nu
    scalars = np.array([
        math.log(re),
        math.log(sc.nu),
        1.0 if sc.is_3d else 0.0,
        math.log(sc.n_cells),
    ], dtype=np.float32)

    meta = {
        "base_case": prov.base_case,
        "case_dir": str(case_dir),
        "n_cells": sc.n_cells,
        "n_internal_faces": sc.n_internal_faces,
        "nu": sc.nu,
        "u_ref": sc.u_ref,
        "l_source": sc.l_source,
        "inlet_patch": sc.inlet_patch_name,
        "is_3d": sc.is_3d,
        "Re": re,
        "A_ij_scale": a_scale,
        "variant_axis": prov.axis,
    }
    return CaseGraph(
        base_case=prov.base_case,
        node_features=node_features,
        edge_index=edge_index,
        edge_features=edge_features,
        scalars=scalars,
        meta=meta,
    )


def _length_scale(sc) -> float:
    """Reynolds length scale.

    input_map.md specifies the inlet HYDRAULIC DIAMETER 4A/P, but
    parse_case_scalars.py explicitly leaves that geometric computation
    unimplemented rather than approximating it (a wrong L silently corrupts
    every Re in the dataset). Rather than invent a value here, this uses
    L = 1.0 and records `l_source` on every row, so:

      - Re is currently U/nu, i.e. correct up to one per-case constant
      - log(Re) and log(nu) are therefore collinear with log(u_ref) rather
        than independent -- worth knowing before reading any feature
        attribution off the scalar path
      - replacing this with the real 4A/P is a one-line change once the
        geometry code exists, and every dataset built before then is
        identifiable by `l_scale_source == "unit_placeholder"` in its meta

    Flagged rather than hidden, because a plausible-looking wrong Reynolds
    number is worse than an obviously provisional one.
    """
    return 1.0


def load_campaign_rows(results_path: str | Path) -> list[dict]:
    rows = []
    with open(results_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_rows(
    campaign: list[tuple[str, str]],
    base_dir: Path,
    drop_failed: bool = False,
) -> tuple[list[dict], dict[str, CaseGraph]]:
    """Join campaign rows to case graphs.

    `drop_failed` is False by default: failed trials carry the fixed
    rel_cost=10.0 penalty from bo_campaign.py, and that penalty is real
    training signal ("this corner of the space blows up"), not noise. The
    flag exists so the effect of including them can be measured rather than
    assumed. Every row is marked `ok` either way so a consumer can filter.
    """
    graphs: dict[str, CaseGraph] = {}
    out_rows: list[dict] = []

    for results_rel, case_rel in campaign:
        results_path = (base_dir / results_rel).resolve()
        case_dir = (base_dir / case_rel).resolve()

        graph = build_case_graph(case_dir)
        if graph.base_case in graphs:
            raise ValueError(
                f"two campaigns claim base_case {graph.base_case!r} -- "
                f"the graph would be ambiguous"
            )
        graphs[graph.base_case] = graph

        rows = load_campaign_rows(results_path)
        # Every row in a campaign file must belong to the case whose graph
        # we just built. A mismatch means the inventory above is wrong and
        # the join would silently attach the wrong matrix to a cost.
        bad = {r.get("base_case") for r in rows} - {graph.base_case}
        if bad:
            raise ValueError(
                f"{results_path}: rows with base_case {bad} do not match "
                f"the graph built from {case_dir} ({graph.base_case})"
            )

        default_rows = [
            r for r in rows
            if r["ok"] and _is_default_config(r["config"])
        ]
        if not default_rows:
            raise ValueError(
                f"{results_path}: no successful default-config row -- the "
                f"relative-cost denominator is undefined for this case"
            )
        # The anchor set ran the default once; if it somehow appears more
        # than once, take the median so one anomalous timing cannot rescale
        # an entire case's targets.
        denom = float(np.median([r["p_solve_time"] for r in default_rows]))

        for r in rows:
            if drop_failed and not r["ok"]:
                continue
            p_time = r.get("p_solve_time")
            if r["ok"] and p_time is not None:
                rel_cost = p_time / denom
            else:
                # Mirror bo_campaign.py's FAILURE_PENALTY so the target
                # here matches what BO optimized against.
                rel_cost = 10.0

            out_rows.append({
                "base_case": r["base_case"],
                "config": r["config"],
                "config_vec": encode_config(r["config"]).tolist(),
                "rel_cost": rel_cost,
                "log_rel_cost": math.log(rel_cost),
                "ok": r["ok"],
                "phase": r.get("phase"),
                "trial_number": r.get("trial_number"),
                "p_solve_time": p_time,
                "default_p_solve_time": denom,
                "p_iterations_total": r.get("p_iterations_total"),
                "simple_iterations": r.get("simple_iterations"),
                "converged": r.get("converged"),
            })

    return out_rows, graphs


def _is_default_config(cfg: dict) -> bool:
    """OpenFOAM v2406's own GAMG defaults -- the relative-cost denominator.
    Mirrors gamg_config.GamgConfig's defaults; kept as an explicit literal
    so a future change to that dataclass cannot silently redefine what
    every target in an already-built dataset is relative to."""
    return (
        cfg["smoother"] == "GaussSeidel"
        and cfg["agglomerator"] == "faceAreaPair"
        and cfg["nCellsInCoarsestLevel"] == 10
        and cfg["nPreSweeps"] == 0
        and cfg["nPostSweeps"] == 2
        and cfg["nFinestSweeps"] == 2
        and cfg["mergeLevels"] == 1
        and cfg["cacheAgglomeration"] is True
        and cfg["interpolateCorrection"] is False
    )


def write_dataset(out_dir: str | Path, rows: list[dict], graphs: dict[str, CaseGraph]) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for base_case, g in graphs.items():
        np.savez_compressed(
            out / f"graph_{base_case}.npz",
            node_features=g.node_features,
            edge_index=g.edge_index,
            edge_features=g.edge_features,
            scalars=g.scalars,
        )

    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    manifest = {
        "node_feature_names": NODE_FEATURE_NAMES,
        "edge_feature_names": EDGE_FEATURE_NAMES,
        "scalar_feature_names": SCALAR_FEATURE_NAMES,
        "config_feature_names": CONFIG_FEATURE_NAMES,
        "target": "rel_cost = p_solve_time / default_p_solve_time",
        "l_scale_source": "unit_placeholder",
        "n_rows": len(rows),
        "n_failed_rows": sum(1 for r in rows if not r["ok"]),
        "cases": {bc: g.meta for bc, g in graphs.items()},
    }
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


def split_leave_one_case_out(rows: list[dict], held_out: str) -> tuple[list[dict], list[dict]]:
    """Split by BASE CASE, never by row. Splitting rows at random would put
    206 configurations of the same geometry on both sides, so the model
    would be tested on a case it had already seen -- the exact leakage
    case_provenance.py exists to prevent (cost_regressor_design.md,
    "Provenance")."""
    train = [r for r in rows if r["base_case"] != held_out]
    test = [r for r in rows if r["base_case"] == held_out]
    if not test:
        raise ValueError(f"no rows for held-out case {held_out!r}")
    return train, test


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="../data/dataset", help="output directory")
    ap.add_argument("--drop-failed", action="store_true",
                    help="exclude ok=False rows instead of keeping their penalty target")
    args = ap.parse_args()

    base_dir = Path(__file__).parent
    rows, graphs = build_rows(CAMPAIGN, base_dir, drop_failed=args.drop_failed)
    write_dataset(Path(base_dir) / args.out if not Path(args.out).is_absolute() else args.out,
                  rows, graphs)

    print(f"{len(rows)} rows, {len(graphs)} case graphs")
    for bc, g in graphs.items():
        case_rows = [r for r in rows if r["base_case"] == bc]
        costs = np.array([r["rel_cost"] for r in case_rows if r["ok"]])
        print(
            f"  {bc:24s} nodes={g.node_features.shape[0]:>7d} "
            f"edges={g.edge_index.shape[1]:>7d} rows={len(case_rows):>4d} "
            f"rel_cost min={costs.min():.3f} med={np.median(costs):.3f} "
            f"max={costs.max():.3f}"
        )


if __name__ == "__main__":
    main()
