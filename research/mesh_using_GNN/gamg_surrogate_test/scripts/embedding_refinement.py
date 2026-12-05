"""
embedding_refinement.py

Does mesh refinement move the GNN case embedding itself?

The refinement study found that refinement does not move the measured GAMG
optimum, while mesh type and geometry do. CLAUDE.md Sec 4.1 therefore wants the
graph embedding to be close to resolution-invariant, with cell count carried
only by the explicit log_nCells scalar. This script measures whether the
encoder in model.py behaves that way.

Headline metric: the refinement drift ratio

    d(same geometry + mesh type, different level)
    ---------------------------------------------
    d(reference pair)

where the reference pair differs in something that DOES move the optimum:
mesh type (struct vs unstruct at the same level) or geometry. A ratio well
below 1 means refinement is small next to the differences that matter.

Three views per mesh:
  trained   deploy/model.pt's encoder: the 16-d output, plus the mean half
            and max half of the pooled vector before readout
  random    10 randomly initialised GraphEncoders, same architecture. This
            separates "features/architecture are resolution-dependent" from
            "weights fitted to 3 graphs are". Ratios are taken per seed and
            the median is reported
  raw       per-feature mean/max of node features, edge quantiles and
            boundary-cell fraction, z-scored across meshes

Plus a downstream check: the trained head's predicted ranking over
predict.menu_configs() on each mesh, with log_nCells true vs pinned to the
ladder's L1 value.

Needs ../data/embed_refine/<mesh>/pMatrixDump (dump_refinement_matrices.py).

CLI
---
    python embedding_refinement.py --json-out ../results/embedding_refinement.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from build_dataset import build_case_graph, encode_config
from model import GraphEncoder
from predict import case_tensors_from_graph, load_checkpoint, menu_configs

HERE = Path(__file__).resolve().parent
DUMPS = HERE.parent / "data" / "embed_refine"
# the 3 graphs the checkpoint was trained on, as extra reference points
TRAIN_CASES = {
    "train_pitzDaily": HERE.parent / "data" / "step0_pitzDaily" / "case",
    "train_backwardFacingStep2D": HERE.parent / "data" / "geom_backwardFacingStep2D",
    "train_squareBend": HERE.parent / "data" / "step0_squareBend" / "case",
}

REFINE_PAIRS = [
    ("pitzDaily_struct_L0", "pitzDaily_struct_L1"),
    ("pitzDaily_struct_L1", "pitzDaily_struct_L2"),
    ("pitzDaily_struct_L0", "pitzDaily_struct_L2"),
    ("pitzDaily_unstruct_L1", "pitzDaily_unstruct_L2"),
    ("squareBend_struct_L0", "squareBend_struct_L1"),
    ("squareBend_struct_L1", "squareBend_struct_L2"),
    ("squareBend_struct_L0", "squareBend_struct_L2"),
]
# interior-point jitter of the L1 meshes (refinement study Q6: does not move
# the optimum), as a second "should not matter" perturbation next to refinement
JITTER_PAIRS = [
    ("pitzDaily_struct_L1", "pitzDaily_struct_L1_j0.1s1"),
    ("pitzDaily_struct_L1", "pitzDaily_struct_L1_j0.2s1"),
    ("pitzDaily_struct_L1", "pitzDaily_struct_L1_j0.2s2"),
    ("pitzDaily_unstruct_L1", "pitzDaily_unstruct_L1_j0.1s1"),
    ("pitzDaily_unstruct_L1", "pitzDaily_unstruct_L1_j0.2s1"),
    ("pitzDaily_unstruct_L1", "pitzDaily_unstruct_L1_j0.2s2"),
    ("squareBend_struct_L1", "squareBend_struct_L1_j0.1s1"),
    ("squareBend_struct_L1", "squareBend_struct_L1_j0.2s1"),
    ("squareBend_struct_L1", "squareBend_struct_L1_j0.2s2"),
    ("squareBend_unstruct_L1", "squareBend_unstruct_L1_j0.05s1"),
    ("squareBend_unstruct_L1", "squareBend_unstruct_L1_j0.05s2"),
]
MESHTYPE_PAIRS = [
    ("pitzDaily_struct_L1", "pitzDaily_unstruct_L1"),
    ("pitzDaily_struct_L2", "pitzDaily_unstruct_L2"),
    ("squareBend_struct_L1", "squareBend_unstruct_L1"),
]
GEOMETRY_PAIRS = [
    # 2D vs 2D: the cleanest geometry contrast available
    ("pitzDaily_struct_L1", "train_backwardFacingStep2D"),
    # 2D vs 3D: geometry and dimensionality confounded
    ("pitzDaily_struct_L1", "squareBend_struct_L1"),
]
LADDER_L1 = {
    "pitzDaily_struct": "pitzDaily_struct_L1",
    "pitzDaily_unstruct": "pitzDaily_unstruct_L1",
    "squareBend_struct": "squareBend_struct_L1",
    "squareBend_unstruct": "squareBend_unstruct_L1",
}


@torch.no_grad()
def encode(enc: GraphEncoder, ct) -> dict[str, np.ndarray]:
    """GraphEncoder.forward, unrolled to also return the pooled halves."""
    h = enc.inp(ct.node_features)
    for conv in enc.convs:
        h = h + conv(h, ct.edge_index, ct.edge_features, ct.deg)
    mean, mx = h.mean(dim=0), h.max(dim=0).values
    out = enc.readout(torch.cat([mean, mx], dim=0))
    return {"emb": out.numpy(), "pool_mean": mean.numpy(), "pool_max": mx.numpy()}


def raw_summary(graph) -> np.ndarray:
    nf, ef = graph.node_features, graph.edge_features[:, 0]
    boundary = nf[:, 1:5].max(axis=1) if not np.all(nf[:, 4] == 1) else nf[:, 1:4].max(axis=1)
    parts = [nf.mean(axis=0), nf.max(axis=0),
             np.quantile(ef, [0.01, 0.1, 0.5, 0.9, 0.99]),
             [boundary.mean()]]
    return np.concatenate(parts).astype(np.float64)


RAW_NAMES = (
    [f"mean_{n}" for n in ["alpha", "inlet", "wall", "outlet", "symm", "Ubc", "pfix"]]
    + [f"max_{n}" for n in ["alpha", "inlet", "wall", "outlet", "symm", "Ubc", "pfix"]]
    + [f"Aij_q{q}" for q in ["01", "10", "50", "90", "99"]]
    + ["boundary_frac"]
)


def dist(a, b) -> float:
    return float(np.linalg.norm(a - b))


def cos(a, b) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def pair_table(vecs: dict[str, np.ndarray]) -> dict:
    """Distances for every pair group, and drift ratios vs each reference."""
    ref_mt = np.mean([dist(vecs[a], vecs[b]) for a, b in MESHTYPE_PAIRS])
    ref_geo = np.mean([dist(vecs[a], vecs[b]) for a, b in GEOMETRY_PAIRS])
    rows = []
    for kind, pairs in [("refine", REFINE_PAIRS), ("jitter", JITTER_PAIRS),
                        ("meshtype", MESHTYPE_PAIRS), ("geometry", GEOMETRY_PAIRS)]:
        for a, b in pairs:
            if a not in vecs or b not in vecs:
                continue
            d = dist(vecs[a], vecs[b])
            rows.append({"kind": kind, "a": a, "b": b, "dist": d,
                         "cos": cos(vecs[a], vecs[b]),
                         "ratio_vs_meshtype": d / ref_mt, "ratio_vs_geometry": d / ref_geo})
    return {"ref_meshtype": float(ref_mt), "ref_geometry": float(ref_geo), "pairs": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=str(HERE.parent / "deploy" / "model.pt"))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)

    cases = {p.name: p for p in sorted(DUMPS.iterdir()) if (p / "pMatrixDump").exists()}
    cases.update(TRAIN_CASES)
    graphs = {name: build_case_graph(path) for name, path in cases.items()}
    tensors = {name: case_tensors_from_graph(g) for name, g in graphs.items()}
    print("cases:", {n: g.meta["n_cells"] for n, g in graphs.items()})

    model, ckpt = load_checkpoint(args.checkpoint)
    hidden = model.encoder.convs[0].out_dim
    n_layers = len(model.encoder.convs)
    out_dim = model.encoder.out_dim

    views: dict[str, dict] = {}

    # --- trained encoder
    tr = {n: encode(model.encoder, t) for n, t in tensors.items()}
    for part in ["emb", "pool_mean", "pool_max"]:
        views[f"trained_{part}"] = pair_table({n: v[part] for n, v in tr.items()})

    # --- random encoders: per-seed tables, median ratios
    for part in ["emb", "pool_mean", "pool_max"]:
        per_seed = []
        for s in range(args.seeds):
            torch.manual_seed(1000 + s)
            enc = GraphEncoder(7, 1, hidden, n_layers, out_dim).eval()
            per_seed.append(pair_table({n: encode(enc, t)[part] for n, t in tensors.items()}))
        med = {"ref_meshtype": float(np.median([t["ref_meshtype"] for t in per_seed])),
               "ref_geometry": float(np.median([t["ref_geometry"] for t in per_seed])),
               "pairs": []}
        for i, row in enumerate(per_seed[0]["pairs"]):
            r = {"kind": row["kind"], "a": row["a"], "b": row["b"]}
            for k in ["dist", "cos", "ratio_vs_meshtype", "ratio_vs_geometry"]:
                vals = [t["pairs"][i][k] for t in per_seed]
                r[k] = float(np.median(vals))
                if k.startswith("ratio"):
                    r[k + "_range"] = [float(min(vals)), float(max(vals))]
            med["pairs"].append(r)
        views[f"random_{part}"] = med

    # --- raw feature summaries, z-scored across all meshes
    raw = {n: raw_summary(g) for n, g in graphs.items()}
    M = np.stack(list(raw.values()))
    mu, sd = M.mean(axis=0), M.std(axis=0)
    sd[sd == 0] = 1.0
    views["raw_z"] = pair_table({n: (v - mu) / sd for n, v in raw.items()})
    raw_table = {n: dict(zip(RAW_NAMES, map(float, v))) for n, v in raw.items()}

    # --- downstream: predicted ranking, true vs pinned log_nCells
    cands = menu_configs()
    X = torch.tensor(np.array([encode_config(c) for c in cands]), dtype=torch.float32)
    X = (X - ckpt["x_mean"]) / ckpt["x_std"]

    @torch.no_grad()
    def predict(ct, scalars):
        ctx = torch.cat([model.encoder(ct.node_features, ct.edge_index, ct.edge_features, ct.deg),
                         model.scalar_mlp(scalars)])
        return np.exp(model(ctx, X).numpy())

    def label(c):
        return f"{c['smoother']}/{c['agglomerator']}/c{c['nCellsInCoarsestLevel']}"

    downstream = {}
    for ladder, l1 in LADDER_L1.items():
        members = sorted(n for n in tensors if n.startswith(ladder + "_L"))
        ref_true = predict(tensors[l1], tensors[l1].scalars)
        for m in members:
            ct = tensors[m]
            pinned = ct.scalars.clone()
            pinned[3] = tensors[l1].scalars[3]           # log_nCells
            p_true, p_pin = predict(ct, ct.scalars), predict(ct, pinned)
            downstream[m] = {
                "n_cells": graphs[m].meta["n_cells"],
                "argmin_true": label(cands[int(p_true.argmin())]),
                "min_true": float(p_true.min()),
                "argmin_pinned": label(cands[int(p_pin.argmin())]),
                "min_pinned": float(p_pin.min()),
                "spearman_vs_L1_true": float(spearmanr(p_true, ref_true).statistic),
                "spearman_vs_L1_pinned": float(spearmanr(p_pin, ref_true).statistic),
            }

    # --- identity checks: same mesh as a training graph -> same embedding
    identity = {}
    for a, b in [("pitzDaily_struct_L1", "train_pitzDaily"), ("squareBend_struct_L2", "train_squareBend")]:
        if a in tr and b in tr:
            identity[f"{a} vs {b}"] = {
                "n_cells": [graphs[a].meta["n_cells"], graphs[b].meta["n_cells"]],
                "emb_dist": dist(tr[a]["emb"], tr[b]["emb"]),
                "max_abs_node_feat_diff": float(np.abs(graphs[a].node_features - graphs[b].node_features).max())
                if graphs[a].node_features.shape == graphs[b].node_features.shape else None,
            }

    # --- print
    print("\nidentity:", json.dumps(identity, indent=1))
    for vname, t in views.items():
        print(f"\n== {vname}  (ref meshtype d={t['ref_meshtype']:.4g}, ref geometry d={t['ref_geometry']:.4g})")
        for r in t["pairs"]:
            rng = r.get("ratio_vs_meshtype_range")
            rng_s = f" [{rng[0]:.2f},{rng[1]:.2f}]" if rng else ""
            print(f"  {r['kind']:8s} {r['a']:24s} {r['b']:26s} d={r['dist']:.4g} cos={r['cos']:.3f}"
                  f"  /meshtype={r['ratio_vs_meshtype']:.2f}{rng_s}  /geometry={r['ratio_vs_geometry']:.2f}")
    print("\n== downstream (trained head, menu of", len(cands), "configs)")
    for m, d in downstream.items():
        print(f"  {m:24s} n={d['n_cells']:>6}  true: {d['argmin_true']:32s} {d['min_true']:.3f} rho={d['spearman_vs_L1_true']:.3f}"
              f" | pinned: {d['argmin_pinned']:32s} {d['min_pinned']:.3f} rho={d['spearman_vs_L1_pinned']:.3f}")
    print("\n== raw features")
    keys = ["mean_alpha", "mean_wall", "mean_inlet", "boundary_frac", "Aij_q01", "Aij_q50", "Aij_q99"]
    print("  " + " ".join(f"{k:>13s}" for k in keys))
    for n, r in raw_table.items():
        print(f"  {n:28s}" + " ".join(f"{r[k]:13.4g}" for k in keys))

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"views": views, "downstream": downstream, "raw": raw_table,
                                   "identity": identity}, indent=1))
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
