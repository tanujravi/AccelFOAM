"""
predict.py

Loads deploy/model.pt (train_deployable.py's checkpoint) and scores GAMG
configurations for a case that already has a pMatrixDump/ (see
solver/simpleFoamDump). This is the inference half of
cost_regressor_design.md's "Inference" section -- argmin over the model,
not a solver run, so it stays inside CLAUDE.md Sec 3.

CLAUDE.md Sec 3.1 floor, applied here (mitigation 3 of
cost_regressor_design.md's argmin-exploit list): the default config is
always included as a candidate, and the recommendation only overrides the
default if the model predicts it strictly better. This is a real safety
rule, not a formality -- see model_report.md for a smoke run where an
undertrained checkpoint DID violate this before the fix was in place.

Candidate set (mitigation 1): defaults to a fixed menu of configs actually
seen during training (menu_configs() below, drawn from GamgConfig's search
space in gamg_config.py) rather than the full continuous space, since the
model has never been asked to extrapolate outside training-adjacent
configs and mitigation 1 explicitly recommends restricting to that.

CLI
---
    python predict.py --case /path/to/case --checkpoint ../deploy/model.pt
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from model import CostRegressor
from build_dataset import build_case_graph, encode_config, _is_default_config
from gamg_config import GamgConfig, SMOOTHERS, AGGLOMERATORS, N_CELLS_IN_COARSEST


def menu_configs() -> list[dict]:
    """A modest, training-adjacent candidate menu: every smoother x
    coarsest-level combination at the default sweep/merge/cache settings,
    plus the default itself. NOT the full GAMG space -- see
    cost_regressor_design.md's "restrict the argmin to a sane candidate
    set" mitigation. Extend deliberately, not by widening ranges blindly.
    """
    base = GamgConfig()
    configs = [base.as_dict()]
    for smoother, agglom, coarsest in product(SMOOTHERS, AGGLOMERATORS, N_CELLS_IN_COARSEST):
        cfg = GamgConfig(smoother=smoother, agglomerator=agglom, nCellsInCoarsestLevel=coarsest)
        d = cfg.as_dict()
        if d not in configs:
            configs.append(d)
    return configs


def load_checkpoint(path: str | Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = CostRegressor(**ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def case_tensors_from_graph(graph, edge_dtype=torch.float32):
    """Adapt build_dataset.CaseGraph (numpy) into the torch tensors
    model.CaseTensors expects, without going through an npz round-trip --
    this is a live case being scored, not a stored dataset entry."""
    from model import CaseTensors
    edge_index = torch.from_numpy(graph.edge_index).long()
    n_nodes = graph.node_features.shape[0]
    deg = torch.zeros(n_nodes, dtype=torch.float32)
    deg.index_add_(0, edge_index[1], torch.ones(edge_index.shape[1]))
    return CaseTensors(
        base_case=graph.base_case,
        node_features=torch.from_numpy(graph.node_features).float(),
        edge_index=edge_index,
        edge_features=torch.from_numpy(graph.edge_features).float(),
        scalars=torch.from_numpy(graph.scalars).float(),
        deg=deg,
    )


def recommend(case_dir: str | Path, checkpoint_path: str | Path, candidates: list[dict] | None = None):
    model, ckpt = load_checkpoint(checkpoint_path)
    x_mean, x_std = ckpt["x_mean"], ckpt["x_std"]

    graph = build_case_graph(case_dir)
    case_t = case_tensors_from_graph(graph)

    if candidates is None:
        candidates = menu_configs()

    X = torch.tensor(np.array([encode_config(c) for c in candidates]), dtype=torch.float32)
    X = (X - x_mean) / x_std

    with torch.no_grad():
        ctx = model.case_context(case_t)
        pred_log = model(ctx, X).numpy()
    pred_rel_cost = np.exp(pred_log)

    order = np.argsort(pred_rel_cost)
    default_idx = next((i for i, c in enumerate(candidates) if _is_default_config(c)), None)

    pick = int(order[0])
    abstained = False
    if default_idx is not None and pred_rel_cost[default_idx] <= pred_rel_cost[pick]:
        pick = default_idx
        abstained = True

    ranked = [
        {"config": candidates[i], "predicted_rel_cost": float(pred_rel_cost[i])}
        for i in order
    ]
    return {
        "case_dir": str(case_dir),
        "trained_on": ckpt["trained_on"],
        "recommended_config": candidates[pick],
        "predicted_rel_cost": float(pred_rel_cost[pick]),
        "abstained_to_default": abstained,
        "n_candidates": len(candidates),
        "ranked_candidates": ranked,
        "case_meta": graph.meta,
        "warning": (
            "This checkpoint was trained on only 3 base cases with none "
            "held out -- its accuracy on a case unlike those 3 is "
            "unvalidated. See model_report.md and train_deployable.py's "
            "docstring."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True, help="case dir with an existing pMatrixDump/")
    ap.add_argument("--checkpoint", default="../deploy/model.pt")
    ap.add_argument("--top", type=int, default=5, help="how many ranked candidates to print")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    base = Path(__file__).parent
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = base / ckpt_path

    result = recommend(args.case, ckpt_path)

    print(f"case: {result['case_dir']}")
    print(f"model trained on: {result['trained_on']}")
    print(f"\nRECOMMENDATION (predicted rel_cost={result['predicted_rel_cost']:.3f}"
          f"{', ABSTAINED to default per Sec 3.1' if result['abstained_to_default'] else ''}):")
    print(f"  {result['recommended_config']}")
    print(f"\ntop {args.top} of {result['n_candidates']} candidates by predicted cost:")
    for r in result["ranked_candidates"][: args.top]:
        print(f"  {r['predicted_rel_cost']:.3f}  {r['config']}")
    print(f"\n{result['warning']}")

    if args.json_out:
        out = Path(args.json_out)
        if not out.is_absolute():
            out = base / out
        out.write_text(json.dumps(result, indent=2))
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
