"""
train_deployable.py

Trains ONE usable checkpoint on ALL 3 base cases (no held-out case) and
saves it to disk. This is deliberately separate from train.py, which exists
to answer the leave-one-case-out ablation question and never saves
weights -- none of its 27 folds is "the" model; each withholds a case on
purpose to score generalization.

This script is the opposite: it withholds nothing, because there is
currently no 4th case to hold out anyway, and the point here is a model
someone can actually load and query, not another generalization estimate.

STATUS / HONESTY NOTE
----------------------
This is a stopgap for immediate use, not a result. It reuses train.py's
architecture and hyperparameters as-is (per the user: "we will change the
entire training process and streamline things later" -- no redesign here).
With only 3 base cases in the training set and none held out, this
checkpoint's out-of-sample behavior on a 4th case is UNKNOWN -- the
leave-one-case-out numbers in results/model_eval.json are the only existing
evidence of how a model like this generalizes, and even those are n=3.
Treat this checkpoint as "best guess from what exists today", not as a
validated recommender.

What gets saved (deploy/model.pt)
----------------------------------
  state_dict       - the trained weights
  arch             - constructor kwargs for CostRegressor, so loading does
                     not require guessing dimensions right
  x_mean, x_std    - config-feature standardization stats, fit on ALL 618
                     rows (see model.py / train.py: standardization must
                     travel with the weights, or inference silently feeds
                     the model out-of-distribution inputs)
  manifest         - the dataset manifest (feature names, l_scale_source
                     placeholder flag, etc.) so a caller can tell what the
                     inputs mean without re-deriving it
  trained_on       - the 3 base_case names, so it is never ambiguous what
                     "all cases" meant when this was trained

CLI
---
    python train_deployable.py --epochs 300 --out ../deploy/model.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model import CostRegressor
from train import prepare, make_tensors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="../data/dataset")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="../deploy/model.pt")
    args = ap.parse_args()

    base = Path(__file__).parent
    ds = Path(args.dataset)
    if not ds.is_absolute():
        ds = base / ds

    rows, by_case, graphs, manifest = prepare(ds)
    cases = sorted(by_case)
    print(f"training on ALL {len(cases)} cases (no held-out case): {cases}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    arch = dict(
        node_dim=len(manifest["node_feature_names"]),
        edge_dim=len(manifest["edge_feature_names"]),
        scalar_dim=len(manifest["scalar_feature_names"]),
        config_dim=len(manifest["config_feature_names"]),
        use_graph=True,
        use_scalars=True,
    )
    model = CostRegressor(**arch)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Standardize config features over ALL rows -- no case is held out, so
    # there is no leakage concern here (unlike train.py's per-fold stats).
    all_rows = [r for c in cases for r in by_case[c]]
    X_all, _ = make_tensors(all_rows)
    x_mean = X_all.mean(dim=0)
    x_std = X_all.std(dim=0).clamp(min=1e-6)

    per_case = {}
    for c in cases:
        X, y = make_tensors(by_case[c])
        per_case[c] = ((X - x_mean) / x_std, y)

    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad()
        loss = torch.zeros(())
        for c in cases:
            X, y = per_case[c]
            ctx = model.case_context(graphs[c])
            pred = model(ctx, X)
            loss = loss + torch.nn.functional.mse_loss(pred, y)
        loss = loss / len(cases)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if epoch % 50 == 0 or epoch == args.epochs - 1:
            print(f"  epoch {epoch:4d}  loss {loss.item():.4f}")

    out = Path(args.out)
    if not out.is_absolute():
        out = base / out
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "state_dict": model.state_dict(),
        "arch": arch,
        "x_mean": x_mean,
        "x_std": x_std,
        "manifest": manifest,
        "trained_on": cases,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "final_train_loss": float(loss.item()),
    }, out)

    print(f"\nsaved checkpoint to {out}")
    print(f"final train loss (log-space MSE, in-sample -- not a generalization estimate): {loss.item():.4f}")


if __name__ == "__main__":
    main()
