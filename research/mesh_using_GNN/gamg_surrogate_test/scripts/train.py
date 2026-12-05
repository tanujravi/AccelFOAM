"""
train.py

Trains and evaluates the cost regressor, leave-one-case-out, with the
graph-only / scalars-only / both ablation.

What is being measured, and why it is not just MSE
--------------------------------------------------
Prediction error is NOT the quantity of interest. The model exists to pick
a configuration, so it is judged on the cost of the configuration it picks
(cost_regressor_design.md, "Inference"), i.e. the same `captured_fraction`
that baselines.py reports for the fixed-config baseline. A model can fit
costs poorly in absolute terms and still rank them well enough to recommend
correctly -- and the reverse is just as possible, which is why both are
reported.

Reported per held-out case:

  spearman            rank correlation between predicted and true cost over
                      the held-out case's measured configs. The ranking
                      quality that recommendation actually depends on.
  recommended_cost    true rel_cost of the config the model picks by argmin
                      over the held-out case's MEASURED configs. Restricting
                      the argmin to measured configs is mitigation 1 from
                      cost_regressor_design.md ("restrict to a sane
                      candidate set") AND the only way to know the true cost
                      of the pick without running a new solve.
  captured_fraction   same definition as baselines.py, directly comparable
                      to the fixed-config baseline.
  floor_violation     whether the pick is worse than the OpenFOAM default
                      (CLAUDE.md 3.1's bar: this must never happen).

The abstention floor of CLAUDE.md 3.1 is applied as a post-hoc rule: if the
model's own predicted cost for its pick is not below the predicted cost of
the default config, it recommends the default instead. That is mitigation 3
from cost_regressor_design.md and is structural rather than learned.

Honest note on sample size
--------------------------
Two training cases per fold, three folds. Every number here should be read
as a smoke test of the mechanism, not as evidence about generalization.
The point of running it now is to find out whether the pipeline learns
ANYTHING before spending solver time on more cases -- CLAUDE.md 9.2's
"fail fast on the assumption, not the implementation".
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from model import CostRegressor, CaseTensors
from baselines import load_rows, config_key, captured_fraction


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation, without a scipy dependency. Ties get average ranks,
    which matters here because penalized failure rows all share cost 10.0."""
    def rank(x):
        order = np.argsort(x, kind="mergesort")
        r = np.empty(len(x), dtype=np.float64)
        r[order] = np.arange(len(x), dtype=np.float64)
        # average ranks within tied groups
        xs = x[order]
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and xs[j + 1] == xs[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = np.mean(r[order[i:j + 1]])
            i = j + 1
        return r

    ra, rb = rank(a), rank(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


def default_config_key() -> tuple:
    return ("GaussSeidel", "faceAreaPair", 10, 0, 2, 2, 1, True, False)


def prepare(dataset_dir: Path):
    rows = load_rows(dataset_dir)
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    cases = sorted({r["base_case"] for r in rows})
    graphs = {
        c: CaseTensors.from_npz(c, dataset_dir / f"graph_{c}.npz") for c in cases
    }
    by_case = defaultdict(list)
    for r in rows:
        by_case[r["base_case"]].append(r)
    return rows, by_case, graphs, manifest


def make_tensors(rows: list[dict]):
    X = torch.tensor(np.array([r["config_vec"] for r in rows]), dtype=torch.float32)
    y = torch.tensor(np.array([r["log_rel_cost"] for r in rows]), dtype=torch.float32)
    return X, y


def train_fold(
    train_cases: list[str],
    by_case: dict,
    graphs: dict,
    manifest: dict,
    use_graph: bool,
    use_scalars: bool,
    epochs: int,
    lr: float,
    seed: int,
    weight_decay: float,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    node_dim = len(manifest["node_feature_names"])
    edge_dim = len(manifest["edge_feature_names"])
    scalar_dim = len(manifest["scalar_feature_names"])
    config_dim = len(manifest["config_feature_names"])

    model = CostRegressor(
        node_dim=node_dim, edge_dim=edge_dim, scalar_dim=scalar_dim,
        config_dim=config_dim, use_graph=use_graph, use_scalars=use_scalars,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Config features are standardized using TRAINING rows only -- computing
    # the mean/std over all rows would leak the held-out case's config
    # distribution into training.
    train_rows = [r for c in train_cases for r in by_case[c]]
    Xtr_raw, _ = make_tensors(train_rows)
    x_mean = Xtr_raw.mean(dim=0)
    x_std = Xtr_raw.std(dim=0).clamp(min=1e-6)

    per_case = {}
    for c in train_cases:
        X, y = make_tensors(by_case[c])
        per_case[c] = ((X - x_mean) / x_std, y)

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = torch.zeros(())
        for c in train_cases:
            X, y = per_case[c]
            ctx = model.case_context(graphs[c])
            pred = model(ctx, X)
            loss = loss + torch.nn.functional.mse_loss(pred, y)
        loss = loss / len(train_cases)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    return model, x_mean, x_std, float(loss.item())


def evaluate_fold(model, x_mean, x_std, held_out: str, by_case, graphs) -> dict:
    model.eval()
    rows = by_case[held_out]

    # Only measured, successful configs are candidates: their true cost is
    # known, so the recommendation can be scored without a new solve.
    cand = [r for r in rows if r["ok"]]
    X = torch.tensor(np.array([r["config_vec"] for r in cand]), dtype=torch.float32)
    X = (X - x_mean) / x_std
    y_true = np.array([r["rel_cost"] for r in cand])

    with torch.no_grad():
        ctx = model.case_context(graphs[held_out])
        pred_log = model(ctx, X).numpy()
    pred = np.exp(pred_log)

    rho = spearman(pred, y_true)
    mae_log = float(np.mean(np.abs(pred_log - np.log(y_true))))

    oracle = float(y_true.min())
    pick = int(np.argmin(pred))

    # CLAUDE.md 3.1 floor, applied to the MODEL'S OWN predictions (the only
    # information available at deployment): if the default is not predicted
    # worse than the pick, fall back to the default.
    dkey = default_config_key()
    default_idx = next(
        (i for i, r in enumerate(cand) if config_key(r["config"]) == dkey), None
    )
    abstained = False
    if default_idx is not None and pred[default_idx] <= pred[pick]:
        pick = default_idx
        abstained = True

    achieved = float(y_true[pick])
    return {
        "spearman": rho,
        "mae_log": mae_log,
        "oracle_rel_cost": oracle,
        "recommended_rel_cost": achieved,
        "recommended_config": list(config_key(cand[pick]["config"])),
        "captured_fraction": captured_fraction(achieved, oracle),
        "floor_violation": achieved > 1.0,
        "abstained_to_default": abstained,
        "n_candidates": len(cand),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="../data/dataset")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json-out", default="../results/model_eval.json")
    args = ap.parse_args()

    base = Path(__file__).parent
    ds = Path(args.dataset)
    if not ds.is_absolute():
        ds = base / ds

    rows, by_case, graphs, manifest = prepare(ds)
    cases = sorted(by_case)

    variants = [
        ("both", True, True),
        ("scalars_only", False, True),
        ("graph_only", True, False),
    ]

    results: dict = {
        "config": {
            "epochs": args.epochs, "lr": args.lr,
            "weight_decay": args.weight_decay, "seeds": args.seeds,
        },
        "variants": {},
    }

    for name, use_graph, use_scalars in variants:
        per_case: dict = {}
        for held_out in cases:
            train_cases = [c for c in cases if c != held_out]
            folds = []
            for seed in range(args.seeds):
                model, xm, xs, final_loss = train_fold(
                    train_cases, by_case, graphs, manifest,
                    use_graph, use_scalars, args.epochs, args.lr, seed,
                    args.weight_decay,
                )
                ev = evaluate_fold(model, xm, xs, held_out, by_case, graphs)
                ev["train_loss"] = final_loss
                ev["seed"] = seed
                folds.append(ev)
            per_case[held_out] = {
                "seeds": folds,
                "mean_spearman": float(np.mean([f["spearman"] for f in folds])),
                "mean_captured": float(np.mean([f["captured_fraction"] for f in folds])),
                "mean_recommended_rel_cost": float(
                    np.mean([f["recommended_rel_cost"] for f in folds])
                ),
                "oracle_rel_cost": folds[0]["oracle_rel_cost"],
                "any_floor_violation": any(f["floor_violation"] for f in folds),
            }
        results["variants"][name] = per_case

        print(f"\n=== {name}")
        hdr = f"{'held-out':24s} {'oracle':>7s} {'rec':>7s} {'cap%':>7s} {'rho':>7s}"
        print(hdr)
        print("-" * len(hdr))
        for c, e in per_case.items():
            print(
                f"{c:24s} {e['oracle_rel_cost']:7.3f} "
                f"{e['mean_recommended_rel_cost']:7.3f} "
                f"{100*e['mean_captured']:7.1f} {e['mean_spearman']:7.3f}"
                + ("  FLOOR-VIOLATION" if e["any_floor_violation"] else "")
            )

    out = Path(args.json_out)
    if not out.is_absolute():
        out = base / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
