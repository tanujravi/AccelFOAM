"""
panel.py

A fixed, seeded panel of GAMG configs to run on EVERY mesh of the
refinement study.

Why a panel on top of BO: BO samples a different set of configs on each
mesh, so the (mesh x config) table is ragged, and a rank correlation between
two meshes needs the SAME configs measured on both. The panel supplies
that. BO still runs afterwards to find each mesh's own optimum, which may
sit outside the panel.

Sampling is Latin-hypercube over the same space as bo_campaign.suggest_config
(same parameters, same ranges -- the full space is read from
gamg_config_full.FULL_SPACE, the one table BO also samples from), so the
panel is a uniform-coverage sample of the space BO searches, not a menu
tuned towards any region. Categorical and small-integer parameters are
stratified by cycling their values through the strata, then shuffled.

The panel is written once to JSON and read back by the campaign, so every
mesh gets the byte-identical set, even if this sampler changes later.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from gamg_config import AGGLOMERATORS, GamgConfig, SMOOTHERS
from gamg_config_full import COARSEST_SPACE, FULL_SPACE, FullGamgConfig

# The original 9-parameter space, mirroring bo_campaign.suggest_config.
# Expressed in the same (name, kind, spec) form as gamg_config_full.FULL_SPACE.
V1_SPACE = [
    ("smoother", "cat", SMOOTHERS),
    ("agglomerator", "cat", AGGLOMERATORS),
    ("nCellsInCoarsestLevel", "logint", (2, 500)),
    ("nPreSweeps", "int", (0, 2)),
    ("nPostSweeps", "int", (0, 4)),
    ("nFinestSweeps", "int", (1, 3)),
    ("mergeLevels", "int", (1, 2)),
    ("cacheAgglomeration", "bool", None),
    ("interpolateCorrection", "bool", None),
]

SPACES = {
    "v1": (GamgConfig, V1_SPACE, []),
    "full": (FullGamgConfig, FULL_SPACE, COARSEST_SPACE),
}


def _column(kind: str, spec, n: int, rng: random.Random) -> list:
    """One stratified column of n samples."""
    if kind in ("cat", "bool", "int"):
        values = ([True, False] if kind == "bool"
                  else list(range(spec[0], spec[1] + 1)) if kind == "int"
                  else list(spec))
        col = [values[i % len(values)] for i in range(n)]
    else:
        lo, hi = math.log(spec[0]), math.log(spec[1])
        col = [math.exp(lo + (i + rng.random()) / n * (hi - lo)) for i in range(n)]
        if kind == "logint":
            col = [round(x) for x in col]
        else:
            col = [float(f"{x:.3g}") for x in col]
    rng.shuffle(col)
    return col


def latin_hypercube(n: int, seed: int, space: str = "full") -> list:
    """n configs, each parameter stratified over its range.

    Conditional parameters (coarsestLevelCorr) get their own stratified
    columns too, and are simply dropped for the rows whose
    directSolveCoarsest is true -- OpenFOAM ignores them there.
    """
    cls, main, conditional = SPACES[space]
    rng = random.Random(seed)
    cols = {name: _column(kind, spec, n, rng) for name, kind, spec in main + conditional}

    configs, seen = [], set()
    for i in range(n):
        kw = {name: cols[name][i] for name, _, _ in main}
        if not kw.get("directSolveCoarsest", True):
            kw.update({name: cols[name][i] for name, _, _ in conditional})
        cfg = cls(**kw)
        if cfg.label() not in seen:
            seen.add(cfg.label())
            configs.append(cfg)
    return configs


def write_panel(path: str | Path, n: int, seed: int, space: str = "full") -> list:
    configs = latin_hypercube(n, seed, space)
    Path(path).write_text(json.dumps(
        {"n": n, "seed": int(seed), "space": space,
         "configs": [c.as_dict() for c in configs]},
        indent=1,
    ))
    return configs


def read_panel(path: str | Path, space: str = "full") -> list:
    d = json.loads(Path(path).read_text())
    if d.get("space", "v1") != space:
        raise ValueError(f"{path} was sampled from the {d.get('space')!r} space, "
                         f"but the campaign runs the {space!r} space")
    cls = SPACES[space][0]
    return [cls(**c) for c in d["configs"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--space", choices=sorted(SPACES), default="full")
    args = ap.parse_args()
    for c in write_panel(args.out, args.n, args.seed, args.space):
        print(c.label())


if __name__ == "__main__":
    main()
