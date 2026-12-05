"""
space_v2.py

The widened GAMG search space for the regenerated tutorial corpus
(2026-10-05, after ../scale_study/). ax_batch.py --space v2 uses it in place
of ax_campaign.SEARCH_SPACE.

Added to v1 (smoother, pre/post/finest sweeps, nCellsInCoarsestLevel,
interpolateCorrection):
  mergeLevels            1-3   (2 was the largest lever in the scale study)
  agglomerator           faceAreaPair | algebraicPair
  processorAgglomerator  none | masterCoarsest   -- parallel runs only; eager
                         was never better in the scale study and is left out
nCellsInCoarsestLevel is searched on a log scale (the scale study's curves
are flat at small c and bend at large c, so linear sampling wastes trials).
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gamg_surrogate_test" / "scripts"))
from gamg_config_full import FullGamgConfig  # noqa: E402

SMOOTHERS = ["FDIC", "DIC", "DICGaussSeidel", "symGaussSeidel", "nonBlockingGaussSeidel",
             "GaussSeidel"]
FIXED = {"maxPreSweeps": 10, "maxPostSweeps": 10}


def search_space(parallel: bool) -> list[dict]:
    sp = [
        {"name": "nPreSweeps", "type": "range", "value_type": "int", "bounds": [0, 10]},
        {"name": "nPostSweeps", "type": "range", "value_type": "int", "bounds": [0, 10]},
        {"name": "nFinestSweeps", "type": "range", "value_type": "int", "bounds": [1, 10]},
        {"name": "nCellsInCoarsestLevel", "type": "range", "value_type": "int",
         "bounds": [2, 1000], "log_scale": True},
        {"name": "smoother", "type": "choice", "value_type": "str", "is_ordered": False,
         "sort_values": False, "values": list(SMOOTHERS)},
        {"name": "interpolateCorrection", "type": "choice", "value_type": "str",
         "is_ordered": False, "sort_values": False, "values": ["yes", "no"]},
        {"name": "mergeLevels", "type": "range", "value_type": "int", "bounds": [1, 3]},
        {"name": "agglomerator", "type": "choice", "value_type": "str", "is_ordered": False,
         "sort_values": False, "values": ["faceAreaPair", "algebraicPair"]},
    ]
    if parallel:
        sp.append({"name": "processorAgglomerator", "type": "choice", "value_type": "str",
                   "is_ordered": False, "sort_values": False,
                   "values": ["none", "masterCoarsest"]})
    return sp


def default_trial(smoother: str, parallel: bool) -> dict:
    """Stock GAMG expressed in the space (the batch reference)."""
    d = {"nPreSweeps": 0, "nPostSweeps": 2, "nFinestSweeps": 2, "nCellsInCoarsestLevel": 10,
         "smoother": smoother, "interpolateCorrection": "no", "mergeLevels": 1,
         "agglomerator": "faceAreaPair"}
    if parallel:
        d["processorAgglomerator"] = "none"
    return d


def to_config(params: dict) -> FullGamgConfig:
    """Space point -> config. Keys missing from `params` (e.g. a v1-style
    anchor's coordinates) take their stock values, so every v2 point is a
    fully explicit config."""
    p = {**default_trial(params.get("smoother", "GaussSeidel"), False), **params}
    pa = p.get("processorAgglomerator", "none")
    return FullGamgConfig(
        smoother=p["smoother"], nPreSweeps=int(p["nPreSweeps"]), nPostSweeps=int(p["nPostSweeps"]),
        nFinestSweeps=int(p["nFinestSweeps"]),
        nCellsInCoarsestLevel=int(p["nCellsInCoarsestLevel"]),
        interpolateCorrection=p["interpolateCorrection"] == "yes",
        mergeLevels=int(p["mergeLevels"]), agglomerator=p["agglomerator"],
        processorAgglomerator=None if pa == "none" else pa, **FIXED)


def params_of(cfg: FullGamgConfig, parallel: bool) -> dict:
    d = {"nPreSweeps": cfg.nPreSweeps, "nPostSweeps": cfg.nPostSweeps,
         "nFinestSweeps": cfg.nFinestSweeps, "nCellsInCoarsestLevel": cfg.nCellsInCoarsestLevel,
         "smoother": cfg.smoother, "interpolateCorrection": "yes" if cfg.interpolateCorrection else "no",
         "mergeLevels": cfg.mergeLevels or 1, "agglomerator": cfg.agglomerator or "faceAreaPair"}
    if parallel:
        d["processorAgglomerator"] = cfg.processorAgglomerator or "none"
    return d


def extra_anchors(smoother: str, parallel: bool) -> list[FullGamgConfig]:
    """Stock-cap anchors for the new knobs (scale study: mergeLevels 2 won
    everywhere; masterCoarsest only hurt at large c)."""
    out = [FullGamgConfig(smoother=smoother, mergeLevels=2),
           FullGamgConfig(smoother=smoother, agglomerator="algebraicPair")]
    if parallel:
        out.append(FullGamgConfig(smoother=smoother, processorAgglomerator="masterCoarsest"))
    return out


def make_panel(n: int, seed: int, parallel: bool) -> list[dict]:
    """Fixed Latin-hypercube panel over the v2 space (same idea as
    ax_campaign.make_panel), so cases share comparison points."""
    rng = random.Random(seed)
    cols = {}
    for p in search_space(parallel):
        if p["type"] == "choice":
            col = [p["values"][i % len(p["values"])] for i in range(n)]
        elif p.get("log_scale"):
            lo, hi = math.log(p["bounds"][0]), math.log(p["bounds"][1])
            col = [round(math.exp(lo + (i + rng.random()) / n * (hi - lo))) for i in range(n)]
        else:
            lo, hi = p["bounds"]
            col = [min(hi, lo + int((i + rng.random()) / n * (hi - lo + 1))) for i in range(n)]
        rng.shuffle(col)
        cols[p["name"]] = col
    return [{k: cols[k][i] for k in cols} for i in range(n)]
