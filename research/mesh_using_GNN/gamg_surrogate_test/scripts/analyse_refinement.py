"""
analyse_refinement.py

Analysis for the refinement study (research/mesh_using_GNN/refinement_study/).
Reads results/<mesh>.jsonl (stages 1 and 2) and data/meshes.json and writes
results/analysis.md + results/analysis.json. Pure numpy + optuna; no solver.

Cost = the campaign metric (total execution time to residualControl
convergence), relative to the mesh's own default. A run that failed or did
not converge has no cost.

The five questions, in the README's order:

  Q1  does the optimum move?        transfer regret between every mesh pair
  Q2  does the ranking move?        Spearman / Kendall / top-5 overlap on the
                                    common panel
  Q3  how does it move?             best + near-tied configs per mesh, and
                                    PED-ANOVA parameter importance per mesh
  Q4  through which cost channel?   exact decomposition of pressure time
                                    into SIMPLE iterations x GAMG iterations
                                    per call x time per GAMG iteration,
                                    compared between levels
  Q5  structured vs unstructured    Q1-Q4 are computed per family, and Q1
                                    includes cross-family pairs at each level

"Near-tied" = within 2 noise-sigma of the best, where sigma is the relative
spread of the mesh's repeated default runs. A moved optimum only counts if
it moves by more than that.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / "refinement_study"
METRIC = "p_solve_time"   # total pressure-solve time; see run_refinement_study.py
MESH_RE = re.compile(r"^(?P<geom>[A-Za-z0-9]+)_(?P<fam>struct|unstruct)_L(?P<lvl>\d)"
                     r"(?P<jit>_j(?P<eps>[\d.]+)s(?P<seed>\d))?"
                     r"(?P<var>_v(?P<vname>[A-Za-z0-9.]+))?$")
SKIPPED: list[str] = []
DEFAULT_PHASES = {"anchor", "noise", "drift", "cross_default"}


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
class Mesh:
    def __init__(self, name: str, rows: list[dict], meta: dict):
        # CLEAN rows only: drop everything measured before this mesh's
        # campaign was restarted on the first night (other campaigns' drivers
        # were thread-thrashing then; see remeasure.py). Those configs were
        # re-measured afterwards (phase "remeasure").
        from remeasure import restart_boundary
        self.n_dropped = restart_boundary(name)
        rows = rows[self.n_dropped:]
        self.name, self.rows, self.meta = name, rows, meta
        mm = MESH_RE.match(name)
        if not mm:
            raise ValueError(f"unrecognised mesh name {name!r}")
        self.geometry, self.family = mm.group("geom"), mm.group("fam")
        self.level = int(mm.group("lvl"))
        # (eps, seed) for a Test 2 jitter variant, else None
        self.jitter = ((float(mm.group("eps")), int(mm.group("seed")))
                       if mm.group("jit") else None)
        # name of another variation strategy (grading, Re, init field), or None
        self.variant = mm.group("vname")
        from gamg_config_full import DEFAULT_FULL_CONFIG
        self.default_label = DEFAULT_FULL_CONFIG.label()

        defaults = [r[METRIC] for r in rows
                    if r["config_label"] == self.default_label and _good(r)]
        if not defaults:
            raise ValueError(f"{name}: no successful default run")
        self.default = float(np.median(defaults))
        self.noise_raw = float(np.std(defaults, ddof=1) / self.default) if len(defaults) > 1 else float("nan")
        # TIME-LOCAL noise: each default vs the median of its neighbouring
        # defaults (<=2 positions away). The raw spread above includes slow
        # machine drift, which the time-local normalization already removes,
        # so it overstates the noise on any one comparison.
        dpos = [(i, r[METRIC]) for i, r in enumerate(rows)
                if r["config_label"] == self.default_label and _good(r)]
        tl = []
        for k, (_, x) in enumerate(dpos):
            nb = [y for kk, (_, y) in enumerate(dpos) if kk != k and abs(kk - k) <= 2]
            if nb:
                tl.append(x / float(np.median(nb)))
        self.noise = float(np.std(tl, ddof=1)) if len(tl) > 2 else self.noise_raw
        self.n_default = len(defaults)
        drift = [r[METRIC] / self.default for r in rows
                 if r["phase"] == "drift" and _good(r)]
        self.drift_range = (min(drift), max(drift)) if drift else None

        # TIME-LOCAL normalization: each run is divided by the default run
        # nearest to it in run order (anchor 0, noise repeats, a drift re-run
        # every 25 trials, cross-eval defaults). The first campaign drifted
        # ~10% over 50 minutes, so one campaign-wide denominator would hand
        # later runs a free speedup -- and BO runs its best configs late.
        d_pos = [i for i, r in enumerate(rows)
                 if r["config_label"] == self.default_label and _good(r)]
        d_val = {i: rows[i][METRIC] for i in d_pos}

        def local_default(i: int) -> float:
            j = min(d_pos, key=lambda k: abs(k - i))
            return d_val[j]

        # median relative cost per config label, over every phase
        by_label: dict[str, list[float]] = defaultdict(list)
        self.config_of: dict[str, dict] = {}
        self.row_of: dict[str, dict] = {}
        for i, r in enumerate(rows):
            self.config_of.setdefault(r["config_label"], r["config"])
            if _good(r):
                by_label[r["config_label"]].append(r[METRIC] / local_default(i))
                self.row_of.setdefault(r["config_label"], r)
        self.rel = {k: float(np.median(v)) for k, v in by_label.items()}
        self.n_runs = len(rows)
        self.n_failed = sum(not _good(r) for r in rows)

        self.best_label = min(self.rel, key=self.rel.get)
        self.best = self.rel[self.best_label]
        tie = self.best * (1 + 2 * (self.noise if self.noise == self.noise else 0.0))
        self.near_ties = sorted((k for k, v in self.rel.items() if v <= tie), key=self.rel.get)

    @property
    def n_cells(self) -> int:
        return int(self.meta.get("checkMesh", {}).get("cells") or
                   next(r["n_cells"] for r in self.rows if r.get("n_cells")))


def _good(r: dict) -> bool:
    return bool(r.get("ok") and r.get("converged") and r.get(METRIC))


def load(study: Path) -> list[Mesh]:
    meta = json.loads((study / "data" / "meshes.json").read_text()) \
        if (study / "data" / "meshes.json").exists() else {}
    out = []
    for f in sorted((study / "results").glob("*.jsonl")):
        if not MESH_RE.match(f.stem):  # e.g. probe.jsonl lives here too
            continue
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        if rows:
            try:
                out.append(Mesh(f.stem, rows, meta.get(f.stem, {})))
            except ValueError as e:  # e.g. no clean default yet (mid-run)
                SKIPPED.append(f"{f.stem}: {e}")
    return out


# ---------------------------------------------------------------------------
# Q1 transfer regret
# ---------------------------------------------------------------------------
def regret(src: Mesh, dst: Mesh) -> float | None:
    """Fraction of dst's available speedup lost by using src's best config.
    None if src's best was never measured on dst, or dst has no speedup."""
    if src.best_label not in dst.rel or dst.best >= 1.0:
        return None
    return (dst.rel[src.best_label] - dst.best) / (1.0 - dst.best)


# ---------------------------------------------------------------------------
# Q2 rank agreement on the common panel
# ---------------------------------------------------------------------------
FAILED_REL = 10.0  # same penalty the campaign gives a failed trial


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):  # average ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b) -> float:
    ra, rb = _ranks(np.asarray(a)), _ranks(np.asarray(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def kendall(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    s = n = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            p = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
            s += p
            n += 1
    return float(s / n) if n else float("nan")


def panel_vector(m: Mesh, labels: list[str]) -> np.ndarray:
    return np.array([m.rel.get(l, FAILED_REL) for l in labels])


# ---------------------------------------------------------------------------
# Q3 parameter importance (PED-ANOVA over the BO trials)
# ---------------------------------------------------------------------------
def importance(m: Mesh) -> dict[str, float] | None:
    import optuna
    from optuna.distributions import (CategoricalDistribution, FloatDistribution,
                                      IntDistribution)
    from gamg_config_full import FULL_SPACE

    def dist(kind, spec):
        if kind == "cat":
            return CategoricalDistribution(spec)
        if kind == "bool":
            return CategoricalDistribution([True, False])
        if kind == "int":
            return IntDistribution(*spec)
        if kind == "logint":
            return IntDistribution(*spec, log=True)
        return FloatDistribution(*spec, log=True)

    ax_rows = [r for r in m.rows if r.get("ax_params")]
    if ax_rows:  # Ax campaign (ax_campaign.py): its 6-parameter space
        from ax_campaign import SEARCH_SPACE
        dists = {p["name"]: (CategoricalDistribution(p["values"]) if p["type"] == "choice"
                             else IntDistribution(*p["bounds"],
                                                  log=p["name"] == "nCellsInCoarsestLevel"))
                 for p in SEARCH_SPACE}
        source = [(r, r["ax_params"]) for r in ax_rows]
    else:        # Optuna-TPE campaign (bo_campaign.py)
        dists = {n: dist(k, s) for n, k, s in FULL_SPACE}
        source = [(r, {k: r["config"][k] for k in dists}) for r in m.rows if r["phase"] == "bo"]
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study()
    n = 0
    for r, params in source:
        value = r[METRIC] / m.default if _good(r) else FAILED_REL
        study.add_trial(optuna.trial.create_trial(params=params, distributions=dists,
                                                  value=value))
        n += 1
    if n < 20:
        return None
    imp = optuna.importance.get_param_importances(
        study, evaluator=optuna.importance.PedAnovaImportanceEvaluator())
    return {k: float(v) for k, v in imp.items()}


# ---------------------------------------------------------------------------
# Q4 cost-channel decomposition
# ---------------------------------------------------------------------------
CHANNELS = ("simple_iters", "gamg_its_per_call", "time_per_gamg_it")


def channels(r: dict) -> dict[str, float] | None:
    """p_solve_time = calls x (its/call) x (time/it), exactly."""
    calls, its, t = r.get("p_solve_calls"), r.get("p_iterations_total"), r.get("p_solve_time")
    if not (calls and its and t):
        return None
    return {"simple_iters": calls, "gamg_its_per_call": its / calls,
            "time_per_gamg_it": t / its, "p_time": t,
            "p_share": t / r[METRIC]}


def channel_shift(lo: Mesh, hi: Mesh, labels: list[str]) -> dict | None:
    """For configs measured on both meshes: how much of the change in each
    config's p-time (relative to that mesh's default) comes from each
    channel. Works in logs, so the three channel terms sum exactly to the
    p-time term."""
    d_lo, d_hi = lo.row_of.get(lo.default_label), hi.row_of.get(hi.default_label)
    if not (d_lo and d_hi and channels(d_lo) and channels(d_hi)):
        return None
    c_dlo, c_dhi = channels(d_lo), channels(d_hi)
    shifts = defaultdict(list)
    for lab in labels:
        a, b = lo.row_of.get(lab), hi.row_of.get(lab)
        ca, cb = (channels(a) if a else None), (channels(b) if b else None)
        if not (ca and cb):
            continue
        for k in CHANNELS + ("p_time",):
            shifts[k].append(math.log(cb[k] / c_dhi[k]) - math.log(ca[k] / c_dlo[k]))
        shifts["total"].append(math.log(hi.rel[lab]) - math.log(lo.rel[lab]))
    if not shifts:
        return None
    return {"n_configs": len(shifts["total"]),
            **{k: float(np.mean(np.abs(v))) for k, v in shifts.items()},
            "default_p_share_lo": c_dlo["p_share"], "default_p_share_hi": c_dhi["p_share"]}


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def short(cfg: dict) -> str:
    coarse = ("LU" if cfg.get("directSolveCoarsest")
              else f"{cfg.get('solverCoarsest') or 'PCG'}/{cfg.get('preconditionerCoarsest') or 'DIC'}")
    def g(x):
        return "case" if x is None else f"{x:.3g}"
    return (f"{cfg['smoother']} tol={g(cfg.get('tolerance'))} "
            f"relTol={g(cfg.get('relTol'))} c={cfg['nCellsInCoarsestLevel']} "
            f"pre={cfg['nPreSweeps']} post={cfg['nPostSweeps']} fin={cfg['nFinestSweeps']} "
            f"coarsest={coarse}")


def analyse(meshes: list[Mesh], panel_labels: list[str]) -> tuple[str, dict]:
    md, js = [], {"meshes": {}, "regret": {}, "rank": {}, "importance": {}, "channels": {}}
    md.append("# Refinement study: analysis tables\n")
    md.append(f"Cost = `{METRIC}` to residualControl convergence, relative to each "
              "mesh's own default (median of its repeated default runs). "
              "Generated by `analyse_refinement.py`; interpretation lives in `report.md`.\n")

    if SKIPPED:
        md.append("**Not analysed yet:** " + "; ".join(SKIPPED) + "\n")
    md.append("## Per mesh\n")
    md.append("| mesh | cells | default s | noise σ | drift range | runs | failed | best rel | near-ties | best config |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for m in meshes:
        dr = f"{m.drift_range[0]:.2f}–{m.drift_range[1]:.2f}" if m.drift_range else "–"
        md.append(f"| {m.name} | {m.n_cells} | {m.default:.1f} | {m.noise:.1%} | {dr} | "
                  f"{m.n_runs} | {m.n_failed} | {m.best:.3f} | {len(m.near_ties)} | "
                  f"{short(m.config_of[m.best_label])} |")
        js["meshes"][m.name] = {"cells": m.n_cells, "default": m.default, "noise": m.noise,
                                "best_rel": m.best, "best_config": m.config_of[m.best_label],
                                "near_ties": [m.config_of[l] for l in m.near_ties]}

    by_geom = defaultdict(list)
    for m in meshes:
        if m.jitter is None and m.variant is None:  # Q1-Q4: refinement; variants: Q6/Q7
            by_geom[m.geometry].append(m)

    for geom, ms in sorted(by_geom.items()):
        ms.sort(key=lambda m: (m.family, m.level))
        names = [m.name.replace(geom + "_", "") for m in ms]
        md.append(f"\n## {geom}\n")

        md.append("### Q1 transfer regret (row = tuned on, column = run on)\n")
        md.append("0 = the row's optimum is also optimal on the column mesh; 1 = it "
                  "captures none of the column's available speedup; >1 = worse than default.\n")
        md.append("| tuned on \\ run on | " + " | ".join(names) + " |")
        md.append("|---" * (len(ms) + 1) + "|")
        for a in ms:
            cells = []
            for b in ms:
                r = 0.0 if a is b else regret(a, b)
                cells.append("–" if r is None else f"{r:.2f}")
                js["regret"][f"{a.name}->{b.name}"] = r
            md.append(f"| {a.name.replace(geom + '_', '')} | " + " | ".join(cells) + " |")

        md.append("\n### Q2 ranking agreement on the common panel\n")
        md.append("| pair | Spearman | Kendall | top-5 overlap |")
        md.append("|---|---|---|---|")
        for i, a in enumerate(ms):
            for b in ms[i + 1:]:
                va, vb = panel_vector(a, panel_labels), panel_vector(b, panel_labels)
                t5a = set(np.array(panel_labels)[np.argsort(va)[:5]])
                t5b = set(np.array(panel_labels)[np.argsort(vb)[:5]])
                rho, tau = spearman(va, vb), kendall(va, vb)
                md.append(f"| {a.name.replace(geom + '_', '')} vs {b.name.replace(geom + '_', '')} "
                          f"| {rho:.2f} | {tau:.2f} | {len(t5a & t5b)}/5 |")
                js["rank"][f"{a.name}|{b.name}"] = {"spearman": rho, "kendall": tau,
                                                     "top5": len(t5a & t5b)}

        md.append("\n### Q3 what the near-optimal region looks like\n")
        md.append("| mesh | near-ties | smoothers in near-ties | nCellsInCoarsestLevel (median, range) | relTol (median) | direct coarsest share |")
        md.append("|---|---|---|---|---|---|")
        for m in ms:
            cfgs = [m.config_of[l] for l in m.near_ties]
            sm = defaultdict(int)
            for c in cfgs:
                sm[c["smoother"]] += 1
            nc = [c["nCellsInCoarsestLevel"] for c in cfgs]
            rt = [c["relTol"] for c in cfgs if c.get("relTol") is not None]
            smoothers = ", ".join(f"{k} {v}" for k, v in
                                  sorted(sm.items(), key=lambda kv: -kv[1]))
            reltol = f"{np.median(rt):.3g}" if rt else "case"
            direct = np.mean([bool(c.get("directSolveCoarsest")) for c in cfgs])
            md.append(f"| {m.name.replace(geom + '_', '')} | {len(cfgs)} | {smoothers} | "
                      f"{int(np.median(nc))} ({min(nc)}–{max(nc)}) | {reltol} | {direct:.0%} |")

        md.append("\nPED-ANOVA importance over BO trials (top 6 per mesh):\n")
        md.append("| mesh | importance |")
        md.append("|---|---|")
        for m in ms:
            imp = importance(m)
            js["importance"][m.name] = imp
            md.append(f"| {m.name.replace(geom + '_', '')} | " +
                      (", ".join(f"{k} {v:.2f}" for k, v in list(imp.items())[:6])
                       if imp else "too few BO trials") + " |")

        md.append("\n### Q4 which cost channel changes between levels\n")
        md.append("Mean |Δ log| between the two levels, over configs measured on both, "
                  "each relative to its own mesh's default. Per config the SIGNED channel "
                  "terms sum exactly to the p-time term; the means of their magnitudes "
                  "shown here need not. A large channel column with a small p-time column "
                  "means channels are trading off against each other.\n")
        md.append("| family | levels | configs | Δ total | Δ p-time | Δ SIMPLE iters | Δ GAMG its/call | Δ time/GAMG it | default p share (lo→hi) |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for fam in sorted({m.family for m in ms}):
            fm = sorted((m for m in ms if m.family == fam), key=lambda m: m.level)
            for lo, hi in zip(fm, fm[1:]):
                labels = sorted(set(lo.row_of) & set(hi.row_of))
                s = channel_shift(lo, hi, labels)
                js["channels"][f"{lo.name}->{hi.name}"] = s
                if s:
                    md.append(f"| {fam} | L{lo.level}→L{hi.level} | {s['n_configs']} | "
                              f"{s['total']:.3f} | {s['p_time']:.3f} | {s['simple_iters']:.3f} | "
                              f"{s['gamg_its_per_call']:.3f} | {s['time_per_gamg_it']:.3f} | "
                              f"{s['default_p_share_lo']:.0%}→{s['default_p_share_hi']:.0%} |")
    md += jitter_section(meshes, panel_labels, js)
    md += strategy_section(meshes, panel_labels, js)
    md += confirmed_section(meshes, js, STUDY)
    return "\n".join(md) + "\n", js


GS_FAMILY = {"GaussSeidel", "symGaussSeidel", "nonBlockingGaussSeidel"}


def family(m: "Mesh") -> str:
    sm = m.config_of[m.best_label]["smoother"]
    return "GS" if sm in GS_FAMILY else "DIC"


def fail_agreement(a: "Mesh", b: "Mesh") -> tuple[float, int] | None:
    """Fraction of configs measured on both meshes whose pass/fail outcome
    agrees (convergence is part of the label: a config that diverges on one
    mesh and not the other is a real difference)."""
    def outcome(m):
        o = {}
        for r in m.rows:
            o.setdefault(r["config_label"], set()).add(_good(r))
        return o
    oa, ob = outcome(a), outcome(b)
    shared = [k for k in oa if k in ob]
    if not shared:
        return None
    same = sum(oa[k] == ob[k] for k in shared)
    return same / len(shared), len(shared)


def compare_variants(title: str, base: "Mesh", variants: list, label, panel_labels,
                     rep_rho: list[float], out: dict, positive_means: str) -> list[str]:
    """One table: does each variant differ from its base beyond noise?

    loss  = rel_variant(base's best config) - best_rel_variant, absolute
            (fraction of the variant's default time lost by using the base's
            optimum). Threshold: 2*sqrt(2)*sigma_variant, i.e. two standard
            deviations of a difference between two single runs, sigma being
            the variant's time-local noise.
    rho   = panel Spearman base vs variant, judged against the seed-replicate
            rho of the same group (same distortion, different random draw).
    A variant DIFFERS if loss > threshold or rho < rho_ref - 0.05; it is
    WITHIN NOISE if neither holds and loss was measured; else UNMEASURED.
    """
    rho_ref = min(rep_rho) if rep_rho else None
    md = [title, "",
          "| variant | best rel | best family | loss of base optimum | threshold | "
          "panel ρ vs base | pass/fail agreement | verdict |",
          "|---|---|---|---|---|---|---|---|",
          f"| base | {base.best:.3f} | {family(base)} | – | – | – | – | – |"]
    pv_b = panel_vector(base, panel_labels)
    for v in variants:
        loss = (v.rel[base.best_label] - v.best) if base.best_label in v.rel else None
        thr = 2 * math.sqrt(2) * v.noise
        rho = spearman(pv_b, panel_vector(v, panel_labels))
        fa = fail_agreement(base, v)
        differs = (loss is not None and loss > thr) or (rho_ref is not None and rho < rho_ref - 0.05)
        verdict = ("**differs**" if differs else "within noise" if loss is not None else "unmeasured")
        fa_s = f"{fa[0]:.0%} of {fa[1]}" if fa else "–"
        md.append(f"| {label(v)} | {v.best:.3f} | {family(v)} | "
                  f"{'–' if loss is None else f'{loss:+.3f}'} | {thr:.3f} | {rho:.2f} | {fa_s} | {verdict} |")
        out[v.name] = {"loss": loss, "threshold": thr, "rho": rho, "rho_ref": rho_ref,
                       "fail_agreement": fa, "verdict": verdict.strip("*"),
                       "best_family": family(v), "base_family": family(base)}
    md.append(f"\nNoise reference, seed-replicate panel ρ: "
              f"{', '.join(f'{x:.2f}' for x in rep_rho) or 'none'}. {positive_means}\n")
    return md


def _rep_rho(ms, panel_labels):
    reps = defaultdict(list)
    for m in ms:
        if m.jitter:
            reps[m.jitter[0]].append(m)
    return [spearman(panel_vector(a, panel_labels), panel_vector(b, panel_labels))
            for vs in reps.values() for i, a in enumerate(vs) for b in vs[i + 1:]]


def jitter_section(meshes: list[Mesh], panel_labels: list[str], js: dict) -> list[str]:
    """Q6: does perturbing interior points move the optimum? (see compare_variants)"""
    md, js["jitter"] = ["\n## Q6 jitter: does perturbing interior points move the optimum?\n"], {}
    groups = defaultdict(list)
    for m in meshes:
        if m.level == 1 and m.variant is None:
            groups[(m.geometry, m.family)].append(m)
    for (geom, fam), ms in sorted(groups.items()):
        base = next((m for m in ms if m.jitter is None), None)
        variants = sorted((m for m in ms if m.jitter), key=lambda m: m.jitter)
        if base is None or not variants:
            continue
        md += compare_variants(f"### {geom} {fam} L1", base, variants,
                               lambda v: f"j{v.jitter[0]:g} s{v.jitter[1]}", panel_labels,
                               _rep_rho(ms, panel_labels), js["jitter"],
                               "'differs' = jitter changes the landscape beyond noise.")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", default=str(STUDY))
    args = ap.parse_args()
    study = Path(args.study)
    if (study / "panel_ax.json").exists():   # Ax campaigns
        from ax_campaign import to_config
        panel_labels = [to_config(p).label()
                        for p in json.loads((study / "panel_ax.json").read_text())]
    else:                                     # Optuna-TPE campaigns
        from panel import read_panel
        panel_labels = [c.label() for c in read_panel(study / "panel.json", space="full")]
    md, js = analyse(load(study), panel_labels)
    (study / "results" / "analysis.md").write_text(md)
    (study / "results" / "analysis.json").write_text(json.dumps(js, indent=1, default=str))
    print(md)




def strategy_section(meshes: list[Mesh], panel_labels: list[str], js: dict) -> list[str]:
    """Q7: other ways of making new data points from ONE case (grading,
    Reynolds number, initial field). Same test as Q6; here 'differs' is the
    DESIRABLE outcome -- a distinct data point."""
    md, js["strategies"] = ["\n## Q7 other variation strategies of one case\n"], {}
    groups = defaultdict(list)
    for m in meshes:
        groups[(m.geometry, m.family, m.level)].append(m)
    for (geom, fam, lvl), ms in sorted(groups.items()):
        variants = sorted((m for m in ms if m.variant), key=lambda m: m.variant)
        base = next((m for m in ms if m.jitter is None and m.variant is None), None)
        if base is None or not variants:
            continue
        md += compare_variants(f"### {geom} {fam} L{lvl}", base, variants,
                               lambda v: v.variant, panel_labels,
                               _rep_rho(ms, panel_labels), js["strategies"],
                               "'differs' = a distinct data point.")
    return md


# ---------------------------------------------------------------------------
# Q8 CONFIRMED comparisons (confirm.py): the conclusions rest on these
# ---------------------------------------------------------------------------
def confirmed(m: "Mesh") -> dict[str, tuple[float, float, int]] | None:
    """{config label: (mean rel, SEM, n)} from the confirmation runs only.
    Each run is divided by the default run of its own repetition (every
    repetition starts with the default), so drift between repetitions cancels.
    A failed / non-converged run counts as FAILED_REL."""
    from confirm import confirm_blocks
    blocks = confirm_blocks(m.rows)
    if not blocks:
        return None
    # Each run is divided by the default of its OWN block (pass, repetition).
    # Runs in a block without a default are discarded: a second confirm pass
    # once ran without defaults, and dividing by defaults from another pass
    # (other time, other load) made identical algorithms differ by ~25%.
    dflt = {(p, k): r[METRIC] for p, k, r in blocks
            if r["config_label"] == m.default_label and _good(r)}
    vals: dict[str, list[float]] = defaultdict(list)
    for p, k, r in blocks:
        d = dflt.get((p, k))
        if d is None:
            continue
        vals[r["config_label"]].append(r[METRIC] / d if _good(r) else FAILED_REL)
    if not vals:
        return None
    out = {}
    for lab, v in vals.items():
        sem = float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")
        out[lab] = (float(np.mean(v)), sem, len(v))
    return out


def confirmed_section(meshes: list["Mesh"], js: dict, study: Path) -> list[str]:
    md, js["confirmed"] = ["\n## Q8 CONFIRMED comparisons (fresh runs, 3 repetitions)\n",
                           "Candidates per group = each member's top configs + default, re-run "
                           "3x on every member (confirm.py). loss = mean rel on the target of "
                           "the source mesh's confirmed optimum minus the target's own confirmed "
                           "optimum; significant if > 2 SE. 'tied set' = configs within 2 SE of "
                           "a mesh's confirmed optimum.\n"], {}
    gfile = study / "confirm" / "groups.json"
    if not gfile.exists():
        return md + ["(no confirmation groups yet)\n"]
    groups = json.loads(gfile.read_text())
    by = {m.name: m for m in meshes}
    for g, members in sorted(groups.items()):
        conf = {n: confirmed(by[n]) for n in members if n in by}
        conf = {n: c for n, c in conf.items() if c and len([1 for v in c.values() if v[2] >= 2]) > 2}
        if len(conf) < 2:
            md.append(f"### {g}: not confirmed yet ({len(conf)} of {len(members)} meshes)\n")
            continue
        md.append(f"### {g} ({len(conf)} of {len(members)} meshes confirmed)\n")
        best, tied = {}, {}
        md.append("| mesh | confirmed best | rel ± SE | tied set size | best config |")
        md.append("|---|---|---|---|---|")
        for n, c in conf.items():
            b = min(c, key=lambda k: c[k][0])
            best[n] = b
            tied[n] = {k for k, v in c.items()
                       if v[0] - c[b][0] <= 2 * math.sqrt(np.nan_to_num(v[1]) ** 2
                                                         + np.nan_to_num(c[b][1]) ** 2)}
            md.append(f"| {n} | {c[b][0]:.3f} | ± {c[b][1]:.3f} | {len(tied[n])} | "
                      f"{short(by[n].config_of[b])} |")
        md.append("\n| source → target | loss of source optimum on target | ± SE | significant? | "
                  "source best in target's tied set? | tied-set overlap (Jaccard) |")
        md.append("|---|---|---|---|---|---|")
        names = list(conf)
        for a in names:
            for b in names:
                if a == b:
                    continue
                ca, cb = conf[a], conf[b]
                if best[a] not in cb:
                    continue
                loss = cb[best[a]][0] - cb[best[b]][0]
                se = math.sqrt(np.nan_to_num(cb[best[a]][1]) ** 2 + np.nan_to_num(cb[best[b]][1]) ** 2)
                sig = loss > 2 * se
                jac = len(tied[a] & tied[b]) / max(len(tied[a] | tied[b]), 1)
                fails = cb[best[a]][0] >= FAILED_REL - 1e-9
                md.append(f"| {a.replace(g.split(':')[1].split('_')[0] + '_', '')} → "
                          f"{b.replace(g.split(':')[1].split('_')[0] + '_', '')} | "
                          f"{'FAILS on target' if fails else f'{loss:+.3f}'} | "
                          f"{se:.3f} | {'**yes**' if sig else 'no'} | "
                          f"{'yes' if best[a] in tied[b] else 'no'} | {jac:.2f} |")
                js["confirmed"][f"{a}->{b}"] = {"loss": loss, "se": se, "significant": sig,
                                                "src_best_in_tied": best[a] in tied[b],
                                                "jaccard": jac}
        md.append("")
    return md


if __name__ == "__main__":
    main()
