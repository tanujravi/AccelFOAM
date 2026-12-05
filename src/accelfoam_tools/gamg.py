"""The flagship: recommend a GAMG configuration, and write it.

recommend_gamg wraps predict.py's recommend(), which is an argmin over the
frozen cost regressor -- a few hundred forward passes, milliseconds, no CFD.
CLAUDE.md Sec 3 permits this explicitly; it is the thing the harness exists to
dispatch to, and the answer to "optimize my GAMG settings".

Two things this wrapper must never do, both learned from the design docs:

  1. Swallow `abstained_to_default`. Sec 3.1 makes abstention mandatory and a
     success. Presenting an abstention as a speedup would be a lie about the
     one guarantee the system offers.
  2. Swallow `warning`. The shipped checkpoint was trained on 3 base cases with
     none held out; train_deployable.py's own docstring calls it "a stopgap for
     immediate use, not a result".
"""
from __future__ import annotations

import json
from pathlib import Path

from . import ledger, paths
from .casestate import dump_status, looks_like_case
from .paths import scripts_path


def recommend_gamg(case_dir: str, top: int = 5) -> str:
    """Recommend GAMG settings for a case. Milliseconds. Runs no solver."""
    root = Path(case_dir).expanduser()
    if not looks_like_case(root):
        return (f"{root} does not look like an OpenFOAM case "
                f"(no system/ and constant/ directories).")

    status = dump_status(root)
    if not status["present"]:
        return (f"{root} has no pMatrixDump/, which recommend_gamg reads. "
                f"Run prepare_case on it first -- that costs about half a second.")
    if status["stale"]:
        return (
            f"REFUSING: {root}'s pMatrixDump/ is stale -- {status['reason']}.\n"
            f"The dump is taken from the initial field, so a recommendation from it "
            f"would describe the case as it was before those edits. Re-run "
            f"prepare_case, then ask again."
        )

    scripts_path()
    from predict import recommend
    from gamg_config import GamgConfig, read_config_back

    try:
        result = recommend(root, paths.CHECKPOINT)
    except Exception as exc:
        return f"recommend failed -- {type(exc).__name__}: {exc}"

    # The corpus was generated at a single fixed tolerance/relTol, because
    # loosening them makes a config "faster" only by solving a weaker problem
    # (bo_campaign.py says so explicitly). So rel_cost is only meaningful at
    # those values. If the case ships different ones, applying a recommended
    # config would silently change the convergence criterion -- flag it rather
    # than let it read as a speedup.
    tolerance_note = ""
    try:
        current = read_config_back(root)
        default = GamgConfig()
        drift = [
            (key, current.get(key), getattr(default, key))
            for key in ("tolerance", "relTol")
            if key in current and float(current[key]) != float(getattr(default, key))
        ]
        if drift:
            details = "; ".join(f"{k}: case has {have}, model assumes {want}"
                                for k, have, want in drift)
            tolerance_note = (
                f"\nTOLERANCE MISMATCH -- {details}.\n"
                f"Every training run used the model's values, so the predicted "
                f"rel_cost does not describe this case at its own tolerance. "
                f"Applying a recommendation as-is would LOOSEN the convergence "
                f"criterion, which is not a speedup -- it solves a weaker problem. "
                f"Tell the user, and preserve their tolerance when applying."
            )
    except Exception:
        pass

    rec_id = ledger.record_recommendation(root, result)

    lines = [
        f"case: {result['case_dir']}",
        f"checkpoint trained on: {', '.join(result['trained_on'])}",
        f"candidates scored: {result['n_candidates']}",
        "",
    ]
    if result["abstained_to_default"]:
        lines += [
            "ABSTAINED TO DEFAULT.",
            "The model did not find a configuration it predicts will beat OpenFOAM's",
            "default on this case, so the default stands. Per CLAUDE.md Sec 3.1 this is",
            "a success, not a failure -- report it as such, and do not describe it as a",
            "speedup.",
        ]
    else:
        lines += [
            f"RECOMMENDED (predicted rel_cost = {result['predicted_rel_cost']:.3f}, "
            f"i.e. {(1 - result['predicted_rel_cost']) * 100:.0f}% predicted reduction "
            f"in pressure-solve time vs the default):",
            f"  {json.dumps(result['recommended_config'])}",
        ]
    lines += ["", f"top {top} candidates by predicted cost:"]
    for entry in result["ranked_candidates"][:top]:
        cfg = entry["config"]
        lines.append(
            f"  {entry['predicted_rel_cost']:.3f}  "
            f"{cfg['smoother']}/{cfg['agglomerator']}/"
            f"nCellsInCoarsest={cfg['nCellsInCoarsestLevel']}"
        )

    lines += [
        "",
        f"WARNING: {result['warning']}{tolerance_note}",
        "",
        "These are PREDICTIONS from a frozen model, not measurements.",
        f"ledger rec_id: {rec_id}",
    ]
    return "\n".join(lines)


def write_gamg_config(case_dir: str, config_json: str) -> str:
    """Write a GAMG config into a case's system/fvSolution p block."""
    root = Path(case_dir).expanduser()
    if not looks_like_case(root):
        return f"{root} does not look like an OpenFOAM case."

    try:
        wanted = json.loads(config_json) if isinstance(config_json, str) else config_json
    except json.JSONDecodeError as exc:
        return f"config must be a JSON object -- {exc}"

    scripts_path()
    from gamg_config import GamgConfig, write_config, read_config_back

    try:
        before = read_config_back(root)
    except Exception:
        before = {}

    known = {f for f in GamgConfig.__dataclass_fields__}
    unknown = set(wanted) - known
    if unknown:
        return (f"unknown GAMG settings: {sorted(unknown)}. "
                f"Valid keys: {sorted(known)}")

    # Preserve the case's own tolerance/relTol unless the caller explicitly
    # asked to change them. GamgConfig's defaults are the CORPUS values, so
    # taking them blindly would rewrite a stricter criterion into a looser one
    # as a side effect of a solver-settings change.
    preserved = []
    for key in ("tolerance", "relTol"):
        if key not in wanted and key in before:
            try:
                if float(before[key]) != float(getattr(GamgConfig(), key)):
                    wanted[key] = float(before[key])
                    preserved.append(f"{key}={before[key]}")
            except (TypeError, ValueError):
                pass

    try:
        cfg = GamgConfig(**wanted)
        write_config(root, cfg)
        after = read_config_back(root)     # the module's own verification guard
    except Exception as exc:
        return f"write failed -- {type(exc).__name__}: {exc}"

    rec = ledger.latest_rec_for(root)
    rec_id = None
    if rec and rec.get("recommended_config"):
        # Only claim the user followed the recommendation if what was written
        # actually matches it.
        if all(rec["recommended_config"].get(k) == v for k, v in wanted.items()):
            rec_id = rec["rec_id"]
    ledger.record_applied(root, cfg.as_dict(), rec_id)

    changed = [f"  {k}: {before.get(k, '-')} -> {after.get(k, '-')}"
               for k in sorted(set(before) | set(after))
               if before.get(k) != after.get(k)]

    return "\n".join([
        f"wrote the p solver block of {root}/system/fvSolution",
        "changed:" if changed else "no effective change (already at these settings)",
        *changed,
        "",
        "Verified by reading the block back.",
        (f"Kept the case's own {', '.join(preserved)} rather than the corpus default."
         if preserved else ""),
        ("Linked to recommendation " + rec_id) if rec_id
        else "Not linked to a recommendation (hand-picked config).",
    ])


def ledger_report() -> str:
    """Summarise the recommendation ledger: abstention rate, closed loops."""
    summary = ledger.report()
    if not summary["recommendations"]:
        return "The ledger is empty -- no recommendations made yet."

    lines = [
        f"recommendations:        {summary['recommendations']}",
        f"  abstained to default: {summary['abstentions']} "
        f"({summary['abstention_rate']:.0%})",
        f"applied to a case:      {summary['applied']} "
        f"({summary['followed_recommendation']} followed the recommendation)",
        f"measured by a real run: {summary['measured']}",
        f"closed loops:           {summary['closed_loops']}",
    ]
    if summary.get("mean_abs_error") is not None:
        lines.append(f"mean |predicted - actual| rel_cost: {summary['mean_abs_error']:.3f}")
        worst = summary["worst_case"]
        lines.append(
            f"worst: predicted {worst['predicted']:.3f}, actual {worst['actual']:.3f} "
            f"({worst['case_dir']})"
        )
    else:
        lines.append(
            "No closed loops yet, so there is no measured accuracy to report -- "
            "predictions have not been checked against real runs."
        )
    return "\n".join(lines)
