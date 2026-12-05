"""Tools that cost real solver time. All EXPENSIVE tier, all locked by default.

Nothing here can run until the user types `/unlock <tool>` themselves. The
model cannot unlock them and is told so in the system prompt and again in the
refusal message from permissions.check.

The descriptions registered for these tools lead with their cost and name the
cheap alternative, because that text is what the model reads while choosing.
A model told "this costs hours and recommend_gamg answers the same question in
milliseconds" is much less likely to reach for it than one that sees only a
plausible function name.

Signatures here are pinned to the real ones in scripts/run_case.py and
scripts/bo_campaign.py -- both take a required work_dir / single case, which
is easy to get wrong from memory.
"""
from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path

from . import ledger
from .paths import scripts_path


def run_case(case_dir: str, config_json: str = "{}", cores: str = "",
             timeout_s: int = 1800) -> str:
    """Run the solver once on a case and measure what it actually cost."""
    root = Path(case_dir).expanduser().resolve()
    scripts_path()
    from gamg_config import GamgConfig
    from run_case import run_case as _run

    try:
        wanted = json.loads(config_json) if isinstance(config_json, str) else (config_json or {})
        cfg = GamgConfig(**wanted) if wanted else GamgConfig()
    except Exception as exc:
        return f"bad config -- {type(exc).__name__}: {exc}"

    # run_case requires an explicit work_dir and wipes it first; it never
    # touches the source case. A temp dir keeps that contract.
    with tempfile.TemporaryDirectory(prefix="accelfoam_run_") as tmp:
        work = Path(tmp) / root.name
        try:
            result = _run(
                src_case=root, work_dir=work, cfg=cfg,
                cores=(cores or None), timeout_s=timeout_s,
            )
        except Exception as exc:
            return f"run failed -- {type(exc).__name__}: {exc}"

    metrics = asdict(result) if is_dataclass(result) else dict(result)

    # Close the ledger loop. rel_cost needs a default-config baseline for this
    # case; we do not have one from a single run, so the raw p_solve_time is
    # recorded and report() computes a residual only when a baseline exists.
    rec = ledger.latest_rec_for(root)
    rec_id = rec["rec_id"] if rec else None
    ledger.record_measured(root, cfg.as_dict(), metrics, rec_id)

    summary = {k: metrics.get(k) for k in (
        "ok", "converged", "diverged", "simple_iterations", "p_iterations_total",
        "p_solve_time", "execution_time", "wall_time", "n_cells", "error",
    )}
    return json.dumps(summary, indent=2, default=str)


def bo_campaign(case_dir: str, n_trials: int = 200, cores: str = "",
                timeout_s: int = 900, out: str = "") -> str:
    """Run a full Bayesian-optimization campaign on ONE case. Hours to days."""
    root = Path(case_dir).expanduser().resolve()
    scripts_path()
    from bo_campaign import run_campaign

    out_path = Path(out).expanduser() if out else Path.cwd() / f"bo_{root.name}.jsonl"
    try:
        summary = run_campaign(
            case=root, out_path=out_path, n_trials=n_trials,
            cores=(cores or None), timeout_s=timeout_s,
        )
    except Exception as exc:
        return f"campaign failed -- {type(exc).__name__}: {exc}"

    return (f"campaign finished on {root.name}; trials written to {out_path}\n"
            f"{json.dumps(summary, indent=2, default=str)}")
