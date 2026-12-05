"""The recommendation ledger: what the harness exists to produce.

Every recommendation this harness emits is a free datapoint against the
questions CLAUDE.md Sec 3.1 and Sec 9.1 leave open -- is the model calibrated,
how often does it abstain, what fraction of the achievable speedup does it
actually capture. But only if something records it as a STRUCTURED OBJECT
rather than as prose in a chat transcript.

That is the difference between this harness and a general-purpose agent
driving the same tools. A transcript can be grepped, but you are then
reverse-engineering events out of whatever phrasing the model chose that day.
Here the tools write the ledger as a side effect, unconditionally, and the
model is not consulted about whether to do it.

The lifecycle of one entry:

    recommended  ->  applied  ->  measured
    (predict.py)     (written     (a real solver run closed
                      to fvSolution)  the loop)

Most entries stop at `recommended`, and that is itself a finding: it means
users are not taking the advice, or not measuring it. An entry that reaches
`measured` yields a prediction residual, which is the thing no amount of
offline validation can give you -- it is measured on a case the checkpoint
never saw, in the wild.

Storage is append-only JSONL at ~/.accelfoam/ledger.jsonl. Append-only
because a ledger you can rewrite is not evidence; later entries supersede
earlier ones by rec_id rather than editing them in place.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
import uuid
from pathlib import Path

from . import paths


def _checkpoint_fingerprint() -> dict:
    """Identify WHICH model made a prediction.

    Without this the ledger is close to useless the first time the checkpoint
    is retrained: residuals from two different models would pool together and
    the aggregate would describe neither.
    """
    path = Path(paths.CHECKPOINT)
    if not path.exists():
        return {"checkpoint": str(path), "sha256": None, "mtime": None}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return {
        "checkpoint": str(path),
        "sha256": digest.hexdigest()[:16],
        "mtime": path.stat().st_mtime,
    }


def _machine() -> dict:
    """Machine identity.

    cost_regressor_design.md's "The label" section is explicit that rel_cost
    normalizes out uniform per-machine speed but NOT cross-machine reordering
    of smoothers (cache and memory-bandwidth effects). So a residual measured
    here is only comparable to another one from the same box. Recording this
    is what lets that comparison be checked rather than assumed.
    """
    return {
        "host": platform.node(),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
    }


def _append(entry: dict) -> None:
    path = Path(paths.LEDGER_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def record_recommendation(case_dir, result: dict) -> str:
    """Log a prediction. Returns the rec_id that later events refer back to."""
    rec_id = uuid.uuid4().hex[:12]
    _append({
        "event": "recommended",
        "rec_id": rec_id,
        "ts": time.time(),
        "case_dir": str(Path(case_dir).resolve()),
        "recommended_config": result.get("recommended_config"),
        "predicted_rel_cost": result.get("predicted_rel_cost"),
        "abstained_to_default": result.get("abstained_to_default"),
        "n_candidates": result.get("n_candidates"),
        "trained_on": result.get("trained_on"),
        "case_meta": result.get("case_meta"),
        "model": _checkpoint_fingerprint(),
        "machine": _machine(),
    })
    return rec_id


def record_applied(case_dir, applied_config: dict, rec_id: str | None = None) -> None:
    """Log that a config was actually written into a case's fvSolution.

    rec_id links it back to the prediction that suggested it. When it is None
    the user hand-picked a config instead of taking the recommendation -- also
    worth knowing, so it is recorded rather than dropped.
    """
    _append({
        "event": "applied",
        "rec_id": rec_id,
        "ts": time.time(),
        "case_dir": str(Path(case_dir).resolve()),
        "applied_config": applied_config,
        "followed_recommendation": rec_id is not None,
    })


def record_measured(case_dir, config_used: dict, metrics: dict,
                    rec_id: str | None = None) -> None:
    """Log a real measured cost -- the event that closes a loop."""
    _append({
        "event": "measured",
        "rec_id": rec_id,
        "ts": time.time(),
        "case_dir": str(Path(case_dir).resolve()),
        "config": config_used,
        "metrics": metrics,
        "machine": _machine(),
    })


def read_all() -> list[dict]:
    path = Path(paths.LEDGER_PATH)
    if not path.exists():
        return []
    entries = []
    for line in path.read_text().splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue          # tolerate a half-written final line
    return entries


def latest_rec_for(case_dir) -> dict | None:
    """The most recent recommendation for a case, so `apply` can link to it
    without the model having to carry a rec_id around in its context."""
    target = str(Path(case_dir).resolve())
    for entry in reversed(read_all()):
        if entry.get("event") == "recommended" and entry.get("case_dir") == target:
            return entry
    return None


def report() -> dict:
    """Aggregate the ledger into the numbers Sec 9.1 actually asks for."""
    entries = read_all()
    recs = [e for e in entries if e.get("event") == "recommended"]
    applied = [e for e in entries if e.get("event") == "applied"]
    measured = [e for e in entries if e.get("event") == "measured"]

    abstentions = sum(1 for r in recs if r.get("abstained_to_default"))

    # Close the loop where we can: a measured entry carrying a rec_id can be
    # compared against what that rec_id predicted.
    by_id = {r["rec_id"]: r for r in recs if r.get("rec_id")}
    residuals = []
    for m in measured:
        rec = by_id.get(m.get("rec_id"))
        if not rec:
            continue
        predicted = rec.get("predicted_rel_cost")
        actual = (m.get("metrics") or {}).get("rel_cost")
        if predicted is not None and actual is not None:
            residuals.append({
                "rec_id": m["rec_id"],
                "case_dir": m.get("case_dir"),
                "predicted": predicted,
                "actual": actual,
                "error": actual - predicted,
            })

    summary = {
        "recommendations": len(recs),
        "abstentions": abstentions,
        "abstention_rate": (abstentions / len(recs)) if recs else None,
        "applied": len(applied),
        "followed_recommendation": sum(1 for a in applied if a.get("followed_recommendation")),
        "measured": len(measured),
        "closed_loops": len(residuals),
        "residuals": residuals,
    }
    if residuals:
        errors = [abs(r["error"]) for r in residuals]
        summary["mean_abs_error"] = sum(errors) / len(errors)
        summary["worst_case"] = max(residuals, key=lambda r: abs(r["error"]))
    return summary
