"""One JSON file per analysis in `data/results/`. Reading is `json.load`.

No database of any kind, by design (CLAUDE.md hard rule 7). There is no listing
endpoint, so nothing here indexes or scans — `load()` exists so `/jobs/{id}/result`
survives a restart, and that is all.

`schema_version` and `prompt_version` are mandatory in every file. Without them a
folder of results from different prompt iterations is uninterpretable, which is
exactly what M8 tuning depends on.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.schema import SCHEMA_VERSION


def result_path(results_dir: Path, job_id: str, created_at: datetime) -> Path:
    stamp = created_at.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return results_dir / f"{stamp}-{job_id}.json"


def save(
    results_dir: Path,
    *,
    job_id: str,
    filename: str,
    created_at: datetime,
    duration_s: float,
    status: str,
    prompt_version: str,
    raw_text: str,
    analysis: dict[str, Any] | None,
    timings: dict[str, float],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write the result file. Returns its path."""
    results_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "job_id": job_id,
        "filename": filename,
        "created_at": created_at.astimezone(timezone.utc).isoformat(),
        "duration_s": round(duration_s, 3),
        "schema_version": SCHEMA_VERSION,
        "prompt_version": prompt_version,
        "status": status,
        "analysis": analysis,
        "raw_text": raw_text,
        "timings": {k: round(v, 3) for k, v in timings.items()},
        **(extra or {}),
    }
    path = result_path(results_dir, job_id, created_at)
    # Write-then-rename: a reader must never see a half-written file.
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    tmp.replace(path)
    return path


def load(results_dir: Path, job_id: str) -> dict[str, Any] | None:
    matches = sorted(results_dir.glob(f"*-{job_id}.json"))
    if not matches:
        return None
    return json.loads(matches[-1].read_text())