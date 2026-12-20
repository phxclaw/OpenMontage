"""Job records: the local memory that keeps one asset from being paid for twice.

A record is written next to the output *before* the billable create request and
updated as the task moves. While it shows a submission that may still produce a
result, the tool refuses to submit again for the same output path.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# Submissions that are known to have produced nothing billable or usable.
RESUBMITTABLE_STATUSES = frozenset({"rejected", "failed", "cancelled", "expired"})
UNREADABLE = "unreadable"


def job_path(output: Path) -> Path:
    return output.with_name(f"{output.stem}.seed3d-job.json")


def read_job(path: Path) -> dict[str, Any] | None:
    """Return the record, ``None`` when there is none, or an ``unreadable`` marker."""
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None
    return record if isinstance(record, dict) else {"status": UNREADABLE}


def write_job(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    partial.replace(path)


def claim_job(path: Path, record: dict[str, Any], *, replace: bool) -> bool:
    """Record a new submission. Without ``replace`` this fails if a record already exists.

    The exclusive create is what stops two concurrent runs from both paying
    for the same output.
    """
    if replace:
        write_job(path, record)
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(record, indent=2, ensure_ascii=False))
    except FileExistsError:
        return False
    return True


def blocks_resubmit(record: dict[str, Any] | None) -> bool:
    return record is not None and record.get("status") not in RESUBMITTABLE_STATUSES
