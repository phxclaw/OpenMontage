"""Job records: the local memory that keeps one asset from being paid for twice.

Hi3D deducts credits when a task is submitted. A record is therefore written
next to the output *before* the submit request and updated as the task moves.
While it shows a submission that may still produce a result, the tool refuses
to submit again for the same output path.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


# Submissions known to have produced nothing: refused before a task existed, or refunded.
RESUBMITTABLE_STATUSES = frozenset({"rejected", "failed"})
UNREADABLE = "unreadable"


def job_path(output: Path) -> Path:
    return output.with_name(f"{output.stem}.hi3d-job.json")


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


def lock_path(path: Path) -> Path:
    return path.with_name(path.name + ".lock")


@contextmanager
def submission_lock(path: Path) -> Iterator[bool]:
    """Hold the exclusive right to submit for this record. Yields False when another run holds it.

    Reading the record, deciding, and sending the paid request all happen
    under this lock, which is what stops two concurrent runs from both paying
    for the same output. A lock left by a killed run blocks until it is removed.
    """
    lock = lock_path(path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        yield False
        return
    try:
        yield True
    finally:
        lock.unlink(missing_ok=True)


def blocks_resubmit(record: dict[str, Any] | None) -> bool:
    return record is not None and record.get("status") not in RESUBMITTABLE_STATUSES
