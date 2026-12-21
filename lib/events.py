"""Backlot event stream — append-only tool-event log per project.

Written by the BaseTool instrumentation layer (tools/base_tool.py) whenever a
tool executes against a project directory; consumed by the Backlot board's
watcher to power live activity and per-scene generating states.

Design rules:
- Observability must never break production: every public function swallows
  its own errors. A failed event write is silently dropped.
- Zero agent burden: project attribution is inferred from the tool's inputs
  (explicit ``project_dir`` or any path argument under the projects root).
- One definition of "project": a path belongs to the project the Backlot
  board shows for it (``backlot.discovery``), at any depth under the root.
  Folders that only organise projects never receive an ``events.jsonl``.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from backlot.discovery import (
    LEGACY_CONTENT_DIRS,
    RENDERS_DIR,
    contains_project,
    extra_exclude_patterns,
    find_owner,
    is_excluded_dir_name,
)
from lib.paths import PROJECTS_DIR, REPO_ROOT  # single source of truth

EVENTS_FILENAME = "events.jsonl"
# Only workspace folders can bootstrap a flat project. Other exclusions
# (materials, caches, user patterns) do not identify a workspace.
_FLAT_WORK_DIRS = LEGACY_CONTENT_DIRS | {RENDERS_DIR, ".hyperframes"}

# Thread-level serialization only. Cross-PROCESS appends are unsynchronized
# by design: single-line O_APPEND writes rarely tear, and read_events skips
# malformed lines, so a torn line degrades to one missing activity entry.
_write_lock = threading.Lock()

# Input keys checked (in order) when inferring the project a tool call
# belongs to. Explicit project keys win over path inference.
_EXPLICIT_PROJECT_KEYS = ("project_dir", "project_path")
# Keys whose value is itself a directory (the rest name a file inside one).
_DIRECTORY_KEYS = frozenset({"project_dir", "project_path", "output_dir"})
_PATH_HINT_KEYS = (
    "output_path",
    "output_dir",
    "output_file",
    "input_path",
    "video_path",
    "audio_path",
    "image_path",
    "file_path",
)


def _relative_parts(value: str | Path, projects_root: Path) -> Optional[tuple[str, ...]]:
    """Parts of ``value`` below the resolved root, or None when it is not there.

    Resolving first is the boundary check: ``..`` segments and symlinks are
    followed to where the path really lands, so one that leaves the root is
    simply not under it.
    """
    try:
        rel = Path(value).resolve().relative_to(projects_root)
    except (ValueError, OSError):
        return None
    return rel.parts or None


def _new_flat_workspace(
    projects_root: Path,
    parts: tuple[str, ...],
    names_directory: bool,
    patterns: tuple[str, ...],
) -> Optional[tuple[str, ...]]:
    """Flat-layout compatibility: the top-level workspace a call is starting.

    A folder directly under the root that nothing marks as a project yet (or
    that does not exist yet) has always been attributed — that is how a flat
    workspace gets its first events. It is kept only where the path cannot
    belong to anything else: the folder itself, a file straight inside it, or
    something in one of its working folders — and never when a project lives
    further down. A path through an unknown nested folder is left
    unattributed rather than charged to the folder above it, which may well
    be a category.
    """
    first = parts[0]
    if is_excluded_dir_name(first, patterns):
        return None
    top = projects_root / first
    if top.is_symlink():
        return None
    # Folders below ``first`` that the path goes through: all of it when the
    # value is a directory, everything but the file name otherwise.
    is_directory = names_directory or projects_root.joinpath(*parts).is_dir()
    below = parts[1:] if is_directory else parts[1:-1]
    if below and below[0].casefold() not in _FLAT_WORK_DIRS:
        return None
    if not top.exists():
        return (first,)  # emit_event only writes once the folder exists
    if not top.is_dir() or contains_project(top, patterns):
        return None
    return (first,)


def _owner_parts(
    projects_root: Path,
    parts: tuple[str, ...],
    names_directory: bool,
) -> Optional[tuple[str, ...]]:
    """Root-relative parts of the project directory owning ``parts``."""
    patterns = extra_exclude_patterns()
    owner = find_owner(projects_root, parts, patterns)
    if owner is not None:
        return owner.path.relative_to(projects_root).parts
    return _new_flat_workspace(projects_root, parts, names_directory, patterns)


def infer_project_dir(inputs: Any) -> Optional[Path]:
    """Best-effort: which project directory does this tool call belong to?

    Each input is mapped to the project that owns it by the board's
    discovery rules — at any depth, so ``<root>/类型/项目/renders/build``
    attributes to ``<root>/类型/项目`` and two same-named projects in
    different folders stay apart. The first input that names a project
    decides (explicit keys before path hints). A path owned by no project (a
    category, a delivery wrapper, a material library, an unknown nested
    folder, anything outside the root) attributes nothing and the next input
    is tried.

    Returns None when the call can't be attributed — the event is then
    simply not emitted (principle: never guess loudly, never fail).
    """
    if not isinstance(inputs, dict):
        return None
    try:
        # Only paths under the canonical projects root are attributable —
        # an explicit project_dir pointing elsewhere (HyperFrames workspace,
        # arbitrary user dir) must not receive an events.jsonl.
        projects_root = PROJECTS_DIR.resolve()
        for key in _EXPLICIT_PROJECT_KEYS + _PATH_HINT_KEYS:
            value = inputs.get(key)
            if not isinstance(value, (str, Path)) or not str(value):
                continue
            parts = _relative_parts(value, projects_root)
            if parts is None:
                continue
            owner = _owner_parts(projects_root, parts, key in _DIRECTORY_KEYS)
            if owner:
                return PROJECTS_DIR.joinpath(*owner)
    except Exception:
        return None
    return None


def _no_follow_opener(path: str, flags: int) -> int:
    """``open()`` opener that refuses to follow a symlink at ``path``.

    Closes the gap between the symlink check and the open where the platform
    has ``O_NOFOLLOW``; elsewhere the check alone applies.
    """
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), 0o666)


def emit_event(project_dir: Path | str, payload: dict[str, Any]) -> None:
    """Append one event to the project's events.jsonl. Never raises.

    Writes only into an EXISTING project directory — a typo'd path must not
    spawn a ghost project on the board — and only into a real one: a
    symlinked directory or a symlinked events.jsonl is never written through,
    so a link cannot redirect the log outside the project.
    """
    try:
        project_dir = Path(project_dir)
        if project_dir.is_symlink() or not project_dir.is_dir():
            return
        path = project_dir / EVENTS_FILENAME
        if path.is_symlink():
            return
        entry = {"ts": datetime.now(timezone.utc).isoformat()}
        entry.update({k: v for k, v in payload.items() if v is not None})
        line = json.dumps(entry, default=str)
        with _write_lock:
            with open(path, "a", encoding="utf-8", opener=_no_follow_opener) as f:
                f.write(line + "\n")
    except Exception:
        pass


def read_events(project_dir: Path | str, limit: Optional[int] = None) -> list[dict[str, Any]]:
    """Read events for a project (oldest first). Tolerates malformed lines.

    A symlinked events.jsonl is not the project's own log and reads as empty.
    """
    path = Path(project_dir) / EVENTS_FILENAME
    if path.is_symlink() or not path.exists():
        return []
    events: list[dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    if limit is not None:
        return events[-limit:]
    return events
