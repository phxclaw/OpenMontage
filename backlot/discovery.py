"""Recursive project discovery under the single projects root.

``OPENMONTAGE_PROJECTS_DIR`` may point at a library organised in folders
(``<type>/<project>``, ``<type>/<series>/<project>``,
``<type>/<project>/<workspace>``, ...). Discovery walks the whole tree, at any
depth, and reports the directories that are actual OpenMontage workspaces —
never the folders that merely organise them.

A project is identified by its POSIX path relative to the root
(``冷笑话/penguin-joke``). That id is unique by construction, so two projects
with the same folder name in different categories never collide, and a
project directly under the root keeps its historical single-segment id.

Recognition is marker-based:

* strong markers — ``project.json`` or ``checkpoint_<stage>.json``. The
  directory is a project and is not searched any further.
* weak markers — ``events.jsonl`` or a ``renders/`` directory. The directory
  is a project unless a project is found beneath it (deepest wins), so a
  delivery folder that wraps the real workspace stays a plain folder.
* legacy — a directory directly under the root holding loose board content
  (``artifacts/``, ``assets/``, ``snapshots/`` or a video file) and no project
  beneath it, as the flat layout always allowed.

``find_owner`` answers the reverse question — which project owns this path —
by the same rules, reading only the folders along that path. Tool-event
attribution (``lib/events.py``) uses it, so a tool call is logged to exactly
the project the board shows for its files.

Everything here is read-only. Symlinked directories are never followed, so a
link cannot pull a directory from outside the root into the library.
"""

from __future__ import annotations

import fnmatch
import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

PROJECT_MARKER_FILE = "project.json"
CHECKPOINT_PREFIX = "checkpoint_"
CHECKPOINT_SUFFIX = ".json"
EVENTS_FILE = "events.jsonl"
RENDERS_DIR = "renders"

KIND_STANDARD = "standard"
KIND_LIGHTWEIGHT = "lightweight"
KIND_LEGACY = "legacy"

# Extra folder-name patterns (comma separated, fnmatch syntax) to leave out.
EXCLUDE_ENV_VAR = "OPENMONTAGE_PROJECTS_EXCLUDE"

# Folder names that are a project's own working directories or build noise.
# They are never a project and never searched.
NON_PROJECT_DIR_NAMES = frozenset({
    "node_modules", "__pycache__", "renders", "tmp", "temp", "cache",
    "assets", "artifacts", "history", "snapshots", "exports", "revisions",
    "materials",
})

# A folder whose name starts or ends with one of these is a material library
# ("素材", "制作素材", "素材库"): its sub-folders are source media, not projects.
MATERIAL_NAME_AFFIXES = ("素材",)

HIDDEN_PREFIXES = (".", "_")

LEGACY_CONTENT_DIRS = frozenset({"artifacts", "assets", "snapshots"})
LEGACY_VIDEO_EXT = frozenset({".mp4", ".webm", ".mov"})

_FORBIDDEN_ID_CHARS = ("\\", ":", "\x00")


class InvalidProjectId(ValueError):
    """The id is not a clean relative path (traversal, drive, empty part)."""


@dataclass(frozen=True)
class ProjectRef:
    """One discovered project: its stable id, its directory, how it was found."""

    project_id: str
    path: Path
    kind: str

    @property
    def name(self) -> str:
        return self.path.name


@dataclass(frozen=True)
class _DirFacts:
    """What one ``scandir`` pass says about a directory."""

    strong: bool
    weak: bool
    legacy_content: bool
    subdirs: tuple[str, ...]


def normalize_key(value: str) -> str:
    """Comparison key for ids/paths: NFC, so NFD-reporting filesystems match."""
    return unicodedata.normalize("NFC", value)


def extra_exclude_patterns(raw: Optional[str] = None) -> tuple[str, ...]:
    """Patterns from ``OPENMONTAGE_PROJECTS_EXCLUDE`` (or ``raw``)."""
    value = os.environ.get(EXCLUDE_ENV_VAR, "") if raw is None else raw
    return tuple(part.strip().casefold() for part in value.split(",") if part.strip())


def is_excluded_dir_name(name: str, extra_patterns: Iterable[str] = ()) -> bool:
    """True for folders that can never be (or contain) a project."""
    if not name or name.startswith(HIDDEN_PREFIXES):
        return True
    folded = normalize_key(name).casefold()
    if folded in NON_PROJECT_DIR_NAMES:
        return True
    if any(folded.startswith(affix) or folded.endswith(affix) for affix in MATERIAL_NAME_AFFIXES):
        return True
    return any(fnmatch.fnmatchcase(folded, pattern) for pattern in extra_patterns)


def _is_checkpoint_name(name: str) -> bool:
    return (
        name.startswith(CHECKPOINT_PREFIX)
        and name.endswith(CHECKPOINT_SUFFIX)
        and len(name) > len(CHECKPOINT_PREFIX) + len(CHECKPOINT_SUFFIX)
    )


def _inspect(directory: Path) -> Optional[_DirFacts]:
    """Markers and real sub-directories of ``directory`` (None if unreadable)."""
    strong = weak = legacy = False
    subdirs: list[str] = []
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                name = entry.name
                try:
                    if entry.is_dir(follow_symlinks=False):
                        subdirs.append(name)
                        if name == RENDERS_DIR:
                            weak = True
                        if name in LEGACY_CONTENT_DIRS:
                            legacy = True
                    elif entry.is_file(follow_symlinks=False):
                        if name == PROJECT_MARKER_FILE or _is_checkpoint_name(name):
                            strong = True
                        elif name == EVENTS_FILE:
                            weak = True
                        elif os.path.splitext(name)[1].lower() in LEGACY_VIDEO_EXT:
                            legacy = True
                except OSError:
                    continue
    except OSError:
        return None
    return _DirFacts(strong=strong, weak=weak, legacy_content=legacy, subdirs=tuple(sorted(subdirs)))


def _own_kind(facts: _DirFacts, depth: int) -> Optional[str]:
    """Kind of a directory that has no project beneath it."""
    if facts.strong:
        return KIND_STANDARD
    if facts.weak:
        return KIND_LIGHTWEIGHT
    if depth == 1 and facts.legacy_content:
        return KIND_LEGACY
    return None


def _walk(
    directory: Path,
    parts: tuple[str, ...],
    facts: _DirFacts,
    patterns: tuple[str, ...],
) -> list[ProjectRef]:
    """Projects strictly beneath ``directory`` (which is not itself strong)."""
    found: list[ProjectRef] = []
    for name in facts.subdirs:
        if is_excluded_dir_name(name, patterns):
            continue
        child = directory / name
        child_facts = _inspect(child)
        if child_facts is None:
            continue
        child_parts = parts + (name,)
        if child_facts.strong:
            found.append(ProjectRef("/".join(child_parts), child, KIND_STANDARD))
            continue
        nested = _walk(child, child_parts, child_facts, patterns)
        if nested:
            found.extend(nested)
            continue
        kind = _own_kind(child_facts, len(child_parts))
        if kind is not None:
            found.append(ProjectRef("/".join(child_parts), child, kind))
    return found


def discover_projects(
    root: Path,
    exclude_patterns: Optional[Iterable[str]] = None,
) -> list[ProjectRef]:
    """Every project under ``root``, at any depth, sorted by id."""
    root = Path(root)
    patterns = extra_exclude_patterns() if exclude_patterns is None else tuple(exclude_patterns)
    facts = _inspect(root)
    if facts is None:
        return []
    return sorted(_walk(root, (), facts, patterns), key=lambda ref: ref.project_id)


def split_project_id(project_id: str) -> tuple[str, ...]:
    """Validated path segments of a project id.

    Raises :class:`InvalidProjectId` for anything that is not a plain
    relative path: empty parts, ``.``/``..``, backslashes, drive letters.
    """
    if not isinstance(project_id, str) or not project_id:
        raise InvalidProjectId("empty project id")
    if any(char in project_id for char in _FORBIDDEN_ID_CHARS):
        raise InvalidProjectId(f"invalid project id: {project_id!r}")
    parts = tuple(project_id.split("/"))
    if any(part in ("", ".", "..") for part in parts):
        raise InvalidProjectId(f"invalid project id: {project_id!r}")
    return parts


def resolve_project(
    root: Path,
    project_id: str,
    exclude_patterns: Optional[Iterable[str]] = None,
) -> Optional[ProjectRef]:
    """The project ``project_id`` names, by the same rules as discovery.

    Returns None when the path is not a project (a category folder, a folder
    inside a project, a symlink, something outside the root). Raises
    :class:`InvalidProjectId` for malformed ids. Only the candidate's own
    ancestors and subtree are read, so this stays cheap on large libraries.
    """
    parts = split_project_id(project_id)
    patterns = extra_exclude_patterns() if exclude_patterns is None else tuple(exclude_patterns)
    root = Path(root)
    current = root
    facts: Optional[_DirFacts] = None
    for index, part in enumerate(parts):
        if is_excluded_dir_name(part, patterns):
            return None
        current = current / part
        try:
            if current.is_symlink() or not current.is_dir():
                return None
        except OSError:
            return None
        facts = _inspect(current)
        if facts is None:
            return None
        is_last = index == len(parts) - 1
        if facts.strong and not is_last:
            return None  # the id points inside another project
    if facts is None:
        return None
    kind = _own_kind(facts, len(parts))
    if kind is None:
        return None  # an organising folder: nothing marks it as a project
    if kind != KIND_STANDARD and _walk(current, parts, facts, patterns):
        return None  # wraps a real project further down (deepest wins)
    return ProjectRef(project_id, current, kind)


def _contains_project(
    directory: Path,
    depth: int,
    facts: _DirFacts,
    patterns: tuple[str, ...],
) -> bool:
    """True when a project lies strictly beneath ``directory``.

    The same verdict as ``bool(_walk(...))``, but it stops at the first
    project: a category is recognised by one of its projects, not all of them.
    ``depth`` is how many folders ``directory`` is below the root.
    """
    unmarked: list[tuple[Path, _DirFacts]] = []
    for name in facts.subdirs:
        if is_excluded_dir_name(name, patterns):
            continue
        child = directory / name
        child_facts = _inspect(child)
        if child_facts is None:
            continue
        if _own_kind(child_facts, depth + 1) is not None:
            return True  # the child itself, or whatever it wraps
        unmarked.append((child, child_facts))
    return any(
        _contains_project(child, depth + 1, child_facts, patterns)
        for child, child_facts in unmarked
    )


def contains_project(
    directory: Path,
    exclude_patterns: Optional[Iterable[str]] = None,
) -> bool:
    """True when a folder below the root has a project somewhere inside it.

    For a folder that is itself beneath the root (a category, a wrapper, a
    candidate workspace) — not for the root. Reads the folder's subtree only
    until the first project turns up.
    """
    patterns = extra_exclude_patterns() if exclude_patterns is None else tuple(exclude_patterns)
    directory = Path(directory)
    facts = _inspect(directory)
    if facts is None:
        return False
    return _contains_project(directory, 1, facts, patterns)


def find_owner(
    root: Path,
    parts: Iterable[str],
    exclude_patterns: Optional[Iterable[str]] = None,
) -> Optional[ProjectRef]:
    """The project that owns the root-relative path ``parts``, or None.

    ``parts`` may name anything under the root: a project directory, a file
    deep inside one, a path that does not exist yet. The answer follows the
    discovery rules exactly — the first strong marker on the way down owns
    the path, otherwise the deepest weakly marked (or top-level legacy) folder
    does, unless that folder wraps a project — so a category, a delivery
    wrapper or a material library never owns anything.

    This is a lookup, not a scan: it reads the directories along the path and,
    for a candidate that is not a standard workspace, that candidate's own
    subtree until a first project is found. The path is taken as written
    (symlinks are not followed), so resolve it first if it must not leave the
    root.
    """
    patterns = extra_exclude_patterns() if exclude_patterns is None else tuple(exclude_patterns)
    current = Path(root)
    walked: tuple[str, ...] = ()
    candidate: Optional[tuple[ProjectRef, _DirFacts, int]] = None
    for part in parts:
        if is_excluded_dir_name(part, patterns):
            break  # a working folder: nothing below it is a project
        current = current / part
        try:
            if current.is_symlink() or not current.is_dir():
                break
        except OSError:
            break
        facts = _inspect(current)
        if facts is None:
            break
        walked = walked + (part,)
        kind = _own_kind(facts, len(walked))
        if kind == KIND_STANDARD:
            return ProjectRef("/".join(walked), current, kind)
        if kind is not None:
            candidate = (ProjectRef("/".join(walked), current, kind), facts, len(walked))
    if candidate is None:
        return None
    ref, ref_facts, depth = candidate
    if _contains_project(ref.path, depth, ref_facts, patterns):
        return None  # wraps a real project further down (deepest wins)
    return ref
