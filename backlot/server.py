"""Backlot server — FastAPI app: board state API, SSE change feed, media.

The watcher observes the projects root with watchfiles; on any change it
wakes the SSE subscribers of the project that owns the changed path, who tell
the browser to refetch state. The server never writes to project directories.

Projects are discovered recursively (``backlot.discovery``) and addressed by
their root-relative path, so ids may contain ``/``: every route that takes a
project id accepts a multi-segment path.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backlot.discovery import (
    InvalidProjectId,
    ProjectRef,
    discover_projects,
    normalize_key,
    resolve_project,
    split_project_id,
)
from backlot.state import (
    PROJECTS_DIR,
    REPO_ROOT,
    load_board_state,
    sort_summaries,
    summarize_ref,
)

UI_DIR = Path(__file__).resolve().parent / "ui"
THUMB_CACHE_DIR = REPO_ROOT / ".backlot" / "thumbs"
THUMB_WIDTHS = (320, 640, 960)

# Paths inside a project whose changes are pure noise for the board.
_IGNORE_PARTS = {"node_modules", ".git", "__pycache__", ".cache"}

# With the watcher running, the discovered-project index is refreshed on
# change; this is only the safety net for a missed notification.
INDEX_MAX_AGE_SECONDS = 30.0

SSE_HEARTBEAT_SECONDS = 15


def _ui_html(name: str, assets: tuple[str, ...]) -> HTMLResponse:
    html = (UI_DIR / name).read_text(encoding="utf-8")
    for asset in assets:
        path = UI_DIR / asset
        if path.is_file():
            version = str(int(path.stat().st_mtime))
            html = html.replace(f"/ui/{asset}", f"/ui/{asset}?v={version}")
    return HTMLResponse(html)


class ChangeHub:
    """Fan-out of project-change notifications to SSE subscribers.

    Subscriptions are filtered: a board subscribed to one project only ever
    receives that project's ids, so unrelated-project bursts can't flood its
    queue and starve out the one notification it actually needs.
    """

    def __init__(self) -> None:
        self._subscribers: dict[asyncio.Queue, Optional[str]] = {}

    def subscribe(self, project_id: Optional[str] = None) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        self._subscribers[q] = project_id
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.pop(q, None)

    def publish(self, project_id: str) -> None:
        for q, only in list(self._subscribers.items()):
            if only is not None and only != project_id:
                continue
            try:
                q.put_nowait(project_id)
            except asyncio.QueueFull:
                # Queue holds only THIS subscriber's relevant ids, so a full
                # queue already guarantees a pending wake-up → safe to drop.
                pass


hub = ChangeHub()


class ProjectIndex:
    """Discovered projects under the root, keyed by root-relative id.

    Discovery walks the library tree, so its result is kept and reused while
    the watcher is running (the watcher refreshes it whenever the tree
    changes). Without a watcher every read rediscovers — still correct, just
    not cached. Refreshes build a new mapping; a published one is never
    mutated, so readers on other threads always see a consistent snapshot.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._root: Optional[Path] = None
        self._refs: dict[str, ProjectRef] = {}
        self._keys: dict[str, str] = {}
        self._built_at = 0.0
        self._dirty = True
        self.watching = False

    def invalidate(self) -> None:
        self._dirty = True

    def _fresh(self, root: Path) -> bool:
        if self._dirty or self._root != root or not self.watching:
            return False
        return (time.monotonic() - self._built_at) < INDEX_MAX_AGE_SECONDS

    def refresh(self) -> dict[str, ProjectRef]:
        root = PROJECTS_DIR
        refs = {ref.project_id: ref for ref in discover_projects(root)} if root.is_dir() else {}
        keys = {normalize_key(os.path.normcase(pid)): pid for pid in refs}
        with self._lock:
            self._root, self._refs, self._keys = root, refs, keys
            self._built_at = time.monotonic()
            self._dirty = False
        return refs

    def refs(self) -> dict[str, ProjectRef]:
        """Current projects — rediscovered unless a watched index is fresh."""
        cached = self.cached()
        return cached if cached is not None else self.refresh()

    def cached(self) -> Optional[dict[str, ProjectRef]]:
        """The kept mapping while it is trustworthy, else None."""
        return self._refs if self._fresh(PROJECTS_DIR) else None

    def owner_of(self, rel_parts: list[str]) -> Optional[str]:
        """Id of the known project owning a root-relative path (pure lookup)."""
        keys = self._keys
        prefix = ""
        for part in rel_parts:
            prefix = f"{prefix}/{part}" if prefix else part
            pid = keys.get(normalize_key(prefix))
            if pid is not None:
                return pid
        return None


project_index = ProjectIndex()

# Library summaries are expensive to derive (full state parse per project);
# cache per project id and invalidate from the watcher.
_summary_cache: dict[str, dict] = {}


def _invalidate_summary(project_id: str) -> None:
    _summary_cache.pop(project_id, None)


def _cached_summaries() -> list[dict]:
    refs = project_index.refs()
    for stale in [pid for pid in list(_summary_cache) if pid not in refs]:
        _summary_cache.pop(stale, None)
    summaries = []
    for pid, ref in refs.items():
        cached = _summary_cache.get(pid)
        if cached is None:
            cached = summarize_ref(ref)
            _summary_cache[pid] = cached
        summaries.append(cached)
    return sort_summaries(summaries)


# Watch-loop hot path: pure string comparison, no per-path filesystem calls
# (change batches can be thousands of paths during a render).
_PROJECTS_ROOT_STR = os.path.normcase(str(PROJECTS_DIR.resolve()))


def _relative_parts(path_str: str) -> Optional[list[str]]:
    """Root-relative parts of a changed path (None = outside root / noise)."""
    norm = os.path.normcase(os.path.normpath(path_str))
    root = _PROJECTS_ROOT_STR
    if norm != root and not norm.startswith(root.rstrip("\\/") + os.sep):
        return None
    rel = norm[len(root):].lstrip("\\/")
    if not rel:
        return None
    parts = rel.replace("\\", "/").split("/")
    if _IGNORE_PARTS.intersection(parts):
        return None
    return parts


def _project_of_change(path_str: str) -> Optional[str]:
    """Map a changed filesystem path to a project id (None = irrelevant).

    The id is the discovered project whose directory contains the path, at
    whatever depth it lives. A path that belongs to no known project (a new
    project, a category folder) maps to None and makes the watcher rediscover.
    """
    parts = _relative_parts(path_str)
    if parts is None:
        return None
    project_index.refs()  # make sure the index describes the current root
    return project_index.owner_of(parts)


def _apply_changes(changes: list[tuple[bool, str]]) -> set[str]:
    """Turn one batch of ``(created_or_deleted, path)`` into ids to notify.

    Rediscovers when the batch may have changed WHICH directories are
    projects: a path outside every known project, or a marker-level entry
    (directly inside a project directory) appearing or disappearing.
    Plain content edits inside known projects stay a pure lookup.
    """
    relevant = [
        (structural, parts)
        for structural, parts in ((flag, _relative_parts(path)) for flag, path in changes)
        if parts is not None
    ]
    if not relevant:
        return set()
    before = project_index.refs()
    owners = [(structural, parts, project_index.owner_of(parts)) for structural, parts in relevant]
    touched = {pid for _structural, _parts, pid in owners if pid is not None}
    rediscover = any(
        pid is None or (structural and len(parts) - len(pid.split("/")) <= 1)
        for structural, parts, pid in owners
    )
    if not rediscover:
        return touched
    after = project_index.refresh()
    reowned = {project_index.owner_of(parts) for _structural, parts in relevant}
    # Ids that appeared or vanished wake the library and any board still open
    # on them; ids that survived keep their ordinary change notification.
    return (touched | reowned | (set(before) ^ set(after))) - {None}


async def _watch_projects() -> None:
    """Background task: watch the projects root and publish debounced changes."""
    try:
        from watchfiles import Change, awatch
    except ImportError:
        return  # watcher unavailable → board still works via manual refresh
    if not PROJECTS_DIR.is_dir():
        return
    project_index.watching = True
    project_index.invalidate()  # anything indexed before the watch began may be stale
    try:
        async for changes in awatch(PROJECTS_DIR, recursive=True, step=400):
            batch = [(change != Change.modified, path_str) for change, path_str in changes]
            touched = await asyncio.to_thread(_apply_changes, batch)
            for pid in touched:
                _invalidate_summary(pid)
                hub.publish(pid)
    finally:
        project_index.watching = False
        project_index.invalidate()


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Own and cleanly stop the project watcher with FastAPI's lifespan API."""

    task = asyncio.create_task(_watch_projects())
    app.state.watch_task = task
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def create_app() -> FastAPI:
    app = FastAPI(title="Backlot", docs_url=None, redoc_url=None, lifespan=_lifespan)

    # ---- API ----------------------------------------------------------

    @app.get("/api/health")
    async def health() -> dict:
        return {"ok": True, "app": "backlot"}

    @app.get("/api/projects")
    async def projects() -> list:
        return await asyncio.to_thread(_cached_summaries)

    @app.get("/api/project/{project_id:path}/state")
    async def project_state(project_id: str) -> dict:
        project_dir = await asyncio.to_thread(_safe_project_dir, project_id)
        return await asyncio.to_thread(load_board_state, project_dir, project_id)

    @app.get("/api/project/{project_id:path}/events")
    async def project_events(project_id: str, request: Request) -> StreamingResponse:
        # 404 early for unknown projects
        await asyncio.to_thread(_safe_project_dir, project_id)

        async def stream():
            q = hub.subscribe(project_id)
            try:
                yield _sse({"type": "hello", "project_id": project_id})
                while True:
                    if await request.is_disconnected():
                        return
                    try:
                        await asyncio.wait_for(q.get(), timeout=SSE_HEARTBEAT_SECONDS)
                    except asyncio.TimeoutError:
                        yield _sse({"type": "heartbeat", "ts": time.time()})
                        continue
                    # Coalesce bursts: drain anything else queued.
                    while not q.empty():
                        try:
                            q.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    yield _sse({"type": "change", "project_id": project_id})
            finally:
                hub.unsubscribe(q)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        })

    @app.get("/api/library/events")
    async def library_events(request: Request) -> StreamingResponse:
        async def stream():
            q = hub.subscribe()
            try:
                yield _sse({"type": "hello"})
                while True:
                    if await request.is_disconnected():
                        return
                    try:
                        changed = await asyncio.wait_for(q.get(), timeout=SSE_HEARTBEAT_SECONDS)
                    except asyncio.TimeoutError:
                        yield _sse({"type": "heartbeat", "ts": time.time()})
                        continue
                    while not q.empty():
                        try:
                            q.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    yield _sse({"type": "change", "project_id": changed})
            finally:
                hub.unsubscribe(q)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        })

    # ---- Thumbnails (downscaled, cached on disk) ------------------------

    @app.get("/thumb/{media_path:path}")
    async def thumb(media_path: str, w: int = 640) -> FileResponse:
        target = await asyncio.to_thread(_safe_media_file, media_path)
        width = min(THUMB_WIDTHS, key=lambda x: abs(x - w))
        cached = await asyncio.to_thread(_thumbnail_for, target, width)
        if cached is None:
            # Never fall back to raw video bytes for an <img> consumer (F-03);
            # non-thumbable images are safe to serve as-is.
            if target.suffix.lower() in {".mp4", ".webm", ".mov"}:
                raise HTTPException(status_code=404, detail="no poster frame available")
            return FileResponse(target)
        return FileResponse(cached, media_type="image/jpeg")

    # ---- Media (range requests handled by FileResponse) ---------------

    @app.get("/media/{media_path:path}")
    async def media(media_path: str) -> FileResponse:
        return FileResponse(await asyncio.to_thread(_safe_media_file, media_path))

    # ---- UI ------------------------------------------------------------

    @app.get("/p/{project_path:path}", response_model=None)
    async def board_page(project_path: str, request: Request) -> HTMLResponse | RedirectResponse:
        moved_to = await asyncio.to_thread(_legacy_redirect_target, project_path)
        if moved_to is not None:
            query = f"?{request.url.query}" if request.url.query else ""
            return RedirectResponse(f"/p/{quote(moved_to, safe='/')}{query}", status_code=307)
        return _ui_html("board.html", ("board.css", "board.js"))

    @app.get("/")
    async def library_page() -> HTMLResponse:
        return _ui_html("index.html", ("board.css", "library.js"))

    if UI_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")

    # The board is a long-lived SPA: a tab keeps running whatever board.js it
    # loaded, and browsers heuristically cache /ui assets. no-cache forces a
    # conditional revalidation (cheap 304 via ETag) on every load so UI fixes
    # show up on a plain refresh. Media/thumb responses keep normal caching.
    @app.middleware("http")
    async def ui_no_cache(request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/ui") or path.startswith("/p/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    # Loopback binding alone does not prevent browser DNS-rebinding requests.
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"], www_redirect=False,
    )
    return app


def _find_project(project_id: str) -> Optional[ProjectRef]:
    """Project for an id: the watched index when fresh, else the disk itself
    (so a project created since the last discovery never 404s).

    Raises InvalidProjectId for malformed ids.
    """
    split_project_id(project_id)
    cached = project_index.cached()
    known = cached.get(project_id) if cached is not None else None
    if known is not None and known.path.is_dir():
        return known
    return resolve_project(PROJECTS_DIR, project_id)


def _safe_project_dir(project_id: str) -> Path:
    """Directory of the project ``project_id`` names, or an HTTP error.

    Ids are root-relative paths. ``..``, backslashes and ``:`` (Windows
    drive-relative ids like "C:") are rejected outright; anything that is not
    a discovered project — a category folder, a folder inside a project, a
    symlink, a path outside the root — is unknown.
    """
    try:
        ref = _find_project(project_id)
    except InvalidProjectId:
        raise HTTPException(status_code=400, detail="invalid project id")
    if ref is None:
        raise HTTPException(status_code=404, detail=f"unknown project: {project_id}")
    return ref.path


def _split_media_path(media_path: str) -> tuple[Path, str]:
    """Split ``<project id>/<file path>`` at the project boundary.

    Project ids have a variable number of segments, so the boundary is found
    by matching the leading segments against real projects. Projects never
    nest, which makes the first match the only one.
    """
    segments = media_path.split("/")
    for cut in range(1, len(segments)):
        try:
            ref = _find_project("/".join(segments[:cut]))
        except InvalidProjectId:
            break
        if ref is not None:
            return ref.path, "/".join(segments[cut:])
    raise HTTPException(status_code=404, detail="unknown project")


def _safe_media_file(media_path: str) -> Path:
    """File a ``/media`` or ``/thumb`` URL names — always inside its project."""
    project_dir, file_path = _split_media_path(media_path)
    project_root = project_dir.resolve()
    target = (project_dir / file_path).resolve()
    try:
        target.relative_to(project_root)
    except ValueError:
        raise HTTPException(status_code=403, detail="path escapes project")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="media not found")
    return target


def _legacy_redirect_target(project_path: str) -> Optional[str]:
    """Where an old ``/p/<folder-name>`` link should go now, if anywhere.

    Before recursive discovery every project sat directly under the root and
    was linked by its folder name. When that name no longer resolves but
    exactly one project in the library carries it, the link is unambiguous
    and is redirected; several matches are left alone rather than guessed.
    """
    try:
        if len(split_project_id(project_path)) != 1:
            return None
        if _find_project(project_path) is not None:
            return None
    except InvalidProjectId:
        return None
    wanted = normalize_key(project_path)
    matches = [
        ref.project_id for ref in project_index.refs().values()
        if normalize_key(ref.name) == wanted
    ]
    return matches[0] if len(matches) == 1 else None


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _thumbnail_for(source: Path, width: int) -> Optional[Path]:
    """Downscale an image (or extract a video poster frame) to a cached JPEG."""
    suffix = source.suffix.lower()
    is_image = suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif"}
    is_video = suffix in {".mp4", ".webm", ".mov"}
    if not (is_image or is_video):
        return None
    try:
        import hashlib
        stat = source.stat()
        key = hashlib.sha1(
            f"{source}|{stat.st_mtime_ns}|{stat.st_size}|{width}".encode()
        ).hexdigest()[:20]
        cached = THUMB_CACHE_DIR / f"{key}.jpg"
        if cached.is_file():
            return cached
        THUMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # Unique temp per request — concurrent misses for the same source
        # must not write (and replace from) the same temp file.
        import uuid
        tmp = THUMB_CACHE_DIR / f"{key}.{uuid.uuid4().hex[:8]}.tmp.jpg"
        if is_video:
            import subprocess
            result = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-ss", "1.5",
                 "-i", str(source), "-frames:v", "1",
                 "-vf", f"scale={width}:-2", str(tmp)],
                capture_output=True, timeout=30,
            )
            if result.returncode != 0 or not tmp.is_file():
                return None
        else:
            from PIL import Image
            with Image.open(source) as img:
                img = img.convert("RGB")
                img.thumbnail((width, width * 3))
                img.save(tmp, "JPEG", quality=82)
        tmp.replace(cached)
        return cached
    except Exception:
        return None


app = create_app()
