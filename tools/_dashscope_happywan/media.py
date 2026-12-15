"""Resolve HappyWan media references to a value the API accepts.

Per the official reference (verified 2026-12-15):

* images  - public HTTP(S) URL, ``oss://`` temporary URL, or Base64 Data URI
* audio   - public HTTP(S) URL, ``oss://`` temporary URL, or Base64 Data URI
* video   - public HTTP(S) URL or ``oss://`` temporary URL only (no Base64)

Local image and audio files are therefore inlined as Data URIs after the
documented format/size checks. Local video cannot be inlined and is rejected
with guidance instead of being silently dropped or uploaded to a third party.
"""

from __future__ import annotations

import base64
import binascii
import io
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

MAX_IMAGE_BYTES = 30 * 1024 * 1024  # documented: at most 30 MB
MAX_AUDIO_BYTES = 15 * 1024 * 1024  # documented: at most 15 MB
MIN_IMAGE_SIDE = 240
MAX_IMAGE_SIDE = 8000
MAX_IMAGE_ASPECT = 8.0
MIN_CLIP_SECONDS = 2.0
MAX_CLIP_SECONDS = 45.0

# OpenMontage safety guard, NOT an API limit: the reference only says "do not
# Base64-encode large files". Keeps one request body to a sane size in memory.
MAX_INLINE_TOTAL_BYTES = 64 * 1024 * 1024

IMAGE_SUFFIX_TO_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".gif": "image/gif",
}
AUDIO_SUFFIX_TO_MIME = {".wav": "audio/wav", ".mp3": "audio/mp3"}
_AUDIO_MIME_ALIASES = frozenset({"audio/mpeg", "audio/x-wav", "audio/wave"})
# Pillow has no built-in HEIC/HEIF decoder, so those skip the dimension probe.
_PILLOW_UNREADABLE_MIMES = frozenset({"image/heic", "image/heif"})

_DATA_URI = re.compile(
    r"data:([a-z]+/[a-z0-9.+-]+);base64,([A-Za-z0-9+/]+={0,2})", re.IGNORECASE
)
_VIDEO_GUIDANCE = (
    "reference video must be a public http(s) URL or an oss:// temporary URL; "
    "the HappyWan API does not accept Base64 or local video. Upload the file "
    "to public/signed storage, or obtain an oss:// temporary URL with Model "
    "Studio's file-upload API, then pass that URL."
)


class MediaError(ValueError):
    """A media reference cannot be sent to the HappyWan API."""


def is_oss_url(value: str) -> bool:
    return value.startswith("oss://")


def is_inline(value: str) -> bool:
    return value.startswith("data:")


def resolve_media_url(kind: str, ref: object) -> str:
    """Return the ``url`` field for one media item of ``kind`` (image/video/audio)."""
    if not isinstance(ref, str) or not ref.strip():
        raise MediaError(f"{kind} reference must be a non-empty string")
    value = ref.strip()

    if value.startswith(("http://", "https://", "oss://")):
        return _validate_remote(kind, value)
    if kind == "video":
        raise MediaError(_VIDEO_GUIDANCE)
    if value.startswith("data:"):
        return _validate_data_uri(kind, value)
    return _inline_local_file(kind, Path(value).expanduser())


def inline_bytes(urls: list[str]) -> int:
    """Total size of the Data URIs in a request, for the in-memory guard."""
    return sum(len(url) for url in urls if is_inline(url))


def check_inline_total(urls: list[str]) -> None:
    if inline_bytes(urls) > MAX_INLINE_TOTAL_BYTES:
        raise MediaError(
            "inline (Base64) media in one request exceeds "
            f"{MAX_INLINE_TOTAL_BYTES // (1024 * 1024)} MB; pass large files "
            "as public or oss:// URLs instead"
        )


def _validate_remote(kind: str, value: str) -> str:
    if any(char.isspace() for char in value):
        raise MediaError(f"{kind} URL must not contain whitespace")
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
    except ValueError as exc:
        raise MediaError(f"{kind} URL is malformed") from exc
    if not host or not parsed.path.strip("/"):
        raise MediaError(f"{kind} URL must include a host and an object path")
    return value


def _mime_table(kind: str) -> dict[str, str]:
    return IMAGE_SUFFIX_TO_MIME if kind == "image" else AUDIO_SUFFIX_TO_MIME


def _max_bytes(kind: str) -> int:
    return MAX_IMAGE_BYTES if kind == "image" else MAX_AUDIO_BYTES


def _check_size(kind: str, size: int) -> None:
    limit = _max_bytes(kind)
    if size > limit:
        raise MediaError(
            f"{kind} must be at most {max(limit // (1024 * 1024), 1)} MB "
            "(documented HappyWan limit)"
        )
    if size == 0:
        raise MediaError(f"{kind} is empty")


def _inline_local_file(kind: str, path: Path) -> str:
    if not path.is_file():
        raise MediaError(
            f"{kind} reference must be an http(s) URL, an oss:// temporary "
            f"URL, a Data URI, or an existing local file: {path.name}"
        )
    table = _mime_table(kind)
    mime = table.get(path.suffix.lower())
    if not mime:
        raise MediaError(
            f"unsupported local {kind} format {path.suffix or '(none)'!r}; "
            f"expected one of {', '.join(sorted(table))}"
        )
    _check_size(kind, path.stat().st_size)
    data = path.read_bytes()
    _check_content(kind, mime, data, path.name)
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _validate_data_uri(kind: str, value: str) -> str:
    match = _DATA_URI.fullmatch(value)
    if not match:
        raise MediaError(
            f"{kind} Data URI must be data:{{MIME_type}};base64,{{data}} "
            "with strict Base64"
        )
    mime = match.group(1).lower()
    allowed = set(_mime_table(kind).values())
    if kind == "audio":
        allowed |= _AUDIO_MIME_ALIASES
    if mime not in allowed:
        raise MediaError(f"unsupported {kind} Data URI MIME type: {mime}")
    try:
        data = base64.b64decode(match.group(2), validate=True)
    except (ValueError, binascii.Error) as exc:
        raise MediaError(f"invalid Base64 in {kind} Data URI") from exc
    _check_size(kind, len(data))
    _check_content(kind, mime, data, "Data URI")
    return value


def _check_content(kind: str, mime: str, data: bytes, label: str) -> None:
    if kind == "image":
        _check_image(mime, data, label)
    else:
        _check_audio(mime, data, label)


def _check_image(mime: str, data: bytes, label: str) -> None:
    if mime in _PILLOW_UNREADABLE_MIMES:
        return
    try:
        from PIL import Image
    except ImportError:  # Pillow is optional; the API still validates.
        return
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            image.verify()
    except Exception as exc:
        raise MediaError(f"image is unreadable or corrupt: {label}") from exc
    if not (
        MIN_IMAGE_SIDE <= width <= MAX_IMAGE_SIDE
        and MIN_IMAGE_SIDE <= height <= MAX_IMAGE_SIDE
    ):
        raise MediaError(
            f"image sides must each be {MIN_IMAGE_SIDE} to {MAX_IMAGE_SIDE} "
            f"pixels (got {width}x{height}): {label}"
        )
    if max(width, height) / min(width, height) > MAX_IMAGE_ASPECT:
        raise MediaError(f"image aspect ratio must not exceed 8:1: {label}")


def _check_audio(mime: str, data: bytes, label: str) -> None:
    suffix = ".wav" if "wav" in mime else ".mp3"
    # Close the handle before ffprobe reopens it (required on Windows).
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(data)
        temp_path = Path(handle.name)
    try:
        seconds = _probe_seconds(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)
    if seconds is None:
        return
    if not MIN_CLIP_SECONDS <= seconds <= MAX_CLIP_SECONDS:
        raise MediaError(
            f"each reference audio clip must be 2 to 45 seconds "
            f"(got {seconds:.2f}s): {label}"
        )


def _probe_seconds(path: Path) -> float | None:
    """Best-effort duration via ffprobe; None when it cannot be determined."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not path.is_file():
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return float(proc.stdout.strip()) if proc.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
