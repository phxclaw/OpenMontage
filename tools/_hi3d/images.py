"""Check the caller's input images against what Hi3D's submit endpoint accepts.

Limits are from https://docs.hi3d.cn/en/api/api-reference/list/create-task
(checked 2026-12-20): png, jpeg, jpg or webp; up to 20 MB per image; one image
in ``images``, or two to four views in ``multi_images`` that include the front
view. The endpoint takes files only: there is no image URL field.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, NamedTuple

from tools._hi3d.catalog import MIN_VIEWS, VIEWS
from tools._hi3d.client import Hi3DError


FORMATS = ("png", "jpeg", "webp")
MAX_IMAGE_BYTES = 20 * 1024 * 1024

_PIL_FORMATS = {"PNG": "png", "JPEG": "jpeg", "MPO": "jpeg", "WEBP": "webp"}
_EXTENSIONS = {"png": "png", "jpeg": "jpg", "webp": "webp"}


class Upload(NamedTuple):
    """One multipart file part. ``summary`` is safe to log and store."""

    field: str
    filename: str
    content: bytes
    mime: str
    summary: dict[str, Any]


class ImageSet(NamedTuple):
    uploads: tuple[Upload, ...]
    # ``multi_images_bit`` for a multi-view set; None for a single image.
    views_bit: str | None


def _inspect(data: bytes, label: str) -> tuple[str, int, int]:
    """Return (format, width, height) of image bytes, or raise if Hi3D would refuse them."""
    from PIL import Image

    if not data:
        raise Hi3DError(f"{label} is empty")
    try:
        with Image.open(io.BytesIO(data)) as image:
            detected, (width, height) = image.format, image.size
    except Exception as exc:  # Pillow raises many unrelated types for unreadable input
        raise Hi3DError(f"{label} is not a readable image") from exc
    image_format = _PIL_FORMATS.get(str(detected).upper())
    if image_format is None:
        raise Hi3DError(f"{label} is {detected}; Hi3D accepts png, jpeg, jpg, webp")
    return image_format, width, height


def _upload(path: Any, field: str, name: str) -> Upload:
    source = Path(str(path)).expanduser()
    if not source.is_file():
        raise Hi3DError(f"image not found: {source}")
    size = source.stat().st_size
    if size > MAX_IMAGE_BYTES:
        raise Hi3DError(f"{source.name} is {size} bytes; Hi3D accepts images up to 20 MB")
    data = source.read_bytes()
    image_format, width, height = _inspect(data, source.name)
    summary = {
        "view": name, "path": str(source), "format": image_format, "width": width, "height": height, "bytes": size,
    }
    # The part is named after its role, so a local file name never leaves this machine.
    return Upload(field, f"{name}.{_EXTENSIONS[image_format]}", data, f"image/{image_format}", summary)


def _view_set(view_image_paths: Any) -> ImageSet:
    if not isinstance(view_image_paths, dict):
        raise Hi3DError("view_image_paths must be an object mapping front, back, left, right to image paths")
    unknown = sorted(str(name) for name in view_image_paths if name not in VIEWS)
    if unknown:
        raise Hi3DError(f"view_image_paths has unknown views {', '.join(unknown)}; use {', '.join(VIEWS)}")
    given = {name: path for name, path in view_image_paths.items() if path}
    if "front" not in given:
        raise Hi3DError("view_image_paths must include the front view")
    if len(given) < MIN_VIEWS:
        raise Hi3DError("view_image_paths needs two to four views; for one image use image_path")
    ordered = tuple(name for name in VIEWS if name in given)
    uploads = tuple(_upload(given[name], "multi_images", name) for name in ordered)
    return ImageSet(uploads, "".join("1" if name in given else "0" for name in VIEWS))


def image_set(image_path: Any, view_image_paths: Any) -> ImageSet:
    """Build the upload parts from exactly one of ``image_path`` / ``view_image_paths``."""
    if bool(image_path) == bool(view_image_paths):
        raise Hi3DError("exactly one of image_path or view_image_paths is required")
    if image_path:
        return ImageSet((_upload(image_path, "images", "image"),), None)
    return _view_set(view_image_paths)
