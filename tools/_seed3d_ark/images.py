"""Turn the caller's one input image into what Ark's Seed3D create request accepts.

Limits are from https://ark.volcengine.com/docs/create-3d-generation-task-api
(checked 2026-12-20): one image; jpeg, png, webp, bmp, tiff or gif; under 30 MB;
each side 300-6000 px; width/height between 0.4 and 2.5; a public URL or
``data:image/<lowercase format>;base64,<data>``; request body up to 64 MB.
"""

from __future__ import annotations

import base64
import binascii
import io
import ipaddress
import re
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlsplit

from tools._seed3d_ark.client import Seed3DError


FORMATS = ("jpeg", "png", "webp", "bmp", "tiff", "gif")
MAX_IMAGE_BYTES = 30 * 1024 * 1024
MAX_REQUEST_BYTES = 64 * 1024 * 1024
MIN_SIDE_PX = 300
MAX_SIDE_PX = 6000
MIN_ASPECT = 0.4
MAX_ASPECT = 2.5

_PIL_FORMATS = {"JPEG": "jpeg", "MPO": "jpeg", "PNG": "png", "WEBP": "webp", "BMP": "bmp", "TIFF": "tiff", "GIF": "gif"}
_DATA_URI = re.compile(r"^data:image/([A-Za-z0-9.+-]+);base64,(.*)$", re.DOTALL)
_LOCAL_HOSTS = frozenset({"localhost", "localhost.localdomain"})


class ImageInput(NamedTuple):
    """``reference`` goes into the request; ``summary`` is safe to log and store."""

    reference: str
    summary: dict[str, Any]


def is_public_host(host: str) -> bool:
    """False for localhost and for private, loopback, link-local or reserved IP literals."""
    name = host.strip("[]").lower()
    if not name or name in _LOCAL_HOSTS or name.endswith(".local"):
        return False
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        return True
    return address.is_global


def _inspect(data: bytes, label: str) -> tuple[str, int, int]:
    """Return (format, width, height) of image bytes, or raise if Ark would refuse them."""
    from PIL import Image

    if not data:
        raise Seed3DError(f"{label} is empty")
    if len(data) >= MAX_IMAGE_BYTES:
        raise Seed3DError(f"{label} is {len(data)} bytes; Ark accepts images under 30 MB")
    try:
        with Image.open(io.BytesIO(data)) as image:
            detected, (width, height) = image.format, image.size
    except Exception as exc:  # Pillow raises many unrelated types for unreadable input
        raise Seed3DError(f"{label} is not a readable image") from exc
    image_format = _PIL_FORMATS.get(str(detected).upper())
    if image_format is None:
        raise Seed3DError(f"{label} is {detected}; Ark accepts {', '.join(FORMATS)}")
    if not (MIN_SIDE_PX <= width <= MAX_SIDE_PX and MIN_SIDE_PX <= height <= MAX_SIDE_PX):
        raise Seed3DError(
            f"{label} is {width}x{height} px; each side must be {MIN_SIDE_PX}-{MAX_SIDE_PX} px"
        )
    if not MIN_ASPECT <= width / height <= MAX_ASPECT:
        raise Seed3DError(
            f"{label} is {width}x{height} px; width/height must be between {MIN_ASPECT} and {MAX_ASPECT}"
        )
    return image_format, width, height


def _summary(source: str, image_format: str, width: int, height: int, size: int, **extra: Any) -> dict[str, Any]:
    return {"source": source, "format": image_format, "width": width, "height": height, "bytes": size, **extra}


def _from_path(path: Any) -> ImageInput:
    source = Path(str(path)).expanduser()
    if not source.is_file():
        raise Seed3DError(f"image not found: {source}")
    size = source.stat().st_size
    if size >= MAX_IMAGE_BYTES:
        raise Seed3DError(f"{source.name} is {size} bytes; Ark accepts images under 30 MB")
    data = source.read_bytes()
    image_format, width, height = _inspect(data, source.name)
    reference = f"data:image/{image_format};base64,{base64.b64encode(data).decode('ascii')}"
    return ImageInput(reference, _summary("local_file", image_format, width, height, size, path=str(source)))


def _from_data_uri(value: str) -> ImageInput:
    match = _DATA_URI.match(value)
    if match is None:
        raise Seed3DError("image_url data URIs must look like data:image/<format>;base64,<data>")
    declared, encoded = match.groups()
    if declared not in FORMATS:
        raise Seed3DError(
            f"data URI image format {declared!r} is not accepted; use lowercase {', '.join(FORMATS)}"
        )
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise Seed3DError("image_url data URI is not valid base64") from exc
    image_format, width, height = _inspect(data, "the data URI image")
    if image_format != declared:
        raise Seed3DError(f"the data URI says {declared} but the image is {image_format}")
    return ImageInput(value, _summary("data_uri", image_format, width, height, len(data)))


def _from_url(value: str) -> ImageInput:
    try:
        parts = urlsplit(value)
        host = parts.hostname or ""
    except ValueError as exc:
        raise Seed3DError("image_url is not a valid URL") from exc
    if parts.scheme not in {"http", "https"} or not host:
        raise Seed3DError("image_url must be a public http(s) URL or a data:image/ URI")
    if not is_public_host(host):
        raise Seed3DError("image_url must be reachable from the public internet; Ark downloads it itself")
    # The query string can carry a signature, so only scheme, host and path are kept.
    return ImageInput(value, {"source": "url", "url": f"{parts.scheme}://{host}{parts.path}"})


def image_input(image_url: Any, image_path: Any) -> ImageInput:
    """Build the single image reference from exactly one of ``image_url`` / ``image_path``."""
    if bool(image_url) == bool(image_path):
        raise Seed3DError("exactly one of image_path or image_url is required (Seed3D takes one image)")
    if image_path:
        return _from_path(image_path)
    text = str(image_url)
    return _from_data_uri(text) if text[:5].lower() == "data:" else _from_url(text)
