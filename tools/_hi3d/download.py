"""Download a Hi3D result file and check it before it is trusted.

``data.url`` is a download link that stays valid for one hour; querying the
task again returns a fresh one
(https://docs.hi3d.cn/en/api/api-reference/list/query-task, checked 2026-12-20).

The link is fetched over HTTPS only, without any Hi3D credential, and it is
never logged, returned, or written to disk. The docs do not describe the file
itself, so nothing is unpacked: the download is checked for the format that
was asked for and stored as one file.
"""

from __future__ import annotations

import ipaddress
import json
import socket
import struct
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import requests

from tools._hi3d.client import Hi3DError


MAX_DOWNLOAD_BYTES = 2 * 1024**3
MAX_REDIRECTS = 3
CHUNK_BYTES = 1024 * 1024
CONNECT_TIMEOUT_SECONDS = 30
READ_TIMEOUT_SECONDS = 300
# Formats that are zip containers themselves.
ZIP_CONTAINER_FORMATS = frozenset({"usdz", "3mf"})
# Formats whose textures live in separate files, so a zip bundle is a plausible result.
BUNDLE_FORMATS = frozenset({"obj", "fbx", "stl"})

_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})
_LOCAL_HOSTS = frozenset({"localhost", "localhost.localdomain"})
_GLB_MAGIC = b"glTF"
_GLB_VERSION = 2
_GLB_HEADER = struct.Struct("<4sII")
_GLB_CHUNK_HEADER = struct.Struct("<I4s")
_GLB_JSON_CHUNK = b"JSON"
# A larger JSON chunk is accepted on its header alone rather than read into memory.
_GLB_MAX_PARSED_JSON_BYTES = 64 * 1024 * 1024
# How a web page or a JSON error body starts; neither is a mesh.
_NOT_A_MESH_PREFIXES = (b"<", b"{")
_SNIFF_BYTES = 512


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


def _resolves_publicly(host: str) -> bool:
    """False when any address the name resolves to is private, loopback or reserved.

    This also catches numeric host forms such as ``2130706433``. A name that
    does not resolve is left for the request itself to fail on.
    """
    try:
        answers = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return True
    return all(ipaddress.ip_address(answer[4][0].split("%")[0]).is_global for answer in answers)


def download_host(url: Any) -> str:
    """Return the host of a download URL, or raise if it must not be fetched."""
    try:
        parts = urlsplit(str(url or ""))
        host = parts.hostname or ""
        has_credentials = bool(parts.username or parts.password)
    except ValueError as exc:
        raise Hi3DError("the result download URL is not a valid URL") from exc
    if parts.scheme != "https" or not host:
        raise Hi3DError("the result download URL is not an https:// URL; refusing to fetch it")
    if has_credentials or not is_public_host(host) or not _resolves_publicly(host):
        raise Hi3DError("the result download URL does not point at a public host; refusing to fetch it")
    return host


def _stream_to(response: Any, target: Path) -> int:
    written = 0
    with target.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
            written += len(chunk)
            if written > MAX_DOWNLOAD_BYTES:
                raise Hi3DError("the result is larger than 2 GB; refusing to store it")
            handle.write(chunk)
    if not written:
        raise Hi3DError("the result download was empty")
    return written


def download(url: str, target: Path) -> int:
    """Stream ``url`` to ``target`` and return the byte count.

    Redirects are followed by hand so that every hop is checked, and no Hi3D
    credential is sent: the link is its own credential.
    """
    current = url
    try:
        for _ in range(MAX_REDIRECTS + 1):
            download_host(current)
            with requests.get(
                current,
                stream=True,
                allow_redirects=False,
                timeout=(CONNECT_TIMEOUT_SECONDS, READ_TIMEOUT_SECONDS),
            ) as response:
                if response.status_code in _REDIRECT_CODES:
                    current = urljoin(current, str(response.headers.get("Location") or ""))
                    continue
                if response.status_code >= 400:
                    raise Hi3DError(f"the result download failed (HTTP {response.status_code})")
                return _stream_to(response, target)
    except requests.RequestException as exc:
        # The exception text can quote the download link, so only its type is kept.
        raise Hi3DError(f"the result download did not complete ({type(exc).__name__})") from exc
    raise Hi3DError("the result download redirected too many times")


def check_glb(path: Path) -> None:
    """Raise unless ``path`` is a complete binary glTF 2.0 file.

    Checks the 12-byte header (magic, version, total length) against the file
    on disk, and that the first chunk is the JSON chunk the format requires
    and holds a glTF document.
    """
    size = path.stat().st_size
    with path.open("rb") as handle:
        header = handle.read(_GLB_HEADER.size)
        chunk = handle.read(_GLB_CHUNK_HEADER.size)
        document = handle.read(_GLB_MAX_PARSED_JSON_BYTES + 1)
    if len(header) < _GLB_HEADER.size or not header.startswith(_GLB_MAGIC):
        raise Hi3DError("the downloaded file is not a binary glTF (GLB) file")
    _, version, declared = _GLB_HEADER.unpack(header)
    if version != _GLB_VERSION:
        raise Hi3DError(f"the downloaded GLB is glTF version {version}, not 2")
    if declared != size:
        raise Hi3DError(f"the downloaded GLB is incomplete: its header says {declared} bytes, the file has {size}")
    if len(chunk) < _GLB_CHUNK_HEADER.size:
        raise Hi3DError("the downloaded GLB has no content")
    chunk_length, chunk_type = _GLB_CHUNK_HEADER.unpack(chunk)
    if chunk_type != _GLB_JSON_CHUNK or not 0 < chunk_length <= size - _GLB_HEADER.size - _GLB_CHUNK_HEADER.size:
        raise Hi3DError("the downloaded GLB does not start with a valid JSON chunk")
    if chunk_length > _GLB_MAX_PARSED_JSON_BYTES:
        return
    try:
        gltf = json.loads(document[:chunk_length])
    except ValueError as exc:
        raise Hi3DError("the downloaded GLB does not start with a valid JSON chunk") from exc
    if not isinstance(gltf, dict) or not isinstance(gltf.get("asset"), dict):
        raise Hi3DError("the downloaded GLB holds no glTF asset description")


def check_result(path: Path, file_format: str) -> bool:
    """Check a downloaded result. Returns True when it is a zip bundle rather than a bare model."""
    if file_format == "glb":
        check_glb(path)
        return False
    is_zip = zipfile.is_zipfile(path)
    if file_format in ZIP_CONTAINER_FORMATS:
        if not is_zip:
            raise Hi3DError(f"the downloaded file is not a {file_format} package")
        return False
    with path.open("rb") as handle:
        start = handle.read(_SNIFF_BYTES)
    if start.startswith(_GLB_MAGIC):
        raise Hi3DError(f"the downloaded file is a GLB, not the {file_format} that was requested")
    if start.lstrip().startswith(_NOT_A_MESH_PREFIXES):
        raise Hi3DError(f"the downloaded file is a web page or an error message, not a {file_format} model")
    return is_zip and file_format in BUNDLE_FORMATS


def unverified_path(output: Path) -> Path:
    return output.with_name(f"{output.name}.unverified")


def bundle_path(output: Path) -> Path:
    return output.with_name(f"{output.name}.zip")


def store_result(downloaded: Path, output: Path, file_format: str) -> dict[str, Any]:
    """Check a downloaded result and move it into place.

    A file that fails its check is kept under another name, because the task
    was already paid for and its download link expires after one hour.
    """
    try:
        bundled = check_result(downloaded, file_format)
    except Exception as exc:  # the paid result must survive whatever the check raises
        kept = unverified_path(output)
        downloaded.replace(kept)
        reason = str(exc) if isinstance(exc, Hi3DError) else type(exc).__name__
        raise Hi3DError(f"{reason}; the downloaded file was kept at {kept}") from exc
    target = bundle_path(output) if bundled else output
    downloaded.replace(target)
    return {"output": str(target), "files": [str(target)], "bundled": bundled}
