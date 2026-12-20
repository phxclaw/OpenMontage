"""Download Ark's ``content.file_url`` and unpack it without trusting it.

Ark packs the generated files into a ``.zip`` whose contents are in the format
the task asked for, and deletes it after 24 hours
(https://ark.volcengine.com/docs/get-3d-generation-task-api, checked 2026-12-20).

The URL is a signed link: it is fetched over HTTPS only, without the Ark API
key, and it is never logged, returned, or written to disk. No path on disk is
taken from the provider except the archive's own member names, and those are
confined to one directory.
"""

from __future__ import annotations

import ipaddress
import shutil
import socket
import stat
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urljoin, urlsplit

import requests

from tools._seed3d_ark.client import Seed3DError
from tools._seed3d_ark.images import is_public_host


MODEL_SUFFIXES = {
    "glb": (".glb",),
    "obj": (".obj",),
    "usd": (".usd", ".usda", ".usdc"),
    "usdz": (".usdz",),
}
# One file that already carries its textures; it can live alone at output_path.
SELF_CONTAINED_FORMATS = frozenset({"glb", "usdz"})
MAX_DOWNLOAD_BYTES = 2 * 1024**3
MAX_EXTRACTED_BYTES = 4 * 1024**3
MAX_MEMBERS = 2000
MAX_REDIRECTS = 3
CHUNK_BYTES = 1024 * 1024
CONNECT_TIMEOUT_SECONDS = 30
READ_TIMEOUT_SECONDS = 300
_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})
_GLB_MAGIC = b"glTF"


def download_host(url: Any) -> str:
    """Return the host of a download URL, or raise if it must not be fetched."""
    try:
        parts = urlsplit(str(url or ""))
        host = parts.hostname or ""
        has_credentials = bool(parts.username or parts.password)
    except ValueError as exc:
        raise Seed3DError("the result download URL is not a valid URL") from exc
    if parts.scheme != "https" or not host:
        raise Seed3DError("the result download URL is not an https:// URL; refusing to fetch it")
    if has_credentials or not is_public_host(host) or not _resolves_publicly(host):
        raise Seed3DError("the result download URL does not point at a public host; refusing to fetch it")
    return host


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


def _stream_to(response: Any, target: Path) -> int:
    written = 0
    with target.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
            written += len(chunk)
            if written > MAX_DOWNLOAD_BYTES:
                raise Seed3DError("the result is larger than 2 GB; refusing to store it")
            handle.write(chunk)
    if not written:
        raise Seed3DError("the result download was empty")
    return written


def download(url: str, target: Path) -> int:
    """Stream ``url`` to ``target`` and return the byte count.

    Redirects are followed by hand so that every hop is checked, and the Ark
    API key is never sent: the signed URL is its own credential.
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
                    raise Seed3DError(f"the result download failed (HTTP {response.status_code})")
                return _stream_to(response, target)
    except requests.RequestException as exc:
        # The exception text can quote the signed URL, so only its type is kept.
        raise Seed3DError(f"the result download did not complete ({type(exc).__name__})") from exc
    raise Seed3DError("the result download redirected too many times")


def _member_path(info: zipfile.ZipInfo) -> PurePosixPath:
    """Return a member's relative path, or raise if it could escape the target directory."""
    name = info.filename.replace("\\", "/")
    path = PurePosixPath(name)
    if (
        not path.parts
        or name.startswith("/")
        or ":" in path.parts[0]
        or ".." in path.parts
        or "\x00" in name
    ):
        raise Seed3DError("the result archive contains an unsafe file path")
    if stat.S_ISLNK(info.external_attr >> 16):
        raise Seed3DError("the result archive contains a symbolic link")
    if info.flag_bits & 0x1:
        raise Seed3DError("the result archive is encrypted")
    return path


def _extract(archive: zipfile.ZipFile, staging: Path) -> list[PurePosixPath]:
    """Extract every file into ``staging``, counting real bytes to stop zip bombs."""
    members = [info for info in archive.infolist() if not info.is_dir()]
    if not members:
        raise Seed3DError("the result archive is empty")
    if len(members) > MAX_MEMBERS:
        raise Seed3DError(f"the result archive has more than {MAX_MEMBERS} files")
    extracted: list[PurePosixPath] = []
    total = 0
    for info in members:
        relative = _member_path(info)
        target = staging.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info) as source, target.open("wb") as handle:
            while chunk := source.read(CHUNK_BYTES):
                total += len(chunk)
                if total > MAX_EXTRACTED_BYTES:
                    raise Seed3DError("the result archive unpacks to more than 4 GB")
                handle.write(chunk)
        extracted.append(relative)
    return extracted


def _primary(files: list[PurePosixPath], staging: Path, file_format: str) -> PurePosixPath:
    """The model file: the shallowest, then largest, file with the format's suffix."""
    suffixes = MODEL_SUFFIXES[file_format]
    candidates = [path for path in files if path.suffix.lower() in suffixes]
    if not candidates:
        raise Seed3DError(f"the result archive has no {' / '.join(suffixes)} file")
    return min(candidates, key=lambda path: (len(path.parts), -staging.joinpath(*path.parts).stat().st_size))


def _check_model(path: Path, file_format: str) -> None:
    if file_format != "glb":
        return
    with path.open("rb") as handle:
        if handle.read(4) != _GLB_MAGIC:
            raise Seed3DError("the generated .glb is not a binary glTF file")


def _place(files: list[PurePosixPath], staging: Path, output: Path, file_format: str) -> dict[str, Any]:
    """Move the staged files into place and describe where they ended up."""
    primary = _primary(files, staging, file_format)
    _check_model(staging.joinpath(*primary.parts), file_format)
    files_dir = output.with_name(f"{output.stem}_files")
    if len(files) == 1:
        staging.joinpath(*primary.parts).replace(output)
        return {"output": str(output), "files": [str(output)], "files_dir": None}
    if files_dir.exists():
        shutil.rmtree(files_dir)
    staging.replace(files_dir)
    placed = {path: files_dir.joinpath(*path.parts) for path in files}
    if file_format in SELF_CONTAINED_FORMATS:
        placed[primary].replace(output)
        placed = {**placed, primary: output}
    return {
        "output": str(placed[primary]),
        "files": sorted(str(path) for path in placed.values()),
        "files_dir": str(files_dir),
    }


def _copy_into_place(source: Path, output: Path) -> None:
    """Copy through a temporary name so a failed copy never leaves a partial model."""
    partial = output.with_name(f"{output.name}.part")
    try:
        shutil.copyfile(source, partial)
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)


def _unpack(downloaded: Path, output: Path, file_format: str) -> dict[str, Any]:
    if not zipfile.is_zipfile(downloaded):
        with downloaded.open("rb") as handle:
            if handle.read(4) != _GLB_MAGIC:
                raise Seed3DError("the result is neither a zip archive nor a GLB file")
        if file_format != "glb":
            raise Seed3DError(f"the result is a bare GLB file, not the {file_format} archive that was requested")
        _copy_into_place(downloaded, output)
        return {"output": str(output), "files": [str(output)], "files_dir": None}
    staging = output.with_name(f"{output.stem}_files.part")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        with zipfile.ZipFile(downloaded) as archive:
            names = [info.filename.lower() for info in archive.infolist()]
            if file_format == "usdz" and not any(name.endswith(".usdz") for name in names):
                # A USDZ file is itself a zip: this is the model, not a wrapper around it.
                _copy_into_place(downloaded, output)
                return {"output": str(output), "files": [str(output)], "files_dir": None}
            staging.mkdir(parents=True)
            return _place(_extract(archive, staging), staging, output, file_format)
    except zipfile.BadZipFile as exc:
        raise Seed3DError("the result archive is corrupt") from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def archive_path(output: Path) -> Path:
    return output.with_name(f"{output.stem}.seed3d.zip")


def store_result(downloaded: Path, output: Path, file_format: str, *, keep_archive: bool) -> dict[str, Any]:
    """Unpack a downloaded result next to ``output``.

    If unpacking fails the download is kept, because the generation was already
    billed and the remote copy disappears after 24 hours.
    """
    kept = archive_path(output)
    try:
        placement = _unpack(downloaded, output, file_format)
    except Exception as exc:  # zipfile and zlib raise many types; the paid result must survive all of them
        downloaded.replace(kept)
        reason = str(exc) if isinstance(exc, Seed3DError) else type(exc).__name__
        raise Seed3DError(f"{reason}; the downloaded result was kept at {kept}") from exc
    if keep_archive:
        downloaded.replace(kept)
        return {**placement, "archive": str(kept)}
    downloaded.unlink(missing_ok=True)
    return {**placement, "archive": None}
