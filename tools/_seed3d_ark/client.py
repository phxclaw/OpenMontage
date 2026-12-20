"""HTTP client for Volcengine Ark's Seed3D task API.

Contract (checked 2026-12-20 against the official pages):

* create  ``POST   {base}/contents/generations/tasks``
  https://ark.volcengine.com/docs/create-3d-generation-task-api
* query   ``GET    {base}/contents/generations/tasks/{id}``
  https://ark.volcengine.com/docs/get-3d-generation-task-api
* cancel  ``DELETE {base}/contents/generations/tasks/{id}``
  https://ark.volcengine.com/docs/delete-3d-api

Creating a task is the only billable request, and it is sent exactly once:
nothing in this module retries a POST. Reads are free and are retried.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests


DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
TASKS_PATH = "/contents/generations/tasks"
DEFAULT_MODEL = "doubao-seed3d-2-0-260328"
API_KEY_ENV = "ARK_API_KEY"
BASE_URL_ENV = "ARK_BASE_URL"

TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
MODEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ACTIVE_STATUSES = frozenset({"queued", "running"})
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled", "expired"})

CREATE_TIMEOUT_SECONDS = 60
READ_TIMEOUT_SECONDS = 30
QUERY_ATTEMPTS = 3
QUERY_BACKOFF_SECONDS = 2.0

# Answers that do not say whether Ark processed the create request.
_AMBIGUOUS_CREATE_CODES = frozenset({408, 425})

_STATUS_HINTS = {
    401: "check ARK_API_KEY",
    403: "the account may not have this model activated or permitted",
    404: "the model, endpoint, or task was not found",
    429: "rate limit reached; wait before trying again",
}


class Seed3DError(RuntimeError):
    """A failure whose message is safe and useful to show to the user."""


class CreateUnconfirmed(Seed3DError):
    """The create request was sent, but Ark's answer is unknown or unusable."""


class PollTimeout(Seed3DError):
    """The task was still queued or running when the wait budget ran out."""


class _Transient(Exception):
    """A read that is worth repeating: network failure, 429, or 5xx."""


def api_key() -> str | None:
    value = (os.environ.get(API_KEY_ENV) or "").strip()
    return value or None


def api_key_problem(key: str | None) -> str | None:
    """Why this key must not be used, if it must not."""
    if not key:
        return f"{API_KEY_ENV} is not set"
    if key.lower().startswith("bearer "):
        return f"{API_KEY_ENV} must hold only the API key body; remove the 'Bearer ' prefix"
    return None


def base_url() -> str:
    value = (os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL).rstrip("/")
    parts = urlsplit(value)
    if parts.scheme != "https" or not parts.hostname:
        raise Seed3DError(f"{BASE_URL_ENV} must be an https:// URL")
    return value


def tasks_url(task_id: str | None = None) -> str:
    url = f"{base_url()}{TASKS_PATH}"
    return f"{url}/{task_id}" if task_id else url


def validate_task_id(task_id: Any) -> str:
    value = str(task_id or "")
    if not TASK_ID_PATTERN.fullmatch(value):
        raise Seed3DError("task_id is missing or invalid")
    return value


def _redact_url(match: re.Match[str]) -> str:
    raw = match.group(0)
    trailing = ""
    while raw and raw[-1] in ".,;:)]}":
        trailing = raw[-1] + trailing
        raw = raw[:-1]
    try:
        parts = urlsplit(raw)
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        query = "[redacted]" if parts.query else ""
        return urlunsplit((parts.scheme, host, parts.path, query, "")) + trailing
    except ValueError:
        return "[redacted URL]"


def safe_text(message: Any, *secrets: str | None) -> str:
    """Strip API keys, signed URL queries, data URIs and bearer tokens from text."""
    text = str(message)
    for secret in {*secrets, api_key()}:
        if secret:
            text = text.replace(secret, "[redacted]")
    text = re.sub(r"(?i)data:[a-z]+/[^;,\s]+;base64,[A-Za-z0-9+/=]+", "[redacted data URI]", text)
    text = re.sub(r"(?i)https?://[^\s'\"<>]+", _redact_url, text)
    return re.sub(r"(?i)authorization\s*[:=]\s*bearer\s+\S+", "Authorization: Bearer [redacted]", text)


def _headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _json_object(response: Any) -> dict[str, Any] | None:
    try:
        body = response.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def error_text(error: Any) -> str:
    """Render Ark's ``{"code": ..., "message": ...}`` error object."""
    if isinstance(error, dict):
        return ": ".join(str(error[name]) for name in ("code", "message") if error.get(name))
    return str(error or "")


def _http_detail(response: Any, key: str) -> str:
    status = response.status_code
    body = _json_object(response) or {}
    detail = error_text(body.get("error"))
    hint = _STATUS_HINTS.get(status, "")
    text = f"HTTP {status}" + (f" {detail}" if detail else "") + (f"; {hint}" if hint else "")
    return safe_text(text, key)


def create_task(payload: dict[str, Any], key: str) -> str:
    """Send the one billable POST and return the task id. Never retried."""
    try:
        response = requests.post(tasks_url(), headers=_headers(key), json=payload, timeout=CREATE_TIMEOUT_SECONDS)
    except requests.exceptions.ConnectTimeout as exc:
        raise Seed3DError("could not connect to Ark; no task was created") from exc
    except requests.RequestException as exc:
        raise CreateUnconfirmed(
            f"the create request did not complete ({type(exc).__name__}); Ark may still have accepted it"
        ) from exc
    if response.status_code >= 500 or response.status_code in _AMBIGUOUS_CREATE_CODES:
        raise CreateUnconfirmed(f"Ark answered the create request with {_http_detail(response, key)}")
    if response.status_code >= 400:
        raise Seed3DError(f"Ark rejected the request ({_http_detail(response, key)}); no task was created")
    task_id = (_json_object(response) or {}).get("id")
    if not isinstance(task_id, str) or not TASK_ID_PATTERN.fullmatch(task_id):
        raise CreateUnconfirmed("Ark accepted the create request but returned no usable task id")
    return task_id


def _read_task(task_id: str, key: str) -> dict[str, Any]:
    try:
        response = requests.get(tasks_url(task_id), headers=_headers(key), timeout=READ_TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise _Transient(type(exc).__name__) from exc
    if response.status_code == 429 or response.status_code >= 500:
        raise _Transient(f"HTTP {response.status_code}")
    if response.status_code >= 400:
        raise Seed3DError(f"Ark task {task_id} could not be read ({_http_detail(response, key)})")
    task = _json_object(response)
    if task is None:
        raise Seed3DError(f"Ark task {task_id} could not be read (the response was not a task object)")
    return task


def task_status(task: dict[str, Any]) -> str:
    return str(task.get("status") or "").lower()


def query_task(task_id: str, key: str) -> dict[str, Any]:
    """Read a task once, repeating only transient failures."""
    reason = ""
    for attempt in range(QUERY_ATTEMPTS):
        if attempt:
            time.sleep(QUERY_BACKOFF_SECONDS * attempt)
        try:
            return _read_task(task_id, key)
        except _Transient as exc:
            reason = str(exc)
    raise Seed3DError(f"Ark task {task_id} could not be read after {QUERY_ATTEMPTS} attempts ({reason})")


def poll_task(task_id: str, key: str, *, interval: float, timeout: float) -> dict[str, Any]:
    """Read a task until it reaches a terminal status or ``timeout`` seconds pass."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            task = _read_task(task_id, key)
        except _Transient:
            task = None
        if task is not None:
            status = task_status(task)
            if status in TERMINAL_STATUSES:
                return task
            if status not in ACTIVE_STATUSES:
                raise Seed3DError(f"Ark task {task_id} reported an unknown status: {status or '<empty>'}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PollTimeout(f"Ark task {task_id} was still in progress after {timeout:g} seconds")
        time.sleep(min(interval, remaining))


def cancel_task(task_id: str, key: str) -> None:
    """Send DELETE. Ark cancels a queued task; for a finished one it deletes the record."""
    try:
        response = requests.delete(tasks_url(task_id), headers=_headers(key), timeout=READ_TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise Seed3DError(f"the cancel request for Ark task {task_id} did not complete ({type(exc).__name__})") from exc
    if response.status_code >= 400:
        raise Seed3DError(f"Ark task {task_id} could not be cancelled ({_http_detail(response, key)})")
