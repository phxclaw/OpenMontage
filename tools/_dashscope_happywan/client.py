"""HTTP transport for HappyWan: submit, query, poll and download.

Security properties enforced here:

* The API key is sent only to the validated workspace-dedicated host, and
  redirects are never followed on authenticated requests.
* Result downloads carry no credentials and must be HTTPS.
* Every error message is redacted (key, workspace ID, signed query strings,
  inline media, Authorization headers) before it leaves this module.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from tools._dashscope_happywan.endpoint import (
    WORKSPACE_PLACEHOLDER,
    Endpoint,
    validate_task_id,
)

SUBMIT_TIMEOUT = (10, 120)  # generous read timeout: bodies may carry Base64
QUERY_TIMEOUT = (10, 30)
DOWNLOAD_TIMEOUT = (10, 300)
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
MAX_DOWNLOAD_BYTES = 4 * 1024 * 1024 * 1024
QUERY_ATTEMPTS = 5
QUERY_BACKOFF_SECONDS = 2.0
MAX_ERROR_CHARS = 600

IN_PROGRESS_STATUSES = frozenset({"PENDING", "RUNNING"})
SUCCEEDED = "SUCCEEDED"
FAILURE_STATUSES = frozenset({"FAILED", "CANCELED", "UNKNOWN"})

_URL = re.compile(r"(?:https?|oss)://[^\s'\"<>]+", re.IGNORECASE)
_DATA_URI = re.compile(r"data:[^;,\s]+;base64,[A-Za-z0-9+/=]+", re.IGNORECASE)
_AUTHORIZATION = re.compile(
    r"(?i)(authorization['\"]?\s*[:=]\s*['\"]?)(?:bearer\s+)?[^\s'\",}]+"
)
_BEARER = re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{8,}")
# Scheme-less query strings, e.g. urllib3's "... with url: /a.mp4?Signature=..".
_BARE_QUERY = re.compile(r"(?<=[\w/.%~-])\?[^\s'\"<>\[\]()]+")


class HappyWanApiError(RuntimeError):
    """An API or transport failure. ``retryable`` marks transient conditions."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        outcome_unknown: bool = False,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        # True when a submit may have created (and billed) a task even though
        # no usable task_id came back.
        self.outcome_unknown = outcome_unknown


class HappyWanTransportError(HappyWanApiError):
    """No HTTP response arrived, so the remote outcome is unknown."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True, outcome_unknown=True)


class TaskTimeout(TimeoutError):
    """Polling gave up; the remote task may still finish and remains billable."""


def _monotonic() -> float:
    return time.monotonic()


def redact(text: object, *, secrets: tuple[str | None, ...] = ()) -> str:
    """Strip credentials and signed material from a message."""
    message = str(text)
    for secret in secrets:
        if secret:
            message = message.replace(secret, "[redacted]")
    message = _DATA_URI.sub("[redacted data URI]", message)
    message = _URL.sub(_redact_url, message)
    message = _BARE_QUERY.sub("?[redacted]", message)
    message = _AUTHORIZATION.sub(r"\1[redacted]", message)
    message = _BEARER.sub("Bearer [redacted]", message)
    if len(message) > MAX_ERROR_CHARS:
        message = message[:MAX_ERROR_CHARS] + "...[truncated]"
    return message


def redact_for(endpoint: Endpoint | None, api_key: str | None, text: object) -> str:
    """Redact, additionally masking this deployment's workspace ID."""
    message = redact(text, secrets=(api_key,))
    if endpoint is not None:
        # Case-insensitive: hostnames are lowercased by URL parsers.
        message = re.sub(
            re.escape(endpoint.workspace_id),
            lambda _: WORKSPACE_PLACEHOLDER,
            message,
            flags=re.IGNORECASE,
        )
    return message


def _redact_url(match: re.Match[str]) -> str:
    raw = match.group(0).rstrip(".,;:)]}'")
    trailing = match.group(0)[len(raw) :]
    try:
        parsed = urlsplit(raw)
        host = parsed.hostname or ""
    except ValueError:
        return "[redacted URL]" + trailing
    query = "?[redacted]" if parsed.query else ""
    return f"{parsed.scheme}://{host}{parsed.path}{query}{trailing}"


def submit_task(
    endpoint: Endpoint,
    api_key: str,
    payload: dict[str, Any],
    *,
    uses_oss_url: bool = False,
) -> dict[str, Any]:
    """Create one task. Never retried: a retry could bill a duplicate task."""
    import requests

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        # Required: the HTTP API only supports asynchronous calls.
        "X-DashScope-Async": "enable",
    }
    if uses_oss_url:
        # From Model Studio's temporary-URL guide (linked by the HappyWan
        # reference, which does not itself spell this header out).
        headers = {**headers, "X-DashScope-OssResourceResolve": "enable"}
    try:
        response = requests.post(
            endpoint.create_url,
            headers=headers,
            json=payload,
            timeout=SUBMIT_TIMEOUT,
            allow_redirects=False,
        )
    except requests.RequestException as exc:
        # Only the exception type: its text can embed URLs and headers.
        raise HappyWanTransportError(
            f"submit request failed ({type(exc).__name__})"
        ) from None
    body = _checked_body(response, "submit")
    output = body.get("output")
    task_id = output.get("task_id") if isinstance(output, dict) else None
    try:
        validate_task_id(task_id)
    except ValueError:
        raise HappyWanApiError(
            "submit response did not contain a valid output.task_id",
            outcome_unknown=True,
        ) from None
    return body


def query_task(endpoint: Endpoint, api_key: str, task_id: str) -> dict[str, Any]:
    """Fetch task state, retrying transient failures (queries are free)."""
    import requests

    url = endpoint.task_url(task_id)
    last_error = HappyWanApiError("query failed", retryable=True)
    for attempt in range(QUERY_ATTEMPTS):
        if attempt:
            time.sleep(QUERY_BACKOFF_SECONDS * (2 ** (attempt - 1)))
        try:
            response = requests.get(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=QUERY_TIMEOUT,
                allow_redirects=False,
            )
            return _checked_body(response, "query")
        except requests.RequestException as exc:
            last_error = HappyWanTransportError(
                f"query request failed ({type(exc).__name__})"
            )
        except HappyWanApiError as exc:
            if not exc.retryable:
                raise
            last_error = exc
    raise last_error


def task_status(task: dict[str, Any]) -> str:
    output = task.get("output")
    status = output.get("task_status") if isinstance(output, dict) else None
    return str(status or "").upper()


def task_failure_detail(task: dict[str, Any]) -> str:
    """``code: message`` from a failed task, wherever the API placed it."""
    output = task.get("output") if isinstance(task.get("output"), dict) else {}
    parts = [
        str(output.get(key) or task.get(key))
        for key in ("code", "message")
        if output.get(key) or task.get(key)
    ]
    return ": ".join(parts)


def poll_task(
    endpoint: Endpoint,
    api_key: str,
    task_id: str,
    *,
    interval_seconds: float,
    timeout_seconds: float,
) -> dict[str, Any]:
    """Poll until the task leaves PENDING/RUNNING or the deadline passes."""
    deadline = _monotonic() + timeout_seconds
    while True:
        task = query_task(endpoint, api_key, task_id)
        status = task_status(task)
        if status == SUCCEEDED or status in FAILURE_STATUSES:
            return task
        if status not in IN_PROGRESS_STATUSES:
            raise HappyWanApiError(
                f"unexpected task status {status or '<empty>'!r}"
            )
        if _monotonic() >= deadline:
            raise TaskTimeout(
                f"task did not finish within {timeout_seconds:g}s; it may "
                "still complete and bill - query it instead of resubmitting"
            )
        time.sleep(interval_seconds)


def download_file(url: object, output_path: Path) -> None:
    """Stream a result URL to disk atomically, without credentials."""
    import requests

    if not isinstance(url, str) or any(char.isspace() for char in url):
        raise HappyWanApiError("result URL is missing or malformed")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HappyWanApiError("result URL must be an https:// URL")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_name(output_path.name + ".part")
    try:
        # No redirects: the host the API returned is the only one contacted.
        with requests.get(
            url, stream=True, timeout=DOWNLOAD_TIMEOUT, allow_redirects=False
        ) as response:
            if response.status_code != 200:
                raise HappyWanApiError(
                    f"result download failed with HTTP {response.status_code}",
                    retryable=True,
                )
            written = 0
            with partial.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_BYTES):
                    written += len(chunk)
                    if written > MAX_DOWNLOAD_BYTES:
                        raise HappyWanApiError("result download exceeded size guard")
                    handle.write(chunk)
        if written == 0:
            raise HappyWanApiError("result download was empty", retryable=True)
        partial.replace(output_path)
    except requests.RequestException as exc:
        raise HappyWanApiError(
            f"result download failed ({type(exc).__name__})", retryable=True
        ) from None
    finally:
        partial.unlink(missing_ok=True)


def _checked_body(response: Any, action: str) -> dict[str, Any]:
    """Return the JSON object of a 200 response or raise a safe error."""
    status = int(response.status_code)
    try:
        body = response.json()
    except Exception:
        body = None
    if status == 200 and isinstance(body, dict):
        # Create failures can arrive as a top-level code/message pair.
        if body.get("code") and not isinstance(body.get("output"), dict):
            raise HappyWanApiError(f"{action} rejected: {_error_fields(body)}")
        return body
    if 300 <= status < 400:
        raise HappyWanApiError(
            f"{action} returned HTTP {status}; redirects are not followed "
            "because the request carries the API key"
        )
    detail = _error_fields(body) if isinstance(body, dict) else ""
    raise HappyWanApiError(
        f"{action} failed with HTTP {status}" + (f": {detail}" if detail else ""),
        retryable=status == 429 or status >= 500,
        # A 5xx (e.g. gateway timeout) or an unreadable 200 says nothing
        # about whether the task was created; a 4xx is a definite rejection.
        outcome_unknown=status >= 500 or status == 200,
    )


def _error_fields(body: dict[str, Any]) -> str:
    code = body.get("code")
    message = body.get("message")
    request_id = body.get("request_id")
    # request_id precedes the free-text message so truncation cannot drop it.
    head = " ".join(
        part
        for part in (
            str(code) if code else "",
            f"(request_id={request_id})" if request_id else "",
        )
        if part
    )
    return ": ".join(part for part in (head, str(message) if message else "") if part)
