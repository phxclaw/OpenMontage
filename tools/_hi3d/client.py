"""HTTP client for the Hi3D (Hitem3D) open-platform task API.

Contract (checked 2026-12-20 against the official pages):

* token   ``POST {base}/open-api/v1/auth/token``    HTTP Basic access key : secret key
  https://docs.hi3d.cn/en/api/api-reference/list/get-token
* submit  ``POST {base}/open-api/v1/submit-task``   Bearer token, multipart/form-data
  https://docs.hi3d.cn/en/api/api-reference/list/create-task
* query   ``GET  {base}/open-api/v1/query-task``    Bearer token, ``task_id`` in the query
  https://docs.hi3d.cn/en/api/api-reference/list/query-task
* codes   https://docs.hi3d.cn/en/api/api-reference/errors

Every answer is a JSON envelope ``{code, data, msg}`` whose ``code`` is separate
from the HTTP status; ``200`` is the only success code.

Submitting deducts credits, so the submit request is sent exactly once: nothing
in this module retries it. Token requests and queries are free; transient
failures of those are retried. No request follows a redirect.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, NamedTuple
from urllib.parse import urlsplit, urlunsplit

import requests


DEFAULT_BASE_URL = "https://api.hitem3d.cn"
API_PREFIX = "/open-api/v1"
TOKEN_PATH = "/auth/token"
SUBMIT_PATH = "/submit-task"
QUERY_PATH = "/query-task"
ACCESS_KEY_ENV = "HI3D_ACCESS_KEY"
SECRET_KEY_ENV = "HI3D_SECRET_KEY"
BASE_URL_ENV = "HI3D_BASE_URL"

# The docs call the task id a "string" and nothing more, so only blanks and control characters are refused.
TASK_ID_PATTERN = re.compile(r"^[^\s\x00-\x1f\x7f]{1,256}$")
ACTIVE_STATES = frozenset({"created", "queueing", "processing"})
TERMINAL_STATES = frozenset({"success", "failed"})

SUCCESS_CODE = "200"
TASK_FAILED_CODE = "50010001"
INVALID_CREDENTIALS_CODE = "40010000"
# "Internal server error. Please try again later." / "system error".
_SERVER_ERROR_CODES = frozenset({"500", "10000000"})
# Documented answers to a submit request that mean no task was created.
_REJECTION_HINTS = {
    "10030106": "the concurrent task quota is full; wait for running tasks to finish",
    "30010000": "the credit balance is too low",
    "10031001": "an uploaded file is over 20 MB",
    "10031002": "face_count is not valid for this resolution",
    "10031003": "the model does not support this resolution",
    "10031004": "the request type is not supported",
    "10031005": "images must be png, jpeg, jpg or webp",
    "10031006": "the model id is not valid",
    "10031007": "a single image and multi-view images were both sent",
    "10031008": "no image was received",
    "10031009": "more than four multi-view images were sent",
    "10031010": "an uploaded file was empty",
    "10031011": "texturing needs a mesh",
    "10031012": "mesh_url must start with http",
    "10031013": "multi_images_bit must have four positions",
    "10031014": "multi_images_bit accepts only 0 and 1",
    "10031015": "multi_images_bit does not match the number of images",
    "10031016": "the mesh must be a GLB",
    "10031017": "the model does not support texturing",
    INVALID_CREDENTIALS_CODE: f"check {ACCESS_KEY_ENV} and {SECRET_KEY_ENV}",
}

# The submit request uploads up to four 20 MB images.
SUBMIT_TIMEOUT_SECONDS = 180
READ_TIMEOUT_SECONDS = 30
QUERY_ATTEMPTS = 3
QUERY_BACKOFF_SECONDS = 2.0
# The docs give no token lifetime, so a token is used only for a short while.
TOKEN_MAX_AGE_SECONDS = 300
_MESSAGE_LIMIT = 200

# HTTP answers that do not say whether Hi3D processed the submit request.
_AMBIGUOUS_SUBMIT_STATUSES = frozenset({408, 425})

_STATUS_HINTS = {
    401: "the access token was refused",
    403: "the account may not be permitted to use this API",
    429: "rate limit reached; wait before trying again",
}


class Hi3DError(RuntimeError):
    """A failure whose message is safe and useful to show to the user."""


class SubmitUnconfirmed(Hi3DError):
    """The submit request was sent, but Hi3D's answer is unknown or unusable."""


class PollTimeout(Hi3DError):
    """The task was still queued or processing when the wait budget ran out."""


class _Transient(Exception):
    """A free request that is worth repeating: network failure, 429, or a server error."""


class Credentials(NamedTuple):
    access_key: str | None
    secret_key: str | None


class Envelope(NamedTuple):
    """Hi3D's ``{code, data, msg}`` answer. ``code`` is empty when the body was not JSON."""

    code: str
    data: Any
    message: str


def credentials() -> Credentials:
    return Credentials(
        (os.environ.get(ACCESS_KEY_ENV) or "").strip() or None,
        (os.environ.get(SECRET_KEY_ENV) or "").strip() or None,
    )


def credential_problem(creds: Credentials) -> str | None:
    """Why these credentials cannot be used, if they cannot."""
    missing = [name for name, value in ((ACCESS_KEY_ENV, creds.access_key), (SECRET_KEY_ENV, creds.secret_key))
               if not value]
    if missing:
        return f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not set"
    if ":" in str(creds.access_key):
        return f"{ACCESS_KEY_ENV} must not contain ':' (it is sent as the HTTP Basic user name)"
    try:
        f"{creds.access_key}{creds.secret_key}".encode("latin-1")
    except UnicodeEncodeError:
        return f"{ACCESS_KEY_ENV} and {SECRET_KEY_ENV} must contain only Latin-1 characters"
    return None


def base_url() -> str:
    value = (os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL).strip().rstrip("/")
    value = value.removesuffix(API_PREFIX)
    try:
        parts = urlsplit(value)
        usable = parts.scheme == "https" and bool(parts.hostname) and not (parts.username or parts.password)
    except ValueError:
        usable = False
    if not usable or parts.query or parts.fragment:
        raise Hi3DError(f"{BASE_URL_ENV} must be a plain https:// URL such as {DEFAULT_BASE_URL}")
    return value


def endpoint(path: str) -> str:
    return f"{base_url()}{API_PREFIX}{path}"


def _as_task_id(value: Any) -> str | None:
    """A task id as text, or None when the value cannot be one."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    text = str(value)
    return text if TASK_ID_PATTERN.fullmatch(text) else None


def validate_task_id(task_id: Any) -> str:
    value = _as_task_id(task_id)
    if value is None:
        raise Hi3DError("task_id is missing or invalid")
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
    """Strip keys, tokens, authorization headers and signed URL queries from text."""
    text = str(message)
    # Longest first, so a secret that contains another one is removed whole.
    known = sorted({secret for secret in (*secrets, *credentials()) if secret}, key=len, reverse=True)
    for secret in known:
        text = text.replace(secret, "[redacted]")
    text = re.sub(r"(?i)https?://[^\s'\"<>]+", _redact_url, text)
    return re.sub(r"(?i)(authorization\s*[:=]\s*)?\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}", r"\1\2 [redacted]", text)


def _envelope(response: Any) -> Envelope:
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return Envelope("", None, "")
    code = body.get("code")
    message = body.get("msg") or body.get("message") or ""
    return Envelope("" if code is None else str(code), body.get("data"), str(message)[:_MESSAGE_LIMIT])


def _detail(response: Any, answer: Envelope) -> str:
    """Describe an unsuccessful answer: HTTP status, business code, message, and a hint."""
    status = response.status_code
    parts = [f"HTTP {status}"] if status != 200 else []
    if answer.code and answer.code != SUCCESS_CODE:
        parts.append(f"code {answer.code}" + (f" {answer.message}" if answer.message else ""))
    text = ", ".join(parts) or "an unreadable answer"
    hint = _REJECTION_HINTS.get(answer.code) or _STATUS_HINTS.get(status, "")
    return safe_text(text + (f"; {hint}" if hint else ""))


def _is_server_error(response: Any, answer: Envelope) -> bool:
    return response.status_code == 429 or response.status_code >= 500 or answer.code in _SERVER_ERROR_CODES


def _request_token(creds: Credentials) -> str:
    """One token request. Raises ``_Transient`` when repeating it could help."""
    try:
        response = requests.post(
            endpoint(TOKEN_PATH),
            auth=(str(creds.access_key), str(creds.secret_key)),
            headers={"Content-Type": "application/json"},
            timeout=READ_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
    except requests.RequestException as exc:
        raise _Transient(f"the token request did not complete ({type(exc).__name__})") from exc
    answer = _envelope(response)
    if answer.code != INVALID_CREDENTIALS_CODE and _is_server_error(response, answer):
        raise _Transient(f"the token request failed ({_detail(response, answer)})")
    if response.status_code >= 400 or answer.code != SUCCESS_CODE:
        raise Hi3DError(f"Hi3D did not issue an access token ({_detail(response, answer)})")
    token = answer.data.get("accessToken") if isinstance(answer.data, dict) else None
    if not isinstance(token, str) or not token.strip() or any(char.isspace() for char in token):
        raise Hi3DError("Hi3D answered the token request without a usable accessToken")
    return token


class Session:
    """Holds the credentials and the short-lived access token for one tool call."""

    def __init__(self, creds: Credentials) -> None:
        self._creds = creds
        self._token: str | None = None
        self._issued_at = 0.0
        self._issued: tuple[str, ...] = ()

    @property
    def secrets(self) -> tuple[str, ...]:
        """Everything this session knows that must never appear in output."""
        return tuple(value for value in (self._creds.secret_key, self._creds.access_key, *self._issued) if value)

    def forget_token(self) -> None:
        self._token = None

    def token(self) -> str:
        """The current token, replaced once it is older than ``TOKEN_MAX_AGE_SECONDS``."""
        if self._token is not None and time.monotonic() - self._issued_at < TOKEN_MAX_AGE_SECONDS:
            return self._token
        token = _request_token(self._creds)
        self._token, self._issued_at, self._issued = token, time.monotonic(), (*self._issued, token)
        return token


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def submit_token(session: Session) -> str:
    """The token for a submit request. Free, so transient failures are retried; nothing is billed here."""
    reason = ""
    for attempt in range(QUERY_ATTEMPTS):
        if attempt:
            time.sleep(QUERY_BACKOFF_SECONDS * attempt)
        try:
            return session.token()
        except _Transient as exc:
            reason = str(exc)
    raise Hi3DError(f"{reason}; no task was created")


def submit_task(fields: dict[str, str], files: list[tuple[str, tuple[str, bytes, str]]], token: str) -> str:
    """Send the one credit-deducting POST and return the task id. Never retried."""
    try:
        response = requests.post(
            endpoint(SUBMIT_PATH), headers=_bearer(token), data=fields, files=files,
            timeout=SUBMIT_TIMEOUT_SECONDS, allow_redirects=False,
        )
    except requests.exceptions.ConnectTimeout as exc:
        raise Hi3DError("could not connect to Hi3D; no task was created") from exc
    except requests.RequestException as exc:
        raise SubmitUnconfirmed(
            f"the submit request did not complete ({type(exc).__name__}); Hi3D may still have accepted it"
        ) from exc
    answer = _envelope(response)
    status = response.status_code
    detail = _detail(response, answer)
    refused = status == 429 or (400 <= status < 500 and status not in _AMBIGUOUS_SUBMIT_STATUSES)
    if answer.code in _REJECTION_HINTS or refused:
        raise Hi3DError(f"Hi3D rejected the request ({detail}); no task was created")
    if status >= 400 or answer.code != SUCCESS_CODE:
        raise SubmitUnconfirmed(f"Hi3D answered the submit request with {detail}")
    task_id = _as_task_id(answer.data.get("task_id") if isinstance(answer.data, dict) else None)
    if task_id is None:
        raise SubmitUnconfirmed("Hi3D accepted the submit request but returned no usable task id")
    return task_id


def _get_task(task_id: str, session: Session) -> Any:
    try:
        return requests.get(
            endpoint(QUERY_PATH), headers=_bearer(session.token()), params={"task_id": task_id},
            timeout=READ_TIMEOUT_SECONDS, allow_redirects=False,
        )
    except requests.RequestException as exc:
        raise _Transient(type(exc).__name__) from exc


def _read_task(task_id: str, session: Session) -> dict[str, Any]:
    """Read a task once and return its ``data`` object, which always carries ``state``."""
    response = _get_task(task_id, session)
    if response.status_code == 401:
        # The token lifetime is undocumented: an expired one is replaced once.
        session.forget_token()
        response = _get_task(task_id, session)
    answer = _envelope(response)
    if answer.code == TASK_FAILED_CODE:
        return {"task_id": task_id, "state": "failed", "failure": safe_text(answer.message, *session.secrets)}
    if _is_server_error(response, answer):
        raise _Transient(_detail(response, answer))
    if response.status_code >= 400 or answer.code != SUCCESS_CODE:
        raise Hi3DError(f"Hi3D task {task_id} could not be read ({_detail(response, answer)})")
    if not isinstance(answer.data, dict):
        raise Hi3DError(f"Hi3D task {task_id} could not be read (the answer had no task data)")
    return answer.data


def task_state(task: dict[str, Any]) -> str:
    return str(task.get("state") or "").lower()


def query_task(task_id: str, session: Session) -> dict[str, Any]:
    """Read a task once, repeating only transient failures."""
    reason = ""
    for attempt in range(QUERY_ATTEMPTS):
        if attempt:
            time.sleep(QUERY_BACKOFF_SECONDS * attempt)
        try:
            return _read_task(task_id, session)
        except _Transient as exc:
            reason = str(exc)
    raise Hi3DError(f"Hi3D task {task_id} could not be read after {QUERY_ATTEMPTS} attempts ({reason})")


def poll_task(task_id: str, session: Session, *, interval: float, timeout: float) -> dict[str, Any]:
    """Read a task until it reaches a terminal state or ``timeout`` seconds pass."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            task = _read_task(task_id, session)
        except _Transient:
            task = None
        if task is not None:
            state = task_state(task)
            if state in TERMINAL_STATES:
                return task
            if state not in ACTIVE_STATES:
                raise Hi3DError(f"Hi3D task {task_id} reported an unknown state: {safe_text(state) or '<empty>'}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PollTimeout(f"Hi3D task {task_id} was still in progress after {timeout:g} seconds")
        time.sleep(min(interval, remaining))
