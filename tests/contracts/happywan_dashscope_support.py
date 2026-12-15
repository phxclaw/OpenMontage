"""Shared fakes and fixtures for the official HappyWan adapter tests.

Nothing here touches the network or a real credential.
"""

from __future__ import annotations

import wave
from pathlib import Path

import pytest

FAKE_KEY = "sk-fake-happywan-key-0123456789"
WORKSPACE = "llm-ws0123456789"
REGION = "cn-beijing"
HOST = f"https://{WORKSPACE}.{REGION}.maas.aliyuncs.com"
CREATE_URL = f"{HOST}/api/v1/services/aigc/video-generation/video-synthesis"
TASK_ID = "0385dc79-5ff8-4d82-bcb6-abcdef012345"
VIDEO_URL = (
    "https://dashscope-result-bj.oss-cn-beijing.aliyuncs.com/x/video.mp4"
    "?Expires=1&Signature=signed-secret"
)


class _FakeResponse:
    def __init__(
        self,
        payload: object = None,
        *,
        status_code: int = 200,
        chunks: tuple[bytes, ...] = (),
        headers: dict | None = None,
    ) -> None:
        self._payload = payload
        self.status_code = status_code
        self._chunks = chunks
        self.headers = headers or {}

    def json(self) -> object:
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload

    def iter_content(self, chunk_size: int = 0):
        yield from self._chunks

    def close(self) -> None:
        return None

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_: object) -> None:
        return None


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", FAKE_KEY)
    monkeypatch.setenv("DASHSCOPE_WORKSPACE_ID", WORKSPACE)
    monkeypatch.setenv("DASHSCOPE_REGION", REGION)
    monkeypatch.setattr("time.sleep", lambda *_: None)


@pytest.fixture
def no_http(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("no HTTP request may be sent in this test")

    monkeypatch.setattr("requests.post", fail)
    monkeypatch.setattr("requests.get", fail)


def _png(path: Path, size: tuple[int, int] = (320, 320)) -> Path:
    from PIL import Image

    Image.new("RGB", size, (10, 20, 30)).save(path)
    return path


def _wav(path: Path, seconds: float = 3.0) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x00" * int(8000 * seconds))
    return path


def _succeeded(usage_duration: float = 5.0, **output: object) -> dict:
    return {
        "request_id": "req-1",
        "model": "happywan-prime",
        "output": {
            "task_id": TASK_ID,
            "task_status": "SUCCEEDED",
            "video_url": VIDEO_URL,
            "output_format": "mp4",
            **output,
        },
        "usage": {
            "video_count": 1,
            "duration": usage_duration,
            "input_video_duration": 0.0,
            "output_video_duration": usage_duration,
            "fps": 24,
            "SR": 720,
            "ratio": "16:9",
        },
    }


def _pending(status: str = "PENDING") -> dict:
    return {
        "request_id": "req-0",
        "output": {"task_id": TASK_ID, "task_status": status},
    }


class _Http:
    """Scripted fake for requests.post / requests.get."""

    def __init__(self, monkeypatch, *, post=None, gets=()):
        self.posts: list[dict] = []
        self.gets: list[dict] = []
        self._post = post if post is not None else _FakeResponse(_pending())
        self._gets = list(gets)
        monkeypatch.setattr("requests.post", self.post)
        monkeypatch.setattr("requests.get", self.get)

    def post(self, url, **kwargs):
        self.posts.append({"url": url, **kwargs})
        if isinstance(self._post, Exception):
            raise self._post
        return self._post

    def get(self, url, **kwargs):
        self.gets.append({"url": url, **kwargs})
        item = self._gets.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
