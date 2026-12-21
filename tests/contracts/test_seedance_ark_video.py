"""Contract tests for direct Volcengine Ark Seedance video generation.

All HTTP calls are mocked.  This suite must never create a paid task.
"""

from __future__ import annotations

import base64
import wave

import pytest

from tools.base_tool import BaseTool, ToolRuntime, ToolStatus
from tools.video.seedance_ark import SeedanceArkVideo
from tools.video.video_selector import VideoSelector


class _FakeResponse:
    def __init__(
        self,
        payload: dict | None = None,
        *,
        content: bytes = b"",
        status_code: int = 200,
    ) -> None:
        self._payload = payload if payload is not None else {}
        self.content = content
        self.status_code = status_code

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self._payload}")


class TestContract:
    def test_identity_and_capabilities(self):
        assert issubclass(SeedanceArkVideo, BaseTool)
        tool = SeedanceArkVideo()
        assert tool.name == "seedance_ark"
        assert tool.provider == "ark"
        assert tool.capability == "video_generation"
        assert tool.runtime == ToolRuntime.API
        assert tool.supports["text_to_video"] is True
        assert tool.supports["image_to_video"] is True
        assert tool.supports["reference_to_video"] is True
        assert "env:ARK_API_KEY" in tool.dependencies

    def test_status_requires_ark_api_key(self, monkeypatch):
        monkeypatch.delenv("ARK_API_KEY", raising=False)
        assert SeedanceArkVideo().get_status() == ToolStatus.UNAVAILABLE
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        assert SeedanceArkVideo().get_status() == ToolStatus.AVAILABLE

    def test_official_model_ids(self):
        assert SeedanceArkVideo.MODEL_IDS == {
            "2.6": "doubao-seedance-2-6-261215",
            "2.6-flash": "doubao-seedance-2-6-flash-261215",
            "2.5": "doubao-seedance-2-5-260628",
            "2.5-flash": "doubao-seedance-2-5-flash-261115",
            "standard": "doubao-seedance-2-0-260128",
            "fast": "doubao-seedance-2-0-fast-260128",
            "mini": "doubao-seedance-2-0-mini-260615",
        }

    def test_seedance_25_contract_and_limits(self):
        tool = SeedanceArkVideo()
        payload = tool._build_payload(
            {
                "prompt": "A continuous cinematic chase with synchronized sound",
                "model_variant": "2.5",
                "duration": 30,
                "resolution": "720p",
                "aspect_ratio": "16:9",
            }
        )
        assert payload["model"] == "doubao-seedance-2-5-260628"
        assert payload["duration"] == 30
        assert payload["generate_audio"] is True

        assert tool.estimate_cost_cny(payload) == 45.36


class TestTaskActions:
    def test_create_uses_official_endpoint_bearer_auth_and_body(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        captured = {}

        def fake_post(url, *, headers, json, timeout):
            captured.update(url=url, headers=headers, json=json, timeout=timeout)
            return _FakeResponse({"id": "cgt-test-123"})

        monkeypatch.setattr("requests.post", fake_post)
        result = SeedanceArkVideo().execute(
            {
                "task_action": "create",
                "prompt": "A paper bird takes flight",
                "model_variant": "standard",
                "duration": 5,
                "aspect_ratio": "16:9",
                "resolution": "720p",
                "generate_audio": True,
                "watermark": False,
                "return_last_frame": True,
            }
        )

        assert result.success is True
        assert result.data["task_id"] == "cgt-test-123"
        assert result.data["status"] == "submitted"
        assert captured["url"] == (
            "https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks"
        )
        assert captured["headers"]["Authorization"] == "Bearer fake-ark-key"
        assert captured["json"] == {
            "model": "doubao-seedance-2-0-260128",
            "content": [{"type": "text", "text": "A paper bird takes flight"}],
            "duration": 5,
            "ratio": "16:9",
            "resolution": "720p",
            "generate_audio": True,
            "watermark": False,
            "return_last_frame": True,
        }

    def test_query_uses_get_and_returns_task_payload(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        captured = {}

        def fake_get(url, *, headers, timeout):
            captured.update(url=url, headers=headers, timeout=timeout)
            return _FakeResponse(
                {
                    "id": "cgt-test-123",
                    "status": "succeeded",
                    "content": {"video_url": "https://example.com/result.mp4"},
                    "usage": {"completion_tokens": 250000},
                }
            )

        monkeypatch.setattr("requests.get", fake_get)
        result = SeedanceArkVideo().execute(
            {"task_action": "query", "task_id": "cgt-test-123"}
        )

        assert result.success is True
        assert result.data["task"]["status"] == "succeeded"
        assert captured["url"].endswith(
            "/api/v3/contents/generations/tasks/cgt-test-123"
        )
        assert captured["headers"]["Authorization"] == "Bearer fake-ark-key"

    def test_cancel_uses_delete(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        captured = {}

        def fake_delete(url, *, headers, timeout):
            captured.update(url=url, headers=headers, timeout=timeout)
            return _FakeResponse({})

        monkeypatch.setattr("requests.delete", fake_delete)
        result = SeedanceArkVideo().execute(
            {"task_action": "cancel", "task_id": "cgt-test-123"}
        )

        assert result.success is True
        assert result.data == {
            "task_id": "cgt-test-123",
            "status": "cancel_requested",
        }
        assert captured["url"].endswith(
            "/api/v3/contents/generations/tasks/cgt-test-123"
        )

    def test_generate_polls_and_downloads_without_extra_submission(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        calls = {"post": 0, "task_get": 0, "download_get": 0}

        def fake_post(url, *, headers, json, timeout):
            calls["post"] += 1
            return _FakeResponse({"id": "cgt-test-123"})

        def fake_get(url, *, headers=None, timeout):
            if url.endswith("/cgt-test-123"):
                calls["task_get"] += 1
                return _FakeResponse(
                    {
                        "id": "cgt-test-123",
                        "model": "doubao-seedance-2-0-260128",
                        "status": "succeeded",
                        "content": {
                            "video_url": "https://example.com/result.mp4",
                            "last_frame_url": "https://example.com/last.png",
                        },
                        "duration": 5,
                        "resolution": "720p",
                        "ratio": "16:9",
                        "usage": {"completion_tokens": 250000},
                    }
                )
            calls["download_get"] += 1
            return _FakeResponse(content=b"fake-mp4")

        monkeypatch.setattr("requests.post", fake_post)
        monkeypatch.setattr("requests.get", fake_get)
        monkeypatch.setattr("time.sleep", lambda *_: None)
        monkeypatch.setattr(
            "tools.video._shared.probe_output",
            lambda *_: {"duration": 5.0, "width": 1280, "height": 720},
        )

        output = tmp_path / "ark.mp4"
        result = SeedanceArkVideo().execute(
            {
                "prompt": "A paper bird takes flight",
                "poll_interval_seconds": 0,
                "output_path": str(output),
            }
        )

        assert result.success is True
        assert output.read_bytes() == b"fake-mp4"
        assert result.data["task_id"] == "cgt-test-123"
        assert result.data["video_url"] == "https://example.com/result.mp4"
        assert result.data["last_frame_url"] == "https://example.com/last.png"
        assert calls == {"post": 1, "task_get": 1, "download_get": 1}


class TestInputSafety:
    def test_local_first_frame_is_embedded_without_fal_upload(
        self, monkeypatch, tmp_path
    ):
        from PIL import Image

        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        captured = {}
        image = tmp_path / "anchor.png"
        Image.new("RGB", (640, 640), "white").save(image)

        def fail_fal_upload(*args, **kwargs):
            raise AssertionError("Ark local references must never use FAL")

        def fake_post(url, *, headers, json, timeout):
            captured["payload"] = json
            return _FakeResponse({"id": "cgt-test-123"})

        monkeypatch.setattr("tools.video._shared.upload_image_fal", fail_fal_upload)
        monkeypatch.setattr("requests.post", fake_post)
        result = SeedanceArkVideo().execute(
            {
                "task_action": "create",
                "prompt": "The bird opens its wings",
                "operation": "image_to_video",
                "reference_image_path": str(image),
            }
        )

        assert result.success is True
        media = captured["payload"]["content"][1]
        assert media["type"] == "image_url"
        assert media["role"] == "first_frame"
        prefix, encoded = media["image_url"]["url"].split(",", 1)
        assert prefix == "data:image/png;base64"
        assert base64.b64decode(encoded) == image.read_bytes()

    def test_reference_media_roles_follow_official_contract(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        captured = {}

        def fake_post(url, *, headers, json, timeout):
            captured["payload"] = json
            return _FakeResponse({"id": "cgt-test-123"})

        monkeypatch.setattr("requests.post", fake_post)
        result = SeedanceArkVideo().execute(
            {
                "task_action": "create",
                "prompt": "Match the supplied look and rhythm",
                "operation": "reference_to_video",
                "reference_image_urls": ["https://example.com/look.png"],
                "reference_video_urls": ["https://example.com/motion.mp4"],
                "reference_audio_urls": ["https://example.com/voice.mp3"],
            }
        )

        assert result.success is True
        assert captured["payload"]["content"][1:] == [
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/look.png"},
                "role": "reference_image",
            },
            {
                "type": "video_url",
                "video_url": {"url": "https://example.com/motion.mp4"},
                "role": "reference_video",
            },
            {
                "type": "audio_url",
                "audio_url": {"url": "https://example.com/voice.mp3"},
                "role": "reference_audio",
            },
        ]

    @pytest.mark.parametrize(
        "inputs, message",
        [
            ({"task_action": "create", "prompt": ""}, "prompt"),
            (
                {
                    "task_action": "create",
                    "prompt": "x",
                    "duration": 3,
                },
                "duration",
            ),
            (
                {
                    "task_action": "create",
                    "prompt": "x",
                    "operation": "image_to_video",
                },
                "reference image",
            ),
            (
                {"task_action": "query", "task_id": "../not-valid"},
                "task_id",
            ),
        ],
    )
    def test_invalid_input_never_reaches_network(self, inputs, message, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")

        def fail_network(*args, **kwargs):
            raise AssertionError("invalid input must not call the network")

        monkeypatch.setattr("requests.post", fail_network)
        monkeypatch.setattr("requests.get", fail_network)
        monkeypatch.setattr("requests.delete", fail_network)
        result = SeedanceArkVideo().execute(inputs)
        assert result.success is False
        assert message in result.error.lower()

    def test_errors_redact_api_key(self, monkeypatch):
        api_key = "unit-test-api-key-redaction-marker"
        monkeypatch.setenv("ARK_API_KEY", api_key)

        def failing_post(*args, **kwargs):
            raise RuntimeError(f"request failed using {api_key}")

        monkeypatch.setattr("requests.post", failing_post)
        result = SeedanceArkVideo().execute({"task_action": "create", "prompt": "x"})
        assert result.success is False
        assert api_key not in result.error
        assert "[redacted]" in result.error

    def test_download_errors_redact_signed_url_and_preserve_task_id(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")

        def fake_post(*args, **kwargs):
            return _FakeResponse({"id": "cgt-paid-123"})

        def fake_get(url, **kwargs):
            if url.endswith("/cgt-paid-123"):
                return _FakeResponse(
                    {
                        "id": "cgt-paid-123",
                        "status": "succeeded",
                        "content": {
                            "video_url": (
                                "https://cdn.example/video.mp4"
                                "?X-Signature=unit-test-signature-marker"
                            )
                        },
                    }
                )
            raise RuntimeError(f"download failed: {url}")

        monkeypatch.setattr("requests.post", fake_post)
        monkeypatch.setattr("requests.get", fake_get)
        result = SeedanceArkVideo().execute({"prompt": "x"})
        assert result.success is False
        assert result.data["task_id"] == "cgt-paid-123"
        assert result.data["recovery_action"] == "query"
        assert "unit-test-signature-marker" not in result.error
        assert "?[redacted]" in result.error

    def test_terminal_failure_redacts_signed_input_url(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")

        def fake_post(*args, **kwargs):
            return _FakeResponse({"id": "cgt-paid-123"})

        def fake_get(*args, **kwargs):
            return _FakeResponse(
                {
                    "id": "cgt-paid-123",
                    "status": "failed",
                    "error": {
                        "code": "InputFetchFailed",
                        "message": (
                            "cannot fetch https://media.example/a.mp4"
                            "?X-Signature=unit-test-signature-marker"
                        ),
                    },
                }
            )

        monkeypatch.setattr("requests.post", fake_post)
        monkeypatch.setattr("requests.get", fake_get)
        result = SeedanceArkVideo().execute({"prompt": "x"})
        assert result.success is False
        assert result.data["task_id"] == "cgt-paid-123"
        assert "unit-test-signature-marker" not in result.error
        assert "?[redacted]" in result.error

    def test_corrupt_or_tiny_local_image_never_reaches_network(
        self, monkeypatch, tmp_path
    ):
        from PIL import Image

        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")

        def fail_network(*args, **kwargs):
            raise AssertionError("invalid local image must not call network")

        monkeypatch.setattr("requests.post", fail_network)
        corrupt = tmp_path / "corrupt.png"
        corrupt.write_bytes(b"\x89PNG\r\n\x1a\nmock")
        corrupt_result = SeedanceArkVideo().execute(
            {
                "task_action": "create",
                "prompt": "x",
                "operation": "image_to_video",
                "reference_image_path": str(corrupt),
            }
        )
        assert corrupt_result.success is False
        assert "unreadable or corrupt" in corrupt_result.error

        tiny = tmp_path / "tiny.png"
        Image.new("RGB", (1, 1), "white").save(tiny)
        tiny_result = SeedanceArkVideo().execute(
            {
                "task_action": "create",
                "prompt": "x",
                "operation": "image_to_video",
                "reference_image_path": str(tiny),
            }
        )
        assert tiny_result.success is False
        assert "300 to 6000" in tiny_result.error

    def test_corrupt_or_tiny_image_data_uri_never_reaches_network(self, monkeypatch):
        from io import BytesIO

        from PIL import Image

        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")

        def fail_network(*args, **kwargs):
            raise AssertionError("invalid image Data URI must not call network")

        monkeypatch.setattr("requests.post", fail_network)
        corrupt = SeedanceArkVideo().execute(
            {
                "task_action": "create",
                "prompt": "x",
                "operation": "image_to_video",
                "reference_image_url": "data:image/png;base64,NOT-BASE64",
            }
        )
        assert corrupt.success is False
        assert "strict base64" in corrupt.error

        buffer = BytesIO()
        Image.new("RGB", (1, 1), "white").save(buffer, format="PNG")
        tiny_uri = "data:image/png;base64," + base64.b64encode(
            buffer.getvalue()
        ).decode("ascii")
        tiny = SeedanceArkVideo().execute(
            {
                "task_action": "create",
                "prompt": "x",
                "operation": "image_to_video",
                "reference_image_url": tiny_uri,
            }
        )
        assert tiny.success is False
        assert "300 to 6000" in tiny.error

    def test_rejects_bearer_prefix_before_network(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "Bearer fake-ark-key")

        def fail_network(*args, **kwargs):
            raise AssertionError("invalid API Key config must not call network")

        monkeypatch.setattr("requests.post", fail_network)
        result = SeedanceArkVideo().execute({"task_action": "create", "prompt": "x"})
        assert result.success is False
        assert "remove the 'Bearer ' prefix" in result.error

    def test_rejects_local_reference_video_before_network(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        video = tmp_path / "reference.mp4"
        video.write_bytes(b"not-a-real-video")

        def fail_network(*args, **kwargs):
            raise AssertionError("local video must not reach the Ark API")

        monkeypatch.setattr("requests.post", fail_network)
        result = SeedanceArkVideo().execute(
            {
                "task_action": "create",
                "prompt": "match this motion",
                "operation": "reference_to_video",
                "reference_video_path": str(video),
            }
        )
        assert result.success is False
        assert "reference_video_path is not supported by ark" in result.error.lower()

    def test_rejects_fast_1080p_before_network(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")

        def fail_network(*args, **kwargs):
            raise AssertionError("unsupported resolution must not call network")

        monkeypatch.setattr("requests.post", fail_network)
        result = SeedanceArkVideo().execute(
            {
                "task_action": "create",
                "prompt": "x",
                "model_variant": "fast",
                "resolution": "1080p",
            }
        )
        assert result.success is False
        assert "only 480p or 720p" in result.error

    def test_short_local_audio_never_reaches_network(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        audio = tmp_path / "short.wav"
        with wave.open(str(audio), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(8000)
            writer.writeframes(b"\0\0" * 8000)

        def fail_network(*args, **kwargs):
            raise AssertionError("invalid local audio must not call network")

        monkeypatch.setattr("requests.post", fail_network)
        result = SeedanceArkVideo().execute(
            {
                "task_action": "create",
                "prompt": "match audio1",
                "operation": "reference_to_video",
                "reference_image_urls": ["https://example.com/look.png"],
                "reference_audio_path": str(audio),
            }
        )
        assert result.success is False
        assert "2 to 15 seconds" in result.error

    def test_invalid_exchange_rate_fails_before_paid_post(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        monkeypatch.setenv("ARK_CNY_PER_USD", "not-a-number")

        def fail_network(*args, **kwargs):
            raise AssertionError("local cost config error must precede paid POST")

        monkeypatch.setattr("requests.post", fail_network)
        result = SeedanceArkVideo().execute({"task_action": "create", "prompt": "x"})
        assert result.success is False
        assert result.data == {}

    @pytest.mark.parametrize("exchange_rate", ["nan", "inf", "-inf"])
    def test_non_finite_exchange_rate_never_reaches_paid_post(
        self, monkeypatch, exchange_rate
    ):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        monkeypatch.setenv("ARK_CNY_PER_USD", exchange_rate)

        def fail_network(*args, **kwargs):
            raise AssertionError("non-finite exchange rate reached paid POST")

        monkeypatch.setattr("requests.post", fail_network)
        result = SeedanceArkVideo().execute({"task_action": "create", "prompt": "x"})
        assert result.success is False
        assert "finite" in result.error

    @pytest.mark.parametrize("exchange_rate", ["nan", "inf", "-inf"])
    def test_non_finite_exchange_rate_never_returns_query_cost(
        self, monkeypatch, exchange_rate
    ):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        monkeypatch.setenv("ARK_CNY_PER_USD", exchange_rate)
        monkeypatch.setattr(
            "requests.get",
            lambda *args, **kwargs: _FakeResponse(
                {
                    "id": "task-query-cost",
                    "status": "succeeded",
                    "model": "doubao-seedance-2-0-260128",
                    "usage": {"completion_tokens": 108_000},
                }
            ),
        )
        result = SeedanceArkVideo().execute(
            {"task_action": "query", "task_id": "task-query-cost"}
        )
        assert result.success is False
        assert "finite" in result.error

    @pytest.mark.parametrize("custom_price", ["nan", "inf", "-inf"])
    def test_non_finite_custom_price_never_returns_query_cost(
        self, monkeypatch, custom_price
    ):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        monkeypatch.setattr(
            "requests.get",
            lambda *args, **kwargs: _FakeResponse(
                {
                    "id": "task-query-custom-cost",
                    "status": "succeeded",
                    "model": "ep-custom-account-pricing",
                    "usage": {"completion_tokens": 108_000},
                }
            ),
        )
        result = SeedanceArkVideo().execute(
            {
                "task_action": "query",
                "task_id": "task-query-custom-cost",
                "custom_price_cny_per_million_tokens": custom_price,
            }
        )
        assert result.success is False
        assert "finite" in result.error

    def test_custom_query_without_price_reports_unknown_not_zero(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        monkeypatch.setattr(
            "requests.get",
            lambda *args, **kwargs: _FakeResponse(
                {
                    "id": "task-query-custom-unknown",
                    "status": "succeeded",
                    "model": "ep-custom-account-pricing",
                    "usage": {"completion_tokens": 100_000},
                }
            ),
        )
        result = SeedanceArkVideo().execute(
            {
                "task_action": "query",
                "task_id": "task-query-custom-unknown",
            }
        )
        assert result.success is True
        assert result.cost_usd is None
        assert (
            result.data["cost_estimate_status"]
            == "unknown_custom_model_or_missing_usage"
        )

    def test_query_retries_transient_server_error(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        calls = {"count": 0}

        def fake_get(*args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                return _FakeResponse(
                    {"error": {"code": "InternalError"}},
                    status_code=503,
                )
            return _FakeResponse({"id": "cgt-test-123", "status": "running"})

        monkeypatch.setattr("requests.get", fake_get)
        monkeypatch.setattr("time.sleep", lambda *_: None)
        result = SeedanceArkVideo().execute(
            {"task_action": "query", "task_id": "cgt-test-123"}
        )
        assert result.success is True
        assert calls["count"] == 2

    def test_dry_run_is_offline_and_never_submits(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")

        def fail_network(*args, **kwargs):
            raise AssertionError("dry_run must not call the network")

        monkeypatch.setattr("requests.post", fail_network)
        result = SeedanceArkVideo().dry_run(
            {
                "prompt": "A paper bird takes flight",
                "duration": 5,
                "resolution": "720p",
            }
        )
        assert result["would_execute"] is False
        assert result["paid_submission"] is False
        assert result["api_contract"] == {
            "create": (
                "POST https://ark.cn-beijing.volces.com/api/v3/"
                "contents/generations/tasks"
            ),
            "query": (
                "GET https://ark.cn-beijing.volces.com/api/v3/"
                "contents/generations/tasks/{task_id}"
            ),
            "cancel": (
                "DELETE https://ark.cn-beijing.volces.com/api/v3/"
                "contents/generations/tasks/{task_id}"
            ),
        }
        assert "authorization" not in str(result).lower()
        assert "fake-ark-key" not in str(result)


class TestOfficialCostFormula:
    def test_standard_720p_five_seconds_without_video(self):
        tool = SeedanceArkVideo()
        inputs = {
            "prompt": "x",
            "model_variant": "standard",
            "duration": 5,
            "resolution": "720p",
            "aspect_ratio": "16:9",
        }
        assert tool.estimate_token_usage(inputs) == 108000
        assert tool.estimate_cost_cny(inputs) == pytest.approx(4.968)

    def test_input_video_duration_uses_video_price(self):
        tool = SeedanceArkVideo()
        inputs = {
            "prompt": "x",
            "operation": "reference_to_video",
            "model_variant": "standard",
            "duration": 5,
            "resolution": "720p",
            "aspect_ratio": "16:9",
            "reference_video_urls": ["https://example.com/motion.mp4"],
            "reference_video_durations": [2],
        }
        assert tool.estimate_token_usage(inputs) == 151200
        assert tool.estimate_cost_cny(inputs) == pytest.approx(4.2336)

    def test_missing_video_duration_uses_conservative_fifteen_seconds(self):
        tool = SeedanceArkVideo()
        inputs = {
            "prompt": "x",
            "operation": "reference_to_video",
            "model_variant": "standard",
            "duration": 5,
            "resolution": "720p",
            "aspect_ratio": "16:9",
            "reference_video_urls": ["https://example.com/motion.mp4"],
        }
        assert tool.estimate_token_usage(inputs) == 432000
        assert tool.estimate_cost_cny(inputs) == pytest.approx(12.096)

    def test_custom_endpoint_cost_is_unknown_not_standard_price(self):
        tool = SeedanceArkVideo()
        inputs = {
            "prompt": "x",
            "model": "ep-custom-account-pricing",
            "duration": 5,
            "resolution": "720p",
            "aspect_ratio": "16:9",
        }
        with pytest.raises(ValueError, match="pricing is unknown"):
            tool.estimate_cost_cny(inputs)
        dry = tool.dry_run(inputs)
        assert dry["valid"] is False
        assert "pricing is unknown" in dry["error"]

    def test_custom_endpoint_requires_price_before_paid_post(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")

        def fail_network(*args, **kwargs):
            raise AssertionError("unknown custom price must precede paid POST")

        monkeypatch.setattr("requests.post", fail_network)
        result = SeedanceArkVideo().execute(
            {
                "task_action": "create",
                "model": "ep-custom-account-pricing",
                "prompt": "x",
            }
        )
        assert result.success is False
        assert "pricing is unknown" in result.error

    def test_custom_endpoint_accepts_explicit_price(self):
        tool = SeedanceArkVideo()
        cost = tool.estimate_cost_cny(
            {
                "model": "ep-custom-account-pricing",
                "prompt": "x",
                "duration": 5,
                "resolution": "720p",
                "aspect_ratio": "16:9",
                "custom_price_cny_per_million_tokens": 50,
            }
        )
        assert cost == pytest.approx(5.4)

    @pytest.mark.parametrize("custom_price", ["nan", "inf", "-inf"])
    def test_non_finite_custom_price_never_reaches_paid_post(
        self, monkeypatch, custom_price
    ):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")

        def fail_network(*args, **kwargs):
            raise AssertionError("non-finite custom price reached paid POST")

        monkeypatch.setattr("requests.post", fail_network)
        result = SeedanceArkVideo().execute(
            {
                "task_action": "create",
                "model": "ep-custom-account-pricing",
                "custom_price_cny_per_million_tokens": custom_price,
                "prompt": "x",
            }
        )
        assert result.success is False
        assert "finite" in result.error

    def test_valid_audio_data_uri_reaches_mocked_create(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        audio = tmp_path / "two-seconds.wav"
        with wave.open(str(audio), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(8_000)
            writer.writeframes(b"\x00\x00" * 16_000)
        audio_uri = "data:audio/wav;base64," + base64.b64encode(
            audio.read_bytes()
        ).decode("ascii")
        observed = {}

        def fake_post(url, **kwargs):
            observed["payload"] = kwargs["json"]
            return _FakeResponse({"id": "task-audio-data-uri"})

        monkeypatch.setattr("requests.post", fake_post)
        result = SeedanceArkVideo().execute(
            {
                "task_action": "create",
                "prompt": "match this audio",
                "operation": "reference_to_video",
                "reference_image_url": "https://example.com/look.png",
                "reference_audio_url": audio_uri,
            }
        )
        assert result.success is True
        audio_items = [
            item
            for item in observed["payload"]["content"]
            if item["type"] == "audio_url"
        ]
        assert audio_items[0]["audio_url"]["url"] == audio_uri


class TestSeedance25Pricing:
    @pytest.mark.parametrize("resolution,without_video,with_video", [
        ("480p", 70, 42), ("720p", 70, 42),
        ("1080p", 77, 46), ("4k", 31, 19),
    ])
    def test_official_rates_and_actual_usage(self, resolution, without_video, with_video):
        tool = SeedanceArkVideo()
        inputs = {"model_variant": "2.5", "resolution": resolution, "duration": 5}
        task = {"model": tool.MODEL_IDS["2.5"], "resolution": resolution,
                "usage": {"completion_tokens": 1_000_000}}
        for has_video, rate in [(False, without_video), (True, with_video)]:
            params = dict(inputs)
            if has_video:
                params.update(reference_video_url="https://example.com/ref.mp4",
                              reference_video_durations=[5])
            assert tool.estimate_cost_cny(params) == round(
                tool.estimate_token_usage(params) * rate / 1_000_000, 4)
            assert tool._cost_from_task_cny(task, params) == rate

    def test_vertical_fifteen_seconds_and_explicit_override(self):
        tool = SeedanceArkVideo()
        inputs = {"model_variant": "2.5", "resolution": "720p",
                  "aspect_ratio": "9:16", "duration": 15}
        assert tool.estimate_cost_cny(inputs) == 22.68
        inputs["custom_price_cny_per_million_tokens"] = 50
        assert tool.estimate_cost_cny(inputs) == 16.2
        task = {"model": tool.MODEL_IDS["2.5"],
                "usage": {"completion_tokens": 324_000}}
        assert tool._cost_from_task_cny(task, inputs) == 16.2

    def test_create_25_uses_builtin_price_without_override(self, monkeypatch):
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        monkeypatch.setattr(
            "requests.post",
            lambda *args, **kwargs: _FakeResponse({"id": "task-25-priced"}),
        )
        result = SeedanceArkVideo().execute({
            "task_action": "create", "model_variant": "2.5",
            "prompt": "A balloon waves goodnight", "duration": 15,
            "resolution": "720p", "aspect_ratio": "9:16",
        })
        assert result.success is True
        assert result.data["task_id"] == "task-25-priced"


class TestSeedance26:
    @pytest.fixture(autouse=True)
    def offline(self, monkeypatch):
        monkeypatch.delenv("ARK_SEEDANCE_MODEL", raising=False)
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        monkeypatch.setenv("ARK_CNY_PER_USD", "7.2")
        monkeypatch.setattr(
            "requests.post", lambda *a, **kw: pytest.fail("unexpected POST")
        )
        monkeypatch.setattr(
            "requests.get", lambda *a, **kw: pytest.fail("unexpected GET")
        )

    @pytest.mark.parametrize("variant", ["2.6", "2.6-flash"])
    def test_discovery_create_and_overrides(self, monkeypatch, variant):
        tool = SeedanceArkVideo()
        model = tool.MODEL_IDS[variant]
        assert VideoSelector()._filter_candidates({"model": model}, [tool]) == [tool]
        info = tool.get_info()
        schema = info["input_schema"]["properties"]["model_variant"]
        assert schema["default"] == "standard"
        assert variant in schema["enum"]
        assert info["model_catalog"][model]["model_variant"] == variant
        assert (
            tool._build_payload({"prompt": "x"})["model"] == tool.MODEL_IDS["standard"]
        )
        params = {"prompt": "x", "model_variant": variant, "duration": 30}
        assert (
            tool.dry_run({**params, "duration": "auto"})["estimated_tokens"] == 648000
        )
        assert tool.dry_run({**params, "duration": 4})["valid"]

        def post(url, *, json, **kwargs):
            assert json["model"] == model
            assert json["duration"] == 30
            assert json["resolution"] == "720p"
            return _FakeResponse({"id": "task-26"})

        monkeypatch.setattr("requests.post", post)
        result = tool.execute({**params, "task_action": "create"})
        assert result.success and result.cost_usd == tool.estimate_cost(params)
        monkeypatch.setenv("ARK_SEEDANCE_MODEL", model)
        assert tool.dry_run({"prompt": "x", "duration": 30})["model"] == model
        explicit = {"prompt": "x", "model": tool.MODEL_IDS["fast"]}
        assert tool.dry_run(explicit)["model"] == tool.MODEL_IDS["fast"]

    @pytest.mark.parametrize(
        "variant,resolution,duration",
        [
            ("2.6", "480p", 5),
            ("2.6-flash", "480p", 5),
            ("2.6-flash", "4K", 5),
            ("2.6", "720p", 31),
            ("2.6-flash", "1080p", 3),
            ("standard", "720p", 16),
        ],
    )
    def test_invalid_before_post(self, variant, resolution, duration):
        tool = SeedanceArkVideo()
        inputs = {
            "prompt": "x",
            "model": tool.MODEL_IDS[variant],
            "resolution": resolution,
            "duration": duration,
        }
        assert not tool.dry_run(inputs)["valid"]
        assert not tool.execute(inputs).success
        with pytest.raises(ValueError):
            tool.estimate_cost(inputs)

    @pytest.mark.parametrize(
        "variant,resolution,without_video,with_video,tps",
        [
            ("2.6", "720p", 70, 42, 21600),
            ("2.6", "1080p", 77, 46, 48600),
            ("2.6", "4K", 31, 19, 194400),
            ("2.6-flash", "720p", 28, 17, 21600),
            ("2.6-flash", "1080p", 25, 15, 48600),
        ],
    )
    def test_estimates_and_query(
        self, monkeypatch, variant, resolution, without_video, with_video, tps
    ):
        tool = SeedanceArkVideo()
        task = {
            "model": tool.MODEL_IDS[variant],
            "resolution": resolution,
            "usage": {"completion_tokens": 1000000},
        }
        monkeypatch.setattr("requests.get", lambda *a, **kw: _FakeResponse(task))
        query = {"task_action": "query", "task_id": "task-26"}
        assert tool.execute(query).cost_usd is None
        params = {"prompt": "x", "model_variant": variant, "resolution": resolution}
        assert tool.dry_run(params)["estimated_cost_cny"] == round(
            5 * tps * without_video / 1e6, 4
        )
        params.update(
            operation="reference_to_video",
            reference_video_url="https://example.com/v.mp4",
        )
        assert tool.dry_run(params)["estimated_tokens"] == 35 * tps
        params["reference_video_durations"] = [2]
        assert tool.dry_run(params)["estimated_cost_cny"] == round(
            9 * tps * with_video / 1e6, 4
        )
        params["reference_video_durations"] = [30]
        assert tool.dry_run(params)["estimated_tokens"] == 35 * tps
        for includes_video, rate in [(True, with_video), (False, without_video)]:
            result = tool.execute({**query, "input_includes_video": includes_video})
            assert result.success and result.cost_usd == round(rate / 7.2, 4)
        params.update(
            duration=10,
            minimum_billable_tokens=8000000,
            custom_price_cny_per_million_tokens=10,
        )
        assert tool.estimate_cost_cny(params) == 80
        assert tool._cost_from_task_cny(task, params) == 10
        assert not tool.dry_run({**params, "minimum_billable_tokens": -1})["valid"]
        assert not tool.dry_run({**params, "reference_video_durations": [31]})["valid"]

    def test_standard_references(self):
        tool = SeedanceArkVideo()
        params = {
            "model_variant": "2.6",
            "operation": "reference_to_video",
            "reference_audio_url": "https://example.com/a.mp3",
            "reference_audio_durations": [30],
        }
        assert tool._build_payload(params)["content"][0]["role"] == "reference_audio"
        params.update(reference_image_urls=["https://example.com/i.png"] * 30)
        assert tool.dry_run(params)["valid"]
        params["reference_image_urls"].append("https://example.com/extra.png")
        assert not tool.dry_run(params)["valid"]
        frame = {
            "model_variant": "2.6",
            "operation": "image_to_video",
            "reference_image_url": "https://example.com/i.png",
        }
        assert tool._build_payload(frame)["ratio"] == "adaptive"
        assert not tool.dry_run({**frame, "aspect_ratio": "16:9"})["valid"]


class TestSeedance25Flash:
    FLASH = "doubao-seedance-2-5-flash-261115"
    # 24 fps completion tokens per second at 16:9: Flash 480p is 854x480
    # (not the 864x496 of Seedance 2.0), 720p is 1280x720. The total is
    # rounded once, after multiplying by the billed seconds.
    TOKENS_PER_SECOND = {"480p": 854 * 480 * 24 / 1024, "720p": 21600}

    @pytest.fixture(autouse=True)
    def offline(self, monkeypatch):
        monkeypatch.delenv("ARK_SEEDANCE_MODEL", raising=False)
        monkeypatch.setenv("ARK_API_KEY", "fake-ark-key")
        monkeypatch.setenv("ARK_CNY_PER_USD", "7.2")
        monkeypatch.setattr(
            "requests.post", lambda *a, **kw: pytest.fail("unexpected POST")
        )
        monkeypatch.setattr(
            "requests.get", lambda *a, **kw: pytest.fail("unexpected GET")
        )

    @staticmethod
    def _placeholder_image(path, color):
        from PIL import Image

        Image.new("RGB", (320, 320), color).save(path)
        return str(path)

    def test_discovery_and_create_submit_exact_model(self, monkeypatch):
        tool = SeedanceArkVideo()
        info = tool.get_info()
        schema = info["input_schema"]["properties"]["model_variant"]
        assert schema["default"] == "standard"
        assert "2.5-flash" in schema["enum"]
        assert info["model_catalog"][self.FLASH]["model_variant"] == "2.5-flash"
        assert VideoSelector()._filter_candidates({"model": self.FLASH}, [tool]) == [
            tool
        ]
        # Adding the variant must not move the default route.
        assert (
            tool._build_payload({"prompt": "x"})["model"] == tool.MODEL_IDS["standard"]
        )

        observed = {}

        def post(url, *, json, **kwargs):
            observed.update(json)
            return _FakeResponse({"id": "task-25-flash"})

        monkeypatch.setattr("requests.post", post)
        params = {"prompt": "x", "model_variant": "2.5-flash", "duration": 30}
        result = tool.execute({**params, "task_action": "create"})
        assert result.success, result.error
        assert result.model == self.FLASH
        assert observed["model"] == self.FLASH
        assert observed["duration"] == 30
        assert observed["resolution"] == "720p"
        assert result.cost_usd == tool.estimate_cost(params)

    @pytest.mark.parametrize("resolution", ["480p", "720p"])
    @pytest.mark.parametrize("duration", [4, 30, -1, "auto"])
    def test_text_to_video_resolutions_and_durations(self, resolution, duration):
        result = SeedanceArkVideo().dry_run(
            {
                "prompt": "x",
                "model_variant": "2.5-flash",
                "resolution": resolution,
                "duration": duration,
            }
        )
        assert result["valid"], result.get("error")
        assert result["model"] == self.FLASH
        seconds = 30 if duration in (-1, "auto") else duration
        tokens = round(seconds * self.TOKENS_PER_SECOND[resolution])
        assert result["duration"] == (-1 if duration == "auto" else duration)
        assert result["estimated_tokens"] == tokens
        assert result["estimated_cost_cny"] == round(tokens * 46 / 1e6, 4)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"resolution": "1080p"},
            {"resolution": "4k"},
            {"duration": 3},
            {"duration": 31},
        ],
    )
    def test_invalid_before_post(self, overrides):
        tool = SeedanceArkVideo()
        inputs = {"prompt": "x", "model": self.FLASH, **overrides}
        assert not tool.dry_run(inputs)["valid"]
        assert not tool.execute(inputs).success

    def test_image_to_video_first_and_last_frame(self):
        payload = SeedanceArkVideo()._build_payload(
            {
                "prompt": "x",
                "model_variant": "2.5-flash",
                "operation": "image_to_video",
                "reference_image_url": "https://example.com/first.png",
                "end_image_url": "https://example.com/last.png",
                "resolution": "480p",
            }
        )
        assert payload["model"] == self.FLASH
        assert [item.get("role") for item in payload["content"][1:]] == [
            "first_frame",
            "last_frame",
        ]

    def test_two_local_character_references_at_480p(self, tmp_path):
        """Offline dry run: two local character sheets, 480p, no video input."""
        paths = [
            self._placeholder_image(tmp_path / "character_a.png", "red"),
            self._placeholder_image(tmp_path / "character_b.png", "blue"),
        ]
        result = SeedanceArkVideo().dry_run(
            {
                "prompt": "Two characters wave at each other",
                "model_variant": "2.5-flash",
                "operation": "reference_to_video",
                "reference_image_paths": paths,
                "resolution": "480p",
                "duration": 5,
            }
        )
        assert result["valid"], result.get("error")
        assert result["paid_submission"] is False
        assert result["model"] == self.FLASH
        assert result["resolution"] == "480p"
        assert result["media_counts"] == {
            "text": 1,
            "image_url": 2,
            "video_url": 0,
            "audio_url": 0,
        }
        assert result["estimated_tokens"] == 48038
        assert result["estimated_cost_cny"] == 2.2097
        assert result["estimated_cost_usd"] == 0.3069
        assert result["cost_estimate_status"] == "estimated"

    def test_reference_count_limits(self):
        tool = SeedanceArkVideo()

        def run(**refs):
            return tool.dry_run(
                {
                    "prompt": "x",
                    "model_variant": "2.5-flash",
                    "operation": "reference_to_video",
                    **refs,
                }
            )

        images = ["https://example.com/i.png"] * 10
        videos = ["https://example.com/v.mp4"] * 5
        audios = ["https://example.com/a.mp3"] * 5
        full = run(
            reference_image_urls=images,
            reference_video_urls=videos,
            reference_audio_urls=audios,
            reference_video_durations=[6] * 5,
            reference_audio_durations=[6] * 5,
        )
        assert full["valid"], full.get("error")
        assert full["media_counts"] == {
            "text": 1,
            "image_url": 10,
            "video_url": 5,
            "audio_url": 5,
        }
        assert not run(reference_image_urls=images + images[:1])["valid"]
        assert not run(reference_video_urls=videos + videos[:1])["valid"]
        assert not run(
            reference_image_urls=images[:1], reference_audio_urls=audios + audios[:1]
        )["valid"]
        # Each modality is capped at 30 seconds in total.
        assert not run(
            reference_video_urls=videos[:2], reference_video_durations=[20, 11]
        )["valid"]
        assert not run(
            reference_image_urls=images[:1],
            reference_audio_urls=audios[:2],
            reference_audio_durations=[20, 11],
        )["valid"]
        # Like 2.5, audio needs an image or video alongside it.
        assert not run(reference_audio_urls=audios[:1])["valid"]

    @pytest.mark.parametrize("resolution", ["480p", "720p"])
    def test_video_input_rate_and_actual_usage(self, resolution):
        tool = SeedanceArkVideo()
        tps = self.TOKENS_PER_SECOND[resolution]
        params = {
            "prompt": "x",
            "model_variant": "2.5-flash",
            "operation": "reference_to_video",
            "resolution": resolution,
            "reference_video_url": "https://example.com/v.mp4",
            "reference_video_durations": [5],
        }
        assert tool.estimate_token_usage(params) == round(10 * tps)
        assert tool.estimate_cost_cny(params) == round(round(10 * tps) * 28 / 1e6, 4)
        # Unknown input length budgets the full 30-second allowance.
        del params["reference_video_durations"]
        assert tool.estimate_token_usage(params) == round(35 * tps)

        task = {
            "model": self.FLASH,
            "resolution": resolution,
            "usage": {"completion_tokens": 1_000_000},
        }
        assert tool._cost_from_task_cny(task, params) == 28
        assert tool._cost_from_task_cny(task, {"model_variant": "2.5-flash"}) == 46
        params["custom_price_cny_per_million_tokens"] = 10
        assert tool._cost_from_task_cny(task, params) == 10

    @pytest.mark.parametrize(
        ("ratio", "tokens"),
        [("16:9", 48038), ("9:16", 48038), ("adaptive", 48038)],
    )
    def test_480p_landscape_and_portrait_use_flash_dimensions(self, ratio, tokens):
        """Ark's 2.5 Flash table: 480p is 854x480 at 16:9 and 480x854 at 9:16."""
        tool = SeedanceArkVideo()
        assert tool._output_dimensions("2.5-flash", "480p", "16:9") == (854, 480)
        assert tool._output_dimensions("2.5-flash", "480p", "9:16") == (480, 854)
        params = {
            "prompt": "x",
            "model_variant": "2.5-flash",
            "resolution": "480p",
            "aspect_ratio": ratio,
        }
        assert tool.estimate_token_usage(params) == tokens
        assert tool.estimate_cost_cny(params) == 2.2097

    @pytest.mark.parametrize("variant", ["2.5", "standard", "fast", "mini"])
    @pytest.mark.parametrize("ratio", ["16:9", "9:16"])
    def test_flash_dimensions_leave_other_480p_models_alone(self, variant, ratio):
        tool = SeedanceArkVideo()
        assert sorted(tool._output_dimensions(variant, "480p", ratio)) == [496, 864]
        params = {
            "prompt": "x",
            "model_variant": variant,
            "resolution": "480p",
            "aspect_ratio": ratio,
        }
        assert tool.estimate_token_usage(params) == 50220

    @pytest.mark.parametrize(
        ("resolution", "without_video", "low", "high"),
        [("480p", 2.21, 2.42, 9.42), ("720p", 4.97, 5.44, 21.17)],
    )
    def test_official_5s_landscape_price_examples(
        self, resolution, without_video, low, high
    ):
        """Ark pricing page, 2.5 Flash, 16:9, 5 s output, CNY."""
        tool = SeedanceArkVideo()
        base = {
            "prompt": "x",
            "model_variant": "2.5-flash",
            "resolution": resolution,
            "duration": 5,
        }
        assert round(tool.estimate_cost_cny(base), 2) == without_video

        def with_video(seconds):
            return {
                **base,
                "operation": "reference_to_video",
                "reference_video_url": "https://example.com/v.mp4",
                "reference_video_durations": [seconds],
            }

        # 2-4 s inputs are billed as 4 s; the range tops out at 30 s.
        for seconds in (2, 3, 4):
            assert tool.estimate_token_usage(with_video(seconds)) == round(
                9 * self.TOKENS_PER_SECOND[resolution]
            )
            assert round(tool.estimate_cost_cny(with_video(seconds)), 2) == low
        assert round(tool.estimate_cost_cny(with_video(30)), 2) == high
        assert tool.dry_run(with_video(2))["valid"]

    def test_video_input_floor_is_limited_to_the_5s_landscape_example(self):
        tool = SeedanceArkVideo()
        tps = self.TOKENS_PER_SECOND["480p"]
        params = {
            "prompt": "x",
            "model_variant": "2.5-flash",
            "operation": "reference_to_video",
            "resolution": "480p",
            "reference_video_url": "https://example.com/v.mp4",
            "reference_video_durations": [2],
        }
        assert tool.estimate_token_usage({**params, "duration": 6}) == round(8 * tps)
        assert tool.estimate_token_usage(
            {**params, "duration": 5, "aspect_ratio": "9:16"}
        ) == round(7 * tps)
        # minimum_billable_tokens stays a 2.6-only input.
        assert tool.estimate_token_usage(
            {**params, "duration": 6, "minimum_billable_tokens": 10**9}
        ) == round(8 * tps)
        # Older models with video input keep their unfloored estimate.
        assert (
            tool.estimate_token_usage({**params, "model_variant": "standard"})
            == 7 * 10044
        )

    def test_query_prices_flash_task_under_other_process_default(self, monkeypatch):
        tool = SeedanceArkVideo()
        monkeypatch.setenv("ARK_SEEDANCE_MODEL", tool.MODEL_IDS["mini"])
        task = {
            "model": self.FLASH,
            "resolution": "480p",
            "usage": {"completion_tokens": 1_000_000},
        }
        monkeypatch.setattr("requests.get", lambda *a, **kw: _FakeResponse(task))
        result = tool.execute({"task_action": "query", "task_id": "task-25-flash"})
        assert result.success, result.error
        assert result.cost_usd == round(46 / 7.2, 4)

    @pytest.mark.parametrize("env_model", ["mini", "2.5", "ep-20261115000000-abcde"])
    def test_process_default_never_replaces_requested_flash(
        self, monkeypatch, env_model
    ):
        tool = SeedanceArkVideo()
        env_value = tool.MODEL_IDS.get(env_model, env_model)
        monkeypatch.setenv("ARK_SEEDANCE_MODEL", env_value)
        params = {"prompt": "x", "model_variant": "2.5-flash", "resolution": "480p"}

        # The variant alone is refused instead of being silently re-routed.
        conflict = tool.dry_run(params)
        assert not conflict["valid"]
        assert "ARK_SEEDANCE_MODEL" in conflict["error"]
        assert self.FLASH in conflict["error"]
        assert not tool.execute({**params, "task_action": "create"}).success
        with pytest.raises(ValueError, match="ARK_SEEDANCE_MODEL"):
            tool.estimate_cost(params)

        # The exact model ID is the reliable per-request selection.
        explicit = tool.dry_run({**params, "model": self.FLASH})
        assert explicit["valid"], explicit.get("error")
        assert explicit["model"] == self.FLASH
        assert explicit["estimated_cost_cny"] == 2.2097

        observed = {}

        def post(url, *, json, **kwargs):
            observed.update(json)
            return _FakeResponse({"id": "task-25-flash"})

        monkeypatch.setattr("requests.post", post)
        result = tool.execute({**params, "model": self.FLASH, "task_action": "create"})
        assert result.success, result.error
        assert observed["model"] == self.FLASH

        # Requests that do not ask for Flash keep the existing override.
        assert tool._resolve_model({})[0] == env_value
        assert tool._resolve_model({"model_variant": "fast"})[0] == env_value

    def test_matching_process_default_is_accepted(self, monkeypatch):
        monkeypatch.setenv("ARK_SEEDANCE_MODEL", self.FLASH)
        tool = SeedanceArkVideo()
        for params in ({"prompt": "x"}, {"prompt": "x", "model_variant": "2.5-flash"}):
            result = tool.dry_run({**params, "resolution": "480p"})
            assert result["valid"], result.get("error")
            assert result["model"] == self.FLASH
            assert result["estimated_cost_cny"] == 2.2097
