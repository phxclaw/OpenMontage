"""Contract tests for the official Alibaba Model Studio (Bailian) HappyWan adapter.

Covers the tool contract, workspace-domain endpoint validation and request
construction. Every HTTP call is mocked: this suite never creates a paid task,
reads a real credential, or opens a network connection.
"""

from __future__ import annotations

import base64
import shutil

import pytest
from jsonschema import Draft202012Validator

from tests.contracts.happywan_dashscope_support import (  # noqa: F401
    CREATE_URL,
    FAKE_KEY,
    HOST,
    REGION,
    TASK_ID,
    VIDEO_URL,
    WORKSPACE,
    _FakeResponse,
    _Http,
    _pending,
    _png,
    _succeeded,
    _wav,
    configured,
    no_http,
)
from tools._dashscope_happywan import media as hw_media
from tools._dashscope_happywan.endpoint import (
    REGIONS,
    ConfigError,
    resolve_api_key,
    resolve_endpoint,
    validate_task_id,
)
from tools._dashscope_happywan.request import build_request
from tools.base_tool import BaseTool, ToolRuntime, ToolStatus
from tools.video.happywan_dashscope_video import HappyWanDashscopeVideo


# ---------------------------------------------------------------------------
# Tool contract and discovery
# ---------------------------------------------------------------------------


class TestContract:
    def test_identity_and_capabilities(self):
        assert issubclass(HappyWanDashscopeVideo, BaseTool)
        tool = HappyWanDashscopeVideo()
        assert tool.name == "happywan_dashscope_video"
        assert tool.provider == "dashscope"
        assert tool.capability == "video_generation"
        assert tool.runtime == ToolRuntime.API
        for operation in ("text_to_video", "image_to_video", "reference_to_video"):
            assert tool.supports[operation] is True
            assert operation in tool.capabilities
        assert tool.supports["last_frame"] is True
        assert tool.supports["reference_video"] is True
        assert tool.supports["local_video"] is False
        assert tool.dependencies == [
            "env:DASHSCOPE_API_KEY",
            "env:DASHSCOPE_WORKSPACE_ID",
            "env:DASHSCOPE_REGION",
        ]
        # A paid create must never be auto-retried into a duplicate task.
        assert tool.retry_policy.max_retries == 0
        assert "happywan_fal_video" in tool.fallback_tools

    def test_schema_is_valid_and_does_not_disturb_selector_defaults(self):
        tool = HappyWanDashscopeVideo()
        Draft202012Validator.check_schema(tool.input_schema)
        props = tool.input_schema["properties"]
        # An enum (or model_catalog) here would make {"model": "happywan"}
        # ambiguous with happywan_fal_video in the selector.
        assert "enum" not in props["model"]
        assert "model_catalog" not in tool.get_info()
        assert not hasattr(tool, "routes")
        # The selector uploads local images to fal for tools exposing image_url.
        assert "image_url" not in props
        assert props["model_variant"]["enum"] == ["standard", "prime", "prime-us"]

    def test_status_requires_key_workspace_and_region(self, monkeypatch):
        for name in (
            "DASHSCOPE_API_KEY",
            "DASHSCOPE_WORKSPACE_ID",
            "DASHSCOPE_REGION",
        ):
            monkeypatch.delenv(name, raising=False)
        tool = HappyWanDashscopeVideo()
        assert tool.get_status() == ToolStatus.UNAVAILABLE
        monkeypatch.setenv("DASHSCOPE_API_KEY", FAKE_KEY)
        assert tool.get_status() == ToolStatus.UNAVAILABLE
        monkeypatch.setenv("DASHSCOPE_WORKSPACE_ID", WORKSPACE)
        assert tool.get_status() == ToolStatus.UNAVAILABLE
        monkeypatch.setenv("DASHSCOPE_REGION", REGION)
        assert tool.get_status() == ToolStatus.AVAILABLE
        monkeypatch.setenv("DASHSCOPE_REGION", "cn-shanghai")
        assert tool.get_status() == ToolStatus.UNAVAILABLE
        monkeypatch.setenv("DASHSCOPE_REGION", REGION)
        monkeypatch.setenv("DASHSCOPE_WORKSPACE_ID", "evil.example.com")
        assert tool.get_status() == ToolStatus.UNAVAILABLE

    def test_registry_discovers_tool_alongside_fal(self):
        from tools.tool_registry import ToolRegistry

        registry = ToolRegistry()
        registry.discover()
        names = {t.name for t in registry.get_by_capability("video_generation")}
        assert {"happywan_dashscope_video", "happywan_fal_video"} <= names

    def test_exact_model_still_routes_only_to_fal(self, monkeypatch, configured):
        from tools.video.video_selector import VideoSelector

        monkeypatch.setenv("FAL_KEY", "test")
        selector = VideoSelector()
        candidates = selector._filter_candidates(
            {"model": "happywan", "prompt": "x"}, selector._providers()
        )
        assert [t.name for t in candidates] == ["happywan_fal_video"]

    def test_auto_ranking_does_not_outrank_the_existing_fal_route(
        self, monkeypatch, configured
    ):
        """Adding this adapter must not change what auto-selection prefers."""
        from tools.video.video_selector import VideoSelector

        monkeypatch.setenv("FAL_KEY", "test")
        for operation in ("text_to_video", "image_to_video", "reference_to_video"):
            ranked = VideoSelector().execute(
                {"operation": "rank", "target_operation": operation, "prompt": "x"}
            )
            scores = {
                entry["tool_name"]: entry["weighted_score"]
                for entry in ranked.data["rankings"]
            }
            assert (
                scores["happywan_dashscope_video"] <= scores["happywan_fal_video"]
            ), operation

    def test_preferred_tool_routes_to_official_adapter(self, configured):
        from tools.video.video_selector import VideoSelector

        selector = VideoSelector()
        candidates = selector._filter_candidates(
            {
                "preferred_tool": "happywan_dashscope_video",
                "model_variant": "prime",
                "prompt": "x",
            },
            selector._providers(),
        )
        assert [t.name for t in candidates] == ["happywan_dashscope_video"]


# ---------------------------------------------------------------------------
# Workspace-domain endpoint, region and credential validation
# ---------------------------------------------------------------------------


class TestEndpoint:
    @pytest.mark.parametrize("region", REGIONS)
    def test_documented_regions_build_workspace_domain(self, region):
        endpoint = resolve_endpoint(
            {"DASHSCOPE_WORKSPACE_ID": WORKSPACE, "DASHSCOPE_REGION": region}
        )
        base = f"https://{WORKSPACE}.{region}.maas.aliyuncs.com"
        assert endpoint.create_url == (
            f"{base}/api/v1/services/aigc/video-generation/video-synthesis"
        )
        assert endpoint.task_url(TASK_ID) == f"{base}/api/v1/tasks/{TASK_ID}"

    def test_documented_region_list_is_exact(self):
        assert set(REGIONS) == {
            "cn-beijing",
            "ap-southeast-1",
            "ap-northeast-1",
            "eu-central-1",
            "us-east-1",
            "cn-hongkong",
        }

    @pytest.mark.parametrize(
        "workspace",
        [
            "",
            "   ",
            "{WorkspaceId}",
            "a.b",
            "evil.example.com",
            "evil.example.com/",
            "user@evil",
            "ws space",
            "-leading",
            "trailing-",
            "ws:443",
            "ws/../x",
            "ws#frag",
            "ws?x=1",
            "ws\nx",
            "dashscope.aliyuncs.com",
            "w" * 64,
            "工作空间",
        ],
    )
    def test_workspace_id_must_be_a_single_dns_label(self, workspace):
        with pytest.raises(ConfigError):
            resolve_endpoint(
                {"DASHSCOPE_WORKSPACE_ID": workspace, "DASHSCOPE_REGION": REGION}
            )

    @pytest.mark.parametrize(
        "region",
        [
            "",
            "cn-shanghai",
            "CN-BEIJING",
            " cn-beijing",
            "cn-beijing.evil.example.com",
            "cn-beijing/",
            "us-west-1",
        ],
    )
    def test_region_must_be_documented(self, region):
        with pytest.raises(ConfigError):
            resolve_endpoint(
                {"DASHSCOPE_WORKSPACE_ID": WORKSPACE, "DASHSCOPE_REGION": region}
            )

    def test_missing_values_name_the_env_var_not_a_value(self):
        with pytest.raises(ConfigError, match="DASHSCOPE_WORKSPACE_ID"):
            resolve_endpoint({"DASHSCOPE_REGION": REGION})
        with pytest.raises(ConfigError, match="DASHSCOPE_REGION"):
            resolve_endpoint({"DASHSCOPE_WORKSPACE_ID": WORKSPACE})

    @pytest.mark.parametrize(
        "key",
        ["", "  ", "Bearer sk-abc", "bearer sk-abc", "sk abc", "sk\nabc", "sk-密钥"],
    )
    def test_api_key_is_validated_without_echoing_it(self, key):
        with pytest.raises(ConfigError) as exc:
            resolve_api_key({"DASHSCOPE_API_KEY": key})
        if key.strip():
            assert key not in str(exc.value)

    def test_valid_api_key_is_returned(self):
        assert resolve_api_key({"DASHSCOPE_API_KEY": FAKE_KEY}) == FAKE_KEY

    @pytest.mark.parametrize(
        "task_id", ["", "../x", "a/b", "a?b=1", "a b", "a#b", "x" * 200, None]
    )
    def test_task_id_cannot_alter_the_url(self, task_id):
        with pytest.raises(ValueError):
            validate_task_id(task_id)

    def test_no_base_url_override_reaches_the_dashscope_domain(
        self, monkeypatch, configured
    ):
        monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com")
        monkeypatch.setenv("DASHSCOPE_HAPPYWAN_BASE_URL", "https://evil.example.com")
        http = _Http(monkeypatch)
        result = HappyWanDashscopeVideo().execute(
            {"task_action": "create", "prompt": "x"}
        )
        assert result.success, result.error
        assert http.posts[0]["url"] == CREATE_URL


# ---------------------------------------------------------------------------
# Request body construction
# ---------------------------------------------------------------------------


class TestPayload:
    @pytest.mark.parametrize(
        "inputs,model",
        [
            ({}, "happywan"),
            ({"model_variant": "standard"}, "happywan"),
            ({"model_variant": "prime"}, "happywan-prime"),
            ({"model_variant": "prime-us"}, "happywan-prime-us"),
            ({"model": "happywan"}, "happywan"),
            ({"model": "happywan-prime"}, "happywan-prime"),
            ({"model": "happywan-prime-us"}, "happywan-prime-us"),
            ({"model": "happywan-prime", "model_variant": "prime"}, "happywan-prime"),
        ],
    )
    def test_text_to_video_models(self, inputs, model):
        built = build_request({"prompt": "月光下奔跑的小猫", **inputs})
        assert built.operation == "text_to_video"
        assert built.model == model
        assert built.payload == {
            "model": model,
            "input": {"prompt": "月光下奔跑的小猫"},
            "parameters": {
                "reference_task_type": "auto",
                "resolution": "720P",
                "ratio": "adaptive",
                "duration": 5,
                "audio": True,
                "watermark": False,
            },
        }
        assert built.uses_oss_url is False

    @pytest.mark.parametrize(
        "inputs",
        [
            {"model": "wan-3.0"},
            {"model": "happywan-prime", "model_variant": "standard"},
            {"model_variant": "turbo"},
            {"model": "happywan "},
        ],
    )
    def test_unknown_or_conflicting_model_is_rejected(self, inputs):
        with pytest.raises(ValueError):
            build_request({"prompt": "x", **inputs})

    def test_explicit_parameters_are_mapped(self):
        built = build_request(
            {
                "prompt": "x",
                "resolution": "1080p",
                "aspect_ratio": "9:16",
                "duration": 45,
                "generate_audio": False,
                "watermark": True,
                "return_last_frame": True,
                "output_format": "mov",
            }
        )
        assert built.payload["parameters"] == {
            "reference_task_type": "auto",
            "resolution": "1080P",
            "ratio": "9:16",
            "duration": 45,
            "audio": False,
            "watermark": True,
            "return_last_frame": True,
            "output_format": "mov",
        }

    @pytest.mark.parametrize("duration", ["auto", -1, "-1"])
    def test_smart_duration(self, duration):
        built = build_request({"prompt": "x", "duration": duration})
        assert built.payload["parameters"]["duration"] == -1

    @pytest.mark.parametrize(
        "bad",
        [
            {"duration": 1},
            {"duration": 46},
            {"duration": 2.5},
            {"duration": True},
            {"duration": "five"},
            {"duration": 0},
            {"resolution": "4k"},
            {"resolution": "2160P"},
            {"aspect_ratio": "2:1"},
            {"output_format": "webm"},
            {"audio": "yes"},
            {"watermark": 1},
            {"prompt": "x" * 25001},
            {"prompt": "   "},
            {"operation": "avatar"},
        ],
    )
    def test_invalid_parameters_are_rejected(self, bad):
        with pytest.raises(ValueError):
            build_request({"prompt": "x", **bad})

    def test_text_to_video_rejects_media_and_needs_prompt(self):
        with pytest.raises(ValueError, match="prompt"):
            build_request({"operation": "text_to_video"})
        with pytest.raises(ValueError):
            build_request(
                {
                    "operation": "text_to_video",
                    "prompt": "x",
                    "reference_image_urls": ["https://example.com/r.png"],
                }
            )

    def test_first_frame_last_frame_and_both(self):
        first = build_request(
            {"prompt": "x", "reference_image_url": "https://example.com/a.png"}
        )
        assert first.operation == "image_to_video"
        assert first.payload["input"]["media"] == [
            {"type": "first_frame", "url": "https://example.com/a.png"}
        ]
        assert first.payload["parameters"]["reference_task_type"] == "auto"
        assert first.payload["parameters"]["ratio"] == "adaptive"

        last = build_request(
            {
                "operation": "image_to_video",
                "prompt": "x",
                "end_image_url": "https://example.com/b.png",
            }
        )
        assert last.payload["input"]["media"] == [
            {"type": "last_frame", "url": "https://example.com/b.png"}
        ]

        both = build_request(
            {
                "reference_image_url": "https://example.com/a.png",
                "end_image_url": "https://example.com/b.png",
            }
        )
        assert both.operation == "image_to_video"
        assert "prompt" not in both.payload["input"]
        assert [m["type"] for m in both.payload["input"]["media"]] == [
            "first_frame",
            "last_frame",
        ]

    def test_image_to_video_frame_rules(self):
        with pytest.raises(ValueError, match="first or last frame"):
            build_request({"operation": "image_to_video", "prompt": "x"})
        with pytest.raises(ValueError, match="only one"):
            build_request(
                {
                    "reference_image_url": "https://example.com/a.png",
                    "image_url": "https://example.com/c.png",
                }
            )
        with pytest.raises(ValueError, match="cannot be combined"):
            build_request(
                {
                    "operation": "image_to_video",
                    "reference_image_url": "https://example.com/a.png",
                    "reference_video_urls": ["https://example.com/v.mp4"],
                }
            )

    def test_local_image_becomes_validated_data_uri(self, tmp_path):
        image = _png(tmp_path / "first.png")
        built = build_request({"prompt": "x", "reference_image_path": str(image)})
        url = built.payload["input"]["media"][0]["url"]
        assert url.startswith("data:image/png;base64,")
        assert base64.b64decode(url.split(",", 1)[1]) == image.read_bytes()

    def test_local_image_limits(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="240"):
            build_request(
                {"reference_image_path": str(_png(tmp_path / "s.png", (100, 400)))}
            )
        with pytest.raises(ValueError, match="8:1"):
            build_request(
                {"reference_image_path": str(_png(tmp_path / "w.png", (2400, 250)))}
            )
        bad = tmp_path / "corrupt.png"
        bad.write_bytes(b"not an image")
        with pytest.raises(ValueError, match="unreadable"):
            build_request({"reference_image_path": str(bad)})
        svg = tmp_path / "vector.svg"
        svg.write_text("<svg/>")
        with pytest.raises(ValueError, match="unsupported"):
            build_request({"reference_image_path": str(svg)})
        with pytest.raises(ValueError, match="existing local file"):
            build_request({"reference_image_path": str(tmp_path / "missing.png")})
        monkeypatch.setattr(hw_media, "MAX_IMAGE_BYTES", 10)
        with pytest.raises(ValueError, match="MB"):
            build_request(
                {"reference_image_path": str(_png(tmp_path / "big.png"))}
            )

    def test_reference_to_video_orders_and_types_media(self, tmp_path):
        image = _png(tmp_path / "ref.png")
        built = build_request(
            {
                "operation": "reference_to_video",
                "prompt": "视频 1 抱着图 2",
                "reference_image_urls": ["https://example.com/1.jpg", str(image)],
                "reference_video_urls": ["https://example.com/1.mp4"],
                "reference_audio_urls": ["https://example.com/1.mp3"],
            }
        )
        media = built.payload["input"]["media"]
        assert [m["type"] for m in media] == [
            "reference_image",
            "reference_image",
            "reference_video",
            "reference_audio",
        ]
        assert media[0]["url"] == "https://example.com/1.jpg"
        assert media[1]["url"].startswith("data:image/png;base64,")
        assert built.payload["parameters"]["reference_task_type"] == "reference"
        assert built.media_counts == {
            "reference_image": 2,
            "reference_video": 1,
            "reference_audio": 1,
        }

    def test_reference_inferred_and_audio_only_allowed(self):
        built = build_request({"reference_audio_url": "https://example.com/a.wav"})
        assert built.operation == "reference_to_video"
        assert built.payload["input"]["media"] == [
            {"type": "reference_audio", "url": "https://example.com/a.wav"}
        ]

    def test_reference_limits(self):
        def urls(count: int, suffix: str) -> list[str]:
            return [f"https://example.com/{i}.{suffix}" for i in range(count)]

        base = {"operation": "reference_to_video", "prompt": "x"}
        assert build_request({**base, "reference_image_urls": urls(50, "png")})
        with pytest.raises(ValueError, match="50"):
            build_request({**base, "reference_image_urls": urls(51, "png")})
        with pytest.raises(ValueError, match="10"):
            build_request({**base, "reference_video_urls": urls(11, "mp4")})
        with pytest.raises(ValueError, match="10"):
            build_request({**base, "reference_audio_urls": urls(11, "mp3")})
        with pytest.raises(ValueError, match="at least one"):
            build_request(base)
        with pytest.raises(ValueError, match="cannot be combined"):
            build_request(
                {
                    **base,
                    "reference_image_urls": urls(1, "png"),
                    "end_image_url": "https://example.com/last.png",
                }
            )

    def test_reference_video_durations_are_checked_when_declared(self):
        base = {
            "operation": "reference_to_video",
            "reference_video_urls": [
                "https://example.com/1.mp4",
                "https://example.com/2.mp4",
            ],
        }
        built = build_request({**base, "reference_video_durations": [20, 25]})
        assert built.reference_video_seconds == 45
        assert build_request(base).reference_video_seconds is None
        with pytest.raises(ValueError, match="match"):
            build_request({**base, "reference_video_durations": [20]})
        with pytest.raises(ValueError, match="2 to 45"):
            build_request({**base, "reference_video_durations": [1, 20]})
        with pytest.raises(ValueError, match="45 seconds"):
            build_request({**base, "reference_video_durations": [30, 30]})

    def test_local_video_is_rejected_with_guidance(self, tmp_path):
        video = tmp_path / "clip.mp4"
        video.write_bytes(b"\x00" * 32)
        for inputs in (
            {"reference_video_path": str(video)},
            {"reference_video_paths": [str(video)]},
            {"reference_video_urls": [str(video)]},
            {"reference_video_urls": ["data:video/mp4;base64,AAAA"]},
        ):
            with pytest.raises(ValueError, match="oss://"):
                build_request({"operation": "reference_to_video", **inputs})

    def test_oss_temporary_url_is_accepted_and_flagged(self):
        built = build_request(
            {
                "operation": "reference_to_video",
                "reference_video_urls": ["oss://dashscope-instant/x/clip.mp4"],
            }
        )
        assert built.uses_oss_url is True
        assert built.payload["input"]["media"][0]["url"].startswith("oss://")

    @pytest.mark.parametrize(
        "ref",
        ["ftp://example.com/a.png", "https://", "https://exa mple.com/a.png", "file:///etc/passwd"],
    )
    def test_malformed_remote_reference_is_rejected(self, ref):
        with pytest.raises(ValueError):
            build_request({"operation": "reference_to_video", "reference_image_urls": [ref]})

    def test_image_data_uri_is_validated(self, tmp_path):
        encoded = base64.b64encode(_png(tmp_path / "d.png").read_bytes()).decode()
        ok = build_request({"reference_image_url": f"data:image/png;base64,{encoded}"})
        assert ok.payload["input"]["media"][0]["url"].endswith(encoded)
        with pytest.raises(ValueError):
            build_request({"reference_image_url": "data:image/png;base64,@@@"})
        with pytest.raises(ValueError):
            build_request({"reference_image_url": f"data:text/html;base64,{encoded}"})

    @pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe not installed")
    def test_local_audio_is_inlined_and_duration_checked(self, tmp_path):
        built = build_request(
            {"reference_audio_path": str(_wav(tmp_path / "voice.wav", 3.0))}
        )
        assert built.payload["input"]["media"][0]["url"].startswith(
            "data:audio/wav;base64,"
        )
        with pytest.raises(ValueError, match="2 to 45"):
            build_request(
                {"reference_audio_path": str(_wav(tmp_path / "short.wav", 1.0))}
            )

    def test_inline_total_guard(self, tmp_path, monkeypatch):
        monkeypatch.setattr(hw_media, "MAX_INLINE_TOTAL_BYTES", 64)
        with pytest.raises(ValueError, match="inline"):
            build_request({"reference_image_path": str(_png(tmp_path / "i.png"))})

    def test_video_edit_rules(self):
        base = {
            "operation": "video_edit",
            "prompt": "将整个画面转换为黏土风格",
            "reference_video_urls": ["https://example.com/v.mp4"],
        }
        built = build_request({**base, "reference_image_urls": ["https://example.com/i.png"]})
        assert built.payload["parameters"]["reference_task_type"] == "edit"
        assert built.payload["parameters"]["ratio"] == "adaptive"
        assert built.payload["parameters"]["duration"] == -1
        with pytest.raises(ValueError, match="duration"):
            build_request({**base, "duration": 5})
        with pytest.raises(ValueError, match="adaptive"):
            build_request({**base, "aspect_ratio": "16:9"})
        with pytest.raises(ValueError, match="reference video"):
            build_request({"operation": "video_edit", "prompt": "x"})

    def test_video_extend_rules(self):
        base = {
            "operation": "video_extend",
            "prompt": "将视频 1 向后延长",
            "reference_video_urls": ["https://example.com/v.mp4"],
        }
        built = build_request({**base, "duration": 8})
        assert built.payload["parameters"]["reference_task_type"] == "extend"
        assert built.payload["parameters"]["duration"] == 8
        assert build_request(base).payload["parameters"]["duration"] == -1
        with pytest.raises(ValueError, match="adaptive"):
            build_request({**base, "aspect_ratio": "1:1"})
        with pytest.raises(ValueError, match="only reference video"):
            build_request({**base, "reference_image_urls": ["https://example.com/i.png"]})

    def test_first_frame_alias_is_never_silently_dropped(self):
        for operation in ("reference_to_video", "video_edit", "video_extend"):
            with pytest.raises(ValueError, match="first-frame"):
                build_request(
                    {
                        "operation": operation,
                        "prompt": "x",
                        "reference_video_urls": ["https://example.com/v.mp4"],
                        "image_url": "https://example.com/i.png",
                    }
                )

    def test_inline_guard_stops_before_loading_every_file(self, tmp_path, monkeypatch):
        images = [str(_png(tmp_path / f"{i}.png")) for i in range(4)]
        loaded: list[str] = []
        real = hw_media.resolve_media_url

        def tracking(kind, ref):
            loaded.append(ref)
            return real(kind, ref)

        monkeypatch.setattr(hw_media, "resolve_media_url", tracking)
        monkeypatch.setattr(
            hw_media, "MAX_INLINE_TOTAL_BYTES", len(real("image", images[0])) + 10
        )
        with pytest.raises(ValueError, match="inline"):
            build_request(
                {"operation": "reference_to_video", "reference_image_paths": images}
            )
        assert len(loaded) == 2

    def test_build_request_does_not_mutate_inputs(self):
        inputs = {
            "operation": "reference_to_video",
            "reference_image_urls": ["https://example.com/1.png"],
        }
        snapshot = {"operation": inputs["operation"], "reference_image_urls": list(inputs["reference_image_urls"])}
        build_request(inputs)
        assert inputs == snapshot
