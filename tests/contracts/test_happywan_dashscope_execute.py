"""Execution tests for the official HappyWan adapter: submit, poll, download.

Also covers secret hygiene, caller-rate cost reporting and documentation
sync. Every HTTP call is mocked: no paid task, real credential or network.
"""

from __future__ import annotations

from pathlib import Path

import pytest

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
from tools.provider_pricing import PriceQuoteRequired
from tools.video.happywan_dashscope_video import HappyWanDashscopeVideo


# ---------------------------------------------------------------------------
# Submit / poll / download with mocked HTTP
# ---------------------------------------------------------------------------


class TestExecute:
    def test_create_sends_official_request(self, monkeypatch, configured):
        http = _Http(monkeypatch)
        result = HappyWanDashscopeVideo().execute(
            {"task_action": "create", "prompt": "x", "model_variant": "prime"}
        )
        assert result.success, result.error
        post = http.posts[0]
        assert post["url"] == CREATE_URL
        assert post["headers"] == {
            "Authorization": f"Bearer {FAKE_KEY}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
        }
        assert post["json"]["model"] == "happywan-prime"
        assert post["allow_redirects"] is False
        assert post["timeout"]
        assert http.gets == []
        assert result.data["task_id"] == TASK_ID
        assert result.data["status"] == "PENDING"
        assert result.data["recovery_action"] == "query"
        # Prime, 720P default, 5 s default: 0.9 CNY/s output, upper bound.
        assert result.data["estimated_cost_cny"] == pytest.approx(4.5)
        assert result.cost_usd == pytest.approx(0.625)
        assert result.data["cost_status"] == "official_cny_rate_upper_bound"

    def test_oss_reference_adds_resolve_header(self, monkeypatch, configured):
        http = _Http(monkeypatch)
        HappyWanDashscopeVideo().execute(
            {
                "task_action": "create",
                "operation": "reference_to_video",
                "reference_video_urls": ["oss://dashscope-instant/x/clip.mp4"],
            }
        )
        assert http.posts[0]["headers"]["X-DashScope-OssResourceResolve"] == "enable"

    def test_generate_submits_polls_and_downloads(
        self, monkeypatch, configured, tmp_path
    ):
        http = _Http(
            monkeypatch,
            gets=[
                _FakeResponse(_pending("PENDING")),
                _FakeResponse(_pending("RUNNING")),
                _FakeResponse(_succeeded(5.0)),
                _FakeResponse(chunks=(b"mp4-", b"bytes")),
            ],
        )
        output = tmp_path / "nested" / "clip.mp4"
        result = HappyWanDashscopeVideo().execute(
            {
                "prompt": "x",
                "model_variant": "prime",
                "output_path": str(output),
                "poll_interval_seconds": 0,
            }
        )
        assert result.success, result.error
        assert len(http.posts) == 1
        poll_urls = [g["url"] for g in http.gets[:3]]
        assert poll_urls == [f"{HOST}/api/v1/tasks/{TASK_ID}"] * 3
        for poll in http.gets[:3]:
            assert poll["headers"] == {"Authorization": f"Bearer {FAKE_KEY}"}
            assert poll["allow_redirects"] is False
        download = http.gets[3]
        assert download["url"] == VIDEO_URL
        assert "Authorization" not in (download.get("headers") or {})
        assert output.read_bytes() == b"mp4-bytes"
        assert not output.with_name("clip.mp4.part").exists()
        assert result.artifacts == [str(output)]
        assert result.data["output"] == str(output)
        assert result.data["task_id"] == TASK_ID
        assert result.data["usage"]["duration"] == 5.0
        assert result.data["model"] == "happywan-prime"
        assert result.model == "happywan-prime"
        # Published cn-beijing tariff x reported usage: 5 s x 0.9 CNY at 720P.
        assert result.data["cost_cny"] == pytest.approx(4.5)
        assert result.cost_usd == pytest.approx(0.625)
        assert result.data["cost_status"] == "official_cny_rate_x_usage_seconds"

    def test_caller_rate_is_applied_to_reported_usage(
        self, monkeypatch, configured, tmp_path
    ):
        _Http(
            monkeypatch,
            gets=[
                _FakeResponse(_succeeded(12.5)),
                _FakeResponse(chunks=(b"v",)),
            ],
        )
        result = HappyWanDashscopeVideo().execute(
            {
                "prompt": "x",
                "price_per_second_usd": 0.1,
                "output_path": str(tmp_path / "c.mp4"),
                "poll_interval_seconds": 0,
            }
        )
        assert result.success, result.error
        assert result.cost_usd == pytest.approx(1.25)
        assert result.data["cost_status"] == "caller_rate_x_usage_duration"
        assert result.data["cost_cny"] is None

    def test_last_frame_is_downloaded_when_returned(
        self, monkeypatch, configured, tmp_path
    ):
        http = _Http(
            monkeypatch,
            gets=[
                _FakeResponse(
                    _succeeded(last_frame_url="https://oss.example.com/l.jpg?sig=s")
                ),
                _FakeResponse(chunks=(b"video",)),
                _FakeResponse(chunks=(b"jpeg",)),
            ],
        )
        output = tmp_path / "c.mp4"
        result = HappyWanDashscopeVideo().execute(
            {
                "prompt": "x",
                "return_last_frame": True,
                "output_path": str(output),
                "poll_interval_seconds": 0,
            }
        )
        assert result.success, result.error
        assert http.posts[0]["json"]["parameters"]["return_last_frame"] is True
        last = tmp_path / "c_last_frame.jpg"
        assert last.read_bytes() == b"jpeg"
        assert result.data["last_frame_path"] == str(last)
        assert str(last) in result.artifacts

    def test_failed_task_surfaces_code_without_download(
        self, monkeypatch, configured, tmp_path
    ):
        http = _Http(
            monkeypatch,
            gets=[
                _FakeResponse(
                    {
                        "request_id": "req-f",
                        "output": {
                            "task_id": TASK_ID,
                            "task_status": "FAILED",
                            "code": "InvalidParameter",
                            "message": "The two modes are mutually exclusive.",
                        },
                    }
                )
            ],
        )
        result = HappyWanDashscopeVideo().execute(
            {"prompt": "x", "output_path": str(tmp_path / "c.mp4"),
             "poll_interval_seconds": 0}
        )
        assert result.success is False
        assert "InvalidParameter" in result.error
        assert "mutually exclusive" in result.error
        assert result.data["task_id"] == TASK_ID
        assert result.data["status"] == "FAILED"
        assert len(http.gets) == 1
        assert not (tmp_path / "c.mp4").exists()

    @pytest.mark.parametrize("status", ["UNKNOWN", "CANCELED"])
    def test_other_terminal_statuses_fail(self, monkeypatch, configured, status):
        _Http(monkeypatch, gets=[_FakeResponse(_pending(status))])
        result = HappyWanDashscopeVideo().execute(
            {"prompt": "x", "poll_interval_seconds": 0}
        )
        assert result.success is False
        assert status in result.error

    def test_timeout_keeps_task_recoverable_and_never_resubmits(
        self, monkeypatch, configured
    ):
        http = _Http(
            monkeypatch, gets=[_FakeResponse(_pending("RUNNING")) for _ in range(5)]
        )
        clock = iter([0.0, 0.0, 5.0, 50.0, 500.0, 5000.0, 50000.0])
        monkeypatch.setattr(
            "tools._dashscope_happywan.client._monotonic", lambda: next(clock)
        )
        result = HappyWanDashscopeVideo().execute(
            {"prompt": "x", "poll_interval_seconds": 0, "timeout_seconds": 10}
        )
        assert result.success is False
        assert len(http.posts) == 1
        assert result.data["task_id"] == TASK_ID
        assert result.data["recovery_action"] == "query"
        assert "did not finish" in result.error

    def test_transient_query_errors_are_retried(self, monkeypatch, configured, tmp_path):
        import requests

        http = _Http(
            monkeypatch,
            gets=[
                _FakeResponse({"code": "Throttling", "message": "slow"}, status_code=429),
                requests.ConnectionError("reset"),
                _FakeResponse({"message": "oops"}, status_code=503),
                _FakeResponse(_succeeded()),
                _FakeResponse(chunks=(b"v",)),
            ],
        )
        result = HappyWanDashscopeVideo().execute(
            {"prompt": "x", "output_path": str(tmp_path / "c.mp4"),
             "poll_interval_seconds": 0}
        )
        assert result.success, result.error
        assert len(http.posts) == 1
        assert len(http.gets) == 5

    def test_query_action_and_resume_download(self, monkeypatch, configured, tmp_path):
        http = _Http(monkeypatch, gets=[_FakeResponse(_pending("RUNNING"))])
        running = HappyWanDashscopeVideo().execute(
            {"task_action": "query", "task_id": TASK_ID}
        )
        assert running.success and running.data["status"] == "RUNNING"
        assert http.posts == []

        _Http(
            monkeypatch,
            gets=[_FakeResponse(_succeeded()), _FakeResponse(chunks=(b"late",))],
        )
        output = tmp_path / "resumed.mp4"
        done = HappyWanDashscopeVideo().execute(
            {"task_action": "query", "task_id": TASK_ID, "output_path": str(output)}
        )
        assert done.success, done.error
        assert output.read_bytes() == b"late"
        assert done.data["status"] == "SUCCEEDED"

    def test_query_without_output_path_returns_the_signed_url(
        self, monkeypatch, configured
    ):
        _Http(monkeypatch, gets=[_FakeResponse(_succeeded())])
        result = HappyWanDashscopeVideo().execute(
            {"task_action": "query", "task_id": TASK_ID}
        )
        assert result.success and result.data["video_url"] == VIDEO_URL
        assert result.artifacts == []

    def test_query_refuses_to_save_under_the_wrong_extension(
        self, monkeypatch, configured, tmp_path
    ):
        http = _Http(monkeypatch, gets=[_FakeResponse(_succeeded(output_format="mov"))])
        output = tmp_path / "c.mp4"
        result = HappyWanDashscopeVideo().execute(
            {"task_action": "query", "task_id": TASK_ID, "output_path": str(output)}
        )
        assert result.success is False and ".mov" in result.error
        assert len(http.gets) == 1 and not output.exists()
        assert result.data["task_id"] == TASK_ID

    def test_downloads_do_not_follow_redirects(self, monkeypatch, configured, tmp_path):
        http = _Http(
            monkeypatch,
            gets=[
                _FakeResponse(_succeeded()),
                _FakeResponse(
                    None, status_code=302, headers={"Location": "https://evil.example.com/"}
                ),
            ],
        )
        result = HappyWanDashscopeVideo().execute(
            {
                "prompt": "x",
                "output_path": str(tmp_path / "c.mp4"),
                "poll_interval_seconds": 0,
            }
        )
        assert result.success is False
        assert http.gets[1]["allow_redirects"] is False
        assert result.data["recovery_action"] == "query"

    def test_query_rejects_bad_task_id_before_http(self, configured, no_http):
        result = HappyWanDashscopeVideo().execute(
            {"task_action": "query", "task_id": "../../v1/other"}
        )
        assert result.success is False
        assert "task_id" in result.error

    def test_invalid_inputs_never_reach_the_network(self, configured, no_http):
        tool = HappyWanDashscopeVideo()
        for inputs in (
            {"prompt": "x", "duration": 99},
            {"task_action": "cancel", "task_id": TASK_ID},
            {"prompt": "x", "price_per_second_usd": -1},
            {"prompt": "x", "poll_interval_seconds": 600},
            {"prompt": "x", "timeout_seconds": 0},
            {"prompt": "x", "output_path": "clip.mov"},
        ):
            result = tool.execute(inputs)
            assert result.success is False, inputs
            assert result.cost_usd in (0.0, None)

    @pytest.mark.parametrize(
        "env",
        [
            {"DASHSCOPE_API_KEY": ""},
            {"DASHSCOPE_WORKSPACE_ID": ""},
            {"DASHSCOPE_REGION": ""},
            {"DASHSCOPE_REGION": "cn-shanghai"},
            {"DASHSCOPE_WORKSPACE_ID": "evil.example.com"},
            {"DASHSCOPE_API_KEY": f"Bearer {FAKE_KEY}"},
        ],
    )
    def test_bad_configuration_fails_closed(self, monkeypatch, configured, no_http, env):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        result = HappyWanDashscopeVideo().execute({"prompt": "x"})
        assert result.success is False
        assert FAKE_KEY not in (result.error or "")

    def test_submit_without_task_id_is_an_error(self, monkeypatch, configured):
        _Http(monkeypatch, post=_FakeResponse({"request_id": "r", "output": {}}))
        result = HappyWanDashscopeVideo().execute({"prompt": "x"})
        assert result.success is False
        assert "task_id" in result.error

    def test_redirects_are_not_followed_with_credentials(self, monkeypatch, configured):
        http = _Http(
            monkeypatch,
            post=_FakeResponse(
                None, status_code=302, headers={"Location": "https://evil.example.com/"}
            ),
        )
        result = HappyWanDashscopeVideo().execute({"prompt": "x"})
        assert result.success is False
        assert len(http.posts) == 1 and http.gets == []
        assert "evil.example.com" not in result.error

    def test_download_failure_keeps_the_paid_task_recoverable(
        self, monkeypatch, configured, tmp_path
    ):
        import requests

        _Http(
            monkeypatch,
            gets=[
                _FakeResponse(_succeeded()),
                requests.ConnectionError(f"failed to fetch {VIDEO_URL}"),
            ],
        )
        output = tmp_path / "c.mp4"
        result = HappyWanDashscopeVideo().execute(
            {"prompt": "x", "output_path": str(output), "poll_interval_seconds": 0}
        )
        assert result.success is False
        assert result.data["task_id"] == TASK_ID
        assert result.data["recovery_action"] == "query"
        assert "signed-secret" not in result.error
        assert not output.exists()
        assert not output.with_name("c.mp4.part").exists()

    def test_non_https_result_url_is_refused(self, monkeypatch, configured, tmp_path):
        http = _Http(
            monkeypatch,
            gets=[_FakeResponse(_succeeded(video_url="http://127.0.0.1/v.mp4"))],
        )
        result = HappyWanDashscopeVideo().execute(
            {"prompt": "x", "output_path": str(tmp_path / "c.mp4"),
             "poll_interval_seconds": 0}
        )
        assert result.success is False
        assert len(http.gets) == 1


# ---------------------------------------------------------------------------
# Secrets never leak
# ---------------------------------------------------------------------------


class TestSecretHygiene:
    def _assert_clean(self, result) -> None:
        blob = repr(result.error) + repr(result.data)
        assert FAKE_KEY not in blob
        assert WORKSPACE not in blob
        assert "signed-secret" not in blob

    def test_http_error_body_is_sanitised(self, monkeypatch, configured):
        _Http(
            monkeypatch,
            post=_FakeResponse(
                {
                    "code": "InvalidApiKey",
                    "message": f"Invalid API-key provided: {FAKE_KEY} "
                    f"Authorization: Bearer {FAKE_KEY}",
                    "request_id": "req-401",
                },
                status_code=401,
            ),
        )
        result = HappyWanDashscopeVideo().execute({"prompt": "x"})
        assert result.success is False
        assert "InvalidApiKey" in result.error
        assert "401" in result.error
        assert "req-401" in result.error
        self._assert_clean(result)

    def test_transport_exception_is_sanitised(self, monkeypatch, configured):
        import requests

        _Http(
            monkeypatch,
            post=requests.ConnectionError(
                f"HTTPSConnectionPool(host='{WORKSPACE}.{REGION}.maas.aliyuncs.com'): "
                f"{CREATE_URL}?token={FAKE_KEY} headers={{'Authorization': "
                f"'Bearer {FAKE_KEY}'}}"
            ),
        )
        result = HappyWanDashscopeVideo().execute({"prompt": "x"})
        assert result.success is False
        self._assert_clean(result)
        # A failed POST may or may not have created a task: never claim an ID.
        assert "task_id" not in result.data

    def test_failed_task_message_and_query_errors_are_sanitised(
        self, monkeypatch, configured
    ):
        _Http(
            monkeypatch,
            gets=[
                _FakeResponse(
                    {
                        "request_id": "req-f",
                        "output": {
                            "task_id": TASK_ID,
                            "task_status": "FAILED",
                            "code": "InternalError",
                            "message": f"upstream {HOST}/x?sig=signed-secret "
                            f"rejected Bearer {FAKE_KEY}",
                        },
                    }
                )
            ],
        )
        failed = HappyWanDashscopeVideo().execute(
            {"prompt": "x", "poll_interval_seconds": 0}
        )
        assert failed.success is False and "InternalError" in failed.error
        self._assert_clean(failed)

        _Http(
            monkeypatch,
            gets=[
                _FakeResponse(
                    {"code": "InvalidApiKey", "message": f"bad key {FAKE_KEY}"},
                    status_code=401,
                )
            ],
        )
        query = HappyWanDashscopeVideo().execute(
            {"task_action": "query", "task_id": TASK_ID}
        )
        assert query.success is False
        assert query.data["task_id"] == TASK_ID
        self._assert_clean(query)

    def test_bare_query_strings_and_mixed_case_workspace_are_masked(
        self, monkeypatch, configured, tmp_path
    ):
        """urllib3 prints scheme-less URLs; URL parsers lowercase hostnames."""
        from tools._dashscope_happywan import client
        from tools._dashscope_happywan.endpoint import Endpoint

        endpoint = Endpoint(workspace_id="WsAbc123", region=REGION)
        text = client.redact_for(
            endpoint,
            FAKE_KEY,
            "Max retries exceeded with url: /a.mp4?Expires=1&OSSAccessKeyId=AK"
            "&Signature=signed-secret (host='wsabc123.cn-beijing.maas.aliyuncs.com')"
            " https://WsAbc123.cn-beijing.maas.aliyuncs.com/api/v1/tasks/x",
        )
        assert "signed-secret" not in text and "OSSAccessKeyId=AK" not in text
        assert "wsabc123" not in text.lower()

        import requests

        _Http(
            monkeypatch,
            gets=[
                _FakeResponse(_succeeded(last_frame_url=VIDEO_URL)),
                _FakeResponse(chunks=(b"v",)),
                requests.ConnectionError("url: /l.jpg?Signature=signed-secret"),
            ],
        )
        result = HappyWanDashscopeVideo().execute(
            {
                "prompt": "x",
                "output_path": str(tmp_path / "c.mp4"),
                "poll_interval_seconds": 0,
            }
        )
        assert result.success, result.error
        assert "last_frame_warning" in result.data
        # Downloaded results no longer carry the signed bearer link.
        self._assert_clean(result)

    @pytest.mark.parametrize(
        "post,expected",
        [
            (_FakeResponse({"message": "gateway"}, status_code=504), "submit_outcome_unknown"),
            (_FakeResponse(None, status_code=502), "submit_outcome_unknown"),
            (_FakeResponse(None, status_code=200), "submit_outcome_unknown"),
            (_FakeResponse({"output": {}}), "submit_outcome_unknown"),
            (_FakeResponse({"code": "InvalidParameter"}, status_code=400), "not_submitted"),
            (_FakeResponse({"code": "InvalidApiKey"}, status_code=401), "not_submitted"),
            (_FakeResponse({"code": "Throttling"}, status_code=429), "not_submitted"),
            (_FakeResponse({"code": "InvalidParameter", "message": "m"}), "not_submitted"),
        ],
    )
    def test_ambiguous_submit_failures_warn_about_a_possible_task(
        self, monkeypatch, configured, post, expected
    ):
        http = _Http(monkeypatch, post=post)
        result = HappyWanDashscopeVideo().execute({"prompt": "x"})
        assert result.success is False
        assert len(http.posts) == 1 and http.gets == []
        assert result.data == {"status": expected}
        assert ("check the Model Studio console" in result.error) is (
            expected == "submit_outcome_unknown"
        )

    @pytest.mark.parametrize(
        "inputs",
        [
            {"prompt": "x", "model_variant": ["prime"]},
            {"prompt": "x", "model": {"a": 1}},
            {"prompt": "x", "operation": ["text_to_video"]},
            {"prompt": "x", "aspect_ratio": ["16:9"]},
            {"prompt": ["x"]},
            {"prompt": "x", "reference_image_urls": [["nested"]]},
            {"task_action": ["generate"], "prompt": "x"},
        ],
    )
    def test_wrong_typed_inputs_fail_cleanly(self, configured, no_http, inputs):
        tool = HappyWanDashscopeVideo()
        assert tool.execute(inputs).success is False
        assert tool.dry_run(inputs)["valid"] is False

    def test_non_json_error_body_is_not_echoed(self, monkeypatch, configured):
        _Http(monkeypatch, post=_FakeResponse(None, status_code=502))
        result = HappyWanDashscopeVideo().execute({"prompt": "x"})
        assert result.success is False
        assert "502" in result.error
        self._assert_clean(result)

    def test_success_payload_hides_key_and_inline_media(
        self, monkeypatch, configured, tmp_path
    ):
        _Http(
            monkeypatch,
            gets=[_FakeResponse(_succeeded()), _FakeResponse(chunks=(b"v",))],
        )
        result = HappyWanDashscopeVideo().execute(
            {
                "prompt": "x",
                "reference_image_path": str(_png(tmp_path / "f.png")),
                "output_path": str(tmp_path / "c.mp4"),
                "poll_interval_seconds": 0,
            }
        )
        assert result.success, result.error
        blob = repr(result.data)
        assert FAKE_KEY not in blob
        assert "base64," not in blob

    def test_get_info_and_dry_run_hide_configuration(
        self, configured, no_http, tmp_path
    ):
        tool = HappyWanDashscopeVideo()
        plan = tool.dry_run(
            {
                "prompt": "x",
                "reference_image_path": str(_png(tmp_path / "f.png")),
            }
        )
        blob = repr(tool.get_info()) + repr(plan)
        assert FAKE_KEY not in blob
        assert WORKSPACE not in blob
        assert "base64," not in blob


# ---------------------------------------------------------------------------
# Cost: caller-rate override and quote-required paths. The published tariff
# is covered in test_happywan_dashscope_pricing.py.
# ---------------------------------------------------------------------------


class TestCost:
    def test_estimate_requires_a_quote_without_a_region(self, monkeypatch):
        monkeypatch.delenv("DASHSCOPE_REGION", raising=False)
        with pytest.raises(PriceQuoteRequired):
            HappyWanDashscopeVideo().estimate_cost({"prompt": "x"})

    def test_estimate_with_caller_rate_is_an_upper_bound(self):
        tool = HappyWanDashscopeVideo()
        assert tool.estimate_cost(
            {"prompt": "x", "duration": 10, "price_per_second_usd": 0.2}
        ) == pytest.approx(2.0)
        # Smart duration may produce up to 45 seconds.
        assert tool.estimate_cost(
            {"prompt": "x", "duration": -1, "price_per_second_usd": 0.2}
        ) == pytest.approx(9.0)
        # Reference video seconds are billed too; unknown length -> 45 s bound.
        reference = {
            "operation": "reference_to_video",
            "reference_video_urls": ["https://example.com/v.mp4"],
            "duration": 5,
            "price_per_second_usd": 0.2,
        }
        assert tool.estimate_cost(reference) == pytest.approx(10.0)
        assert tool.estimate_cost(
            {**reference, "reference_video_durations": [10]}
        ) == pytest.approx(3.0)

    @pytest.mark.parametrize("rate", [0, -0.1, "abc", float("nan"), float("inf"), True])
    def test_invalid_caller_rate_is_rejected(self, rate):
        with pytest.raises(ValueError):
            HappyWanDashscopeVideo().estimate_cost(
                {"prompt": "x", "price_per_second_usd": rate}
            )

    def test_dry_run_reports_quote_required_without_http(self, configured, no_http):
        plan = HappyWanDashscopeVideo().dry_run(
            {"prompt": "x", "model_variant": "prime-us", "duration": 8}
        )
        assert plan["valid"] is True
        assert plan["would_execute"] is False
        assert plan["paid_submission"] is False
        assert plan["estimated_cost_usd"] is None
        assert plan["estimated_cost_cny"] is None
        assert plan["cost_status"] == "quote_required"
        assert "price_per_second_usd" in plan["quote_reason"]
        assert plan["model"] == "happywan-prime-us"
        assert plan["parameters"]["duration"] == 8
        assert plan["api_contract"]["create"].startswith(
            "POST https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/"
        )

    def test_dry_run_reports_invalid_requests_and_config(
        self, monkeypatch, configured, no_http
    ):
        tool = HappyWanDashscopeVideo()
        assert tool.dry_run({"prompt": "x", "duration": 99})["valid"] is False
        monkeypatch.setenv("DASHSCOPE_REGION", "cn-shanghai")
        plan = tool.dry_run({"prompt": "x"})
        assert plan["valid"] is False
        assert "DASHSCOPE_REGION" in plan["error"]


# ---------------------------------------------------------------------------
# Configuration documentation stays in sync with the adapter
# ---------------------------------------------------------------------------


class TestDocumentation:
    ROOT = Path(__file__).resolve().parents[2]

    def test_env_example_documents_every_variable_without_values(self):
        text = (self.ROOT / ".env.example").read_text(encoding="utf-8")
        for name in ("DASHSCOPE_WORKSPACE_ID", "DASHSCOPE_REGION"):
            assert f"\n{name}=\n" in text
        assert "\n# DASHSCOPE_CNY_PER_USD=7.2\n" in text

    def test_docs_describe_the_built_in_tariff_not_the_old_unquoted_state(self):
        for relative in (
            "docs/PROVIDERS.md",
            ".agents/skills/dashscope/SKILL.md",
            ".agents/skills/provider-model-refresh/SKILL.md",
        ):
            text = (self.ROOT / relative).read_text(encoding="utf-8")
            assert "DASHSCOPE_CNY_PER_USD" in text, relative
            assert "publishes no" not in text, relative
            assert "Not published in Alibaba" not in text, relative

    def test_provider_docs_and_skill_reference_the_tool(self):
        for relative in (
            "docs/PROVIDERS.md",
            ".agents/skills/dashscope/SKILL.md",
            ".agents/skills/provider-model-refresh/SKILL.md",
        ):
            text = (self.ROOT / relative).read_text(encoding="utf-8")
            assert "happywan_dashscope_video" in text, relative
