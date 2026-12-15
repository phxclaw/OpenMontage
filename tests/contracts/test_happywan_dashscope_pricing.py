"""Published cn-beijing tariff for the official HappyWan adapter.

Rates verified 2026-12-15 on Alibaba's Model Studio pricing page, CNY per
second by output resolution. Every HTTP call is mocked: no paid task, real
credential or network.
"""

from __future__ import annotations

import pytest

from tests.contracts.happywan_dashscope_support import (  # noqa: F401
    TASK_ID,
    _FakeResponse,
    _Http,
    _succeeded,
    configured,
    no_http,
)
from tools._dashscope_happywan import pricing
from tools.provider_pricing import PriceQuoteRequired
from tools.video.happywan_dashscope_video import HappyWanDashscopeVideo

BEIJING = {"DASHSCOPE_REGION": "cn-beijing"}
VIDEO_REF = {
    "operation": "reference_to_video",
    "reference_video_urls": ["https://example.com/v.mp4"],
}


def _task(model: str | None, usage: dict) -> dict:
    task = {**_succeeded(), "usage": usage}
    if model is None:
        return {key: value for key, value in task.items() if key != "model"}
    return {**task, "model": model}


class TestTariffTable:
    @pytest.mark.parametrize(
        ("model", "resolution", "input_cny", "output_cny"),
        [
            ("happywan", "480P", 0.3, 0.3),
            ("happywan", "720P", 0.6, 0.6),
            ("happywan", "1080P", 1.2, 1.2),
            ("happywan-prime", "480P", 0.27, 0.45),
            ("happywan-prime", "720P", 0.54, 0.9),
            ("happywan-prime", "1080P", 1.08, 1.8),
        ],
    )
    def test_published_rates(self, model, resolution, input_cny, output_cny):
        rate = pricing.official_rate(model, resolution, "cn-beijing")
        assert (rate.input_cny, rate.output_cny) == (input_cny, output_cny)

    def test_table_is_exactly_two_models_three_tiers(self):
        assert set(pricing.OFFICIAL_CNY_PER_SECOND) == {"happywan", "happywan-prime"}
        for tiers in pricing.OFFICIAL_CNY_PER_SECOND.values():
            assert set(tiers) == {"480P", "720P", "1080P"}

    @pytest.mark.parametrize(
        ("model", "resolution", "region"),
        [
            ("happywan", "720P", "ap-southeast-1"),
            ("happywan", "720P", None),
            ("happywan-prime-us", "720P", "cn-beijing"),
            ("happywan", "2K", "cn-beijing"),
            (None, "720P", "cn-beijing"),
        ],
    )
    def test_nothing_is_borrowed_for_unpublished_combinations(
        self, model, resolution, region
    ):
        assert pricing.official_rate(model, resolution, region) is None

    def test_get_info_exposes_the_tariff(self):
        info = HappyWanDashscopeVideo().get_info()
        assert info["pricing"]["region"] == "cn-beijing"
        assert info["pricing"]["currency"] == "CNY"
        assert info["pricing"]["rates"]["happywan-prime"]["1080P"] == {
            "input": 1.08,
            "output": 1.8,
        }
        assert info["pricing_fx_env"] == "DASHSCOPE_CNY_PER_USD"


class TestExchangeRate:
    def test_default_is_7_2(self):
        assert pricing.cny_per_usd({}) == 7.2
        assert pricing.cny_per_usd({"DASHSCOPE_CNY_PER_USD": " "}) == 7.2

    def test_configured_rate_changes_usd_only(self):
        env = {**BEIJING, "DASHSCOPE_CNY_PER_USD": "6"}
        quote = pricing.quote({"prompt": "x", "duration": 10}, env)
        assert quote.cost_cny == pytest.approx(6.0)
        assert quote.cost_usd == pytest.approx(1.0)
        assert quote.pricing["cny_per_usd"] == 6.0

    @pytest.mark.parametrize("raw", ["abc", "0", "-1", "nan", "inf"])
    def test_invalid_rate_is_rejected(self, raw):
        with pytest.raises(ValueError, match="DASHSCOPE_CNY_PER_USD"):
            pricing.cny_per_usd({"DASHSCOPE_CNY_PER_USD": raw})

    def test_invalid_rate_blocks_execute_before_any_http(
        self, monkeypatch, configured, no_http
    ):
        monkeypatch.setenv("DASHSCOPE_CNY_PER_USD", "abc")
        tool = HappyWanDashscopeVideo()
        for inputs in ({"prompt": "x"}, {"task_action": "query", "task_id": TASK_ID}):
            result = tool.execute(inputs)
            assert result.success is False
            assert "DASHSCOPE_CNY_PER_USD" in result.error
            plan = tool.dry_run(inputs)
            assert plan["valid"] is False
            assert "DASHSCOPE_CNY_PER_USD" in plan["error"]

    def test_usd_override_does_not_need_the_exchange_rate(
        self, monkeypatch, configured
    ):
        monkeypatch.setenv("DASHSCOPE_CNY_PER_USD", "abc")
        _Http(monkeypatch)
        result = HappyWanDashscopeVideo().execute(
            {"task_action": "create", "prompt": "x", "price_per_second_usd": 0.1}
        )
        assert result.success, result.error
        assert result.cost_usd == pytest.approx(0.5)


class TestEstimate:
    def test_text_to_video_bills_output_seconds_only(self):
        quote = pricing.quote(
            {"prompt": "x", "model_variant": "prime", "resolution": "1080p",
             "duration": 10},
            BEIJING,
        )
        assert quote.status == "official_cny_rate_upper_bound"
        assert quote.cost_cny == pytest.approx(18.0)
        assert quote.cost_usd == pytest.approx(2.5)
        assert quote.pricing["input_seconds"] == 0.0
        assert quote.pricing["input_cost_cny"] == 0.0
        assert quote.pricing["output_seconds"] == 10.0

    @pytest.mark.parametrize(
        ("resolution", "expected_cny"),
        [("480p", 1.5), ("720p", 3.0), ("1080p", 6.0), (None, 3.0)],
    )
    def test_standard_tiers(self, resolution, expected_cny):
        inputs = {"prompt": "x", "duration": 5, "resolution": resolution}
        assert pricing.quote(inputs, BEIJING).cost_cny == pytest.approx(expected_cny)

    def test_input_video_uses_the_input_rate(self):
        declared = {
            **VIDEO_REF,
            "model_variant": "prime",
            "duration": 5,
            "reference_video_durations": [10],
        }
        quote = pricing.quote(declared, BEIJING)
        # 10 s input x 0.54 + 5 s output x 0.9
        assert quote.pricing["input_cost_cny"] == pytest.approx(5.4)
        assert quote.pricing["output_cost_cny"] == pytest.approx(4.5)
        assert quote.cost_cny == pytest.approx(9.9)
        assert quote.cost_usd == pytest.approx(1.375)

    def test_undeclared_input_and_smart_duration_use_45_second_bounds(self):
        quote = pricing.quote({**VIDEO_REF, "duration": -1}, BEIJING)
        assert quote.pricing["input_seconds"] == 45.0
        assert quote.pricing["output_seconds"] == 45.0
        assert quote.cost_cny == pytest.approx(54.0)

    def test_usd_override_wins_over_the_tariff(self):
        quote = pricing.quote(
            {"prompt": "x", "duration": 10, "price_per_second_usd": 0.2}, BEIJING
        )
        assert quote.status == "caller_rate_upper_bound"
        assert quote.cost_usd == pytest.approx(2.0)
        assert quote.cost_cny is None

    @pytest.mark.parametrize(
        ("inputs", "env", "fragment"),
        [
            ({"prompt": "x"}, {"DASHSCOPE_REGION": "ap-southeast-1"}, "ap-southeast-1"),
            ({"prompt": "x"}, {}, "DASHSCOPE_REGION"),
            ({"prompt": "x", "model_variant": "prime-us"}, BEIJING, "happywan-prime-us"),
        ],
    )
    def test_unpublished_combinations_require_a_quote(self, inputs, env, fragment):
        quote = pricing.quote(inputs, env)
        assert quote.status == "quote_required"
        assert quote.cost_usd is None and quote.cost_cny is None
        assert fragment in quote.reason
        with pytest.raises(PriceQuoteRequired):
            pricing.estimate_cost_usd(inputs, env)

    def test_tool_estimate_cost_returns_usd(self, configured):
        tool = HappyWanDashscopeVideo()
        assert tool.estimate_cost({"prompt": "x", "duration": 12}) == pytest.approx(1.0)

    def test_dry_run_exposes_cny_and_usd_without_http(self, configured, no_http):
        plan = HappyWanDashscopeVideo().dry_run(
            {"prompt": "x", "model_variant": "prime", "duration": 8}
        )
        assert plan["valid"] is True
        assert plan["paid_submission"] is False
        assert plan["estimated_cost_cny"] == pytest.approx(7.2)
        assert plan["estimated_cost_usd"] == pytest.approx(1.0)
        assert plan["cost_status"] == "official_cny_rate_upper_bound"
        assert plan["quote_reason"] is None
        assert plan["pricing"]["output_cny_per_second"] == 0.9
        assert plan["pricing"]["verified_on"] == "2026-12-15"


class TestActualCost:
    def test_split_seconds_at_the_reported_tier(self):
        usage = {
            "duration": 15.0,
            "input_video_duration": 10.0,
            "output_video_duration": 5.0,
            "SR": 1080,
        }
        cost = pricing.cost_from_usage(usage, None, model="happywan-prime", env=BEIJING)
        assert cost.status == "official_cny_rate_x_usage_seconds"
        # 10 x 1.08 + 5 x 1.8
        assert cost.cost_cny == pytest.approx(19.8)
        assert cost.cost_usd == pytest.approx(2.75)
        assert cost.pricing["resolution"] == "1080P"
        assert cost.pricing["input_seconds"] == 10.0
        assert cost.pricing["output_seconds"] == 5.0

    @pytest.mark.parametrize("sr", [720, 720.0, "720", "720P", "720p"])
    def test_sr_formats(self, sr):
        usage = {"input_video_duration": 0, "output_video_duration": 5, "SR": sr}
        cost = pricing.cost_from_usage(usage, None, model="happywan", env=BEIJING)
        assert cost.cost_cny == pytest.approx(3.0)

    def test_usage_tier_wins_over_the_requested_resolution(
        self, monkeypatch, configured, tmp_path
    ):
        usage = {"input_video_duration": 0, "output_video_duration": 5, "SR": 480}
        _Http(
            monkeypatch,
            gets=[
                _FakeResponse(_task("happywan", usage)),
                _FakeResponse(chunks=(b"v",)),
            ],
        )
        result = HappyWanDashscopeVideo().execute(
            {
                "prompt": "x",
                "resolution": "1080p",
                "output_path": str(tmp_path / "c.mp4"),
                "poll_interval_seconds": 0,
            }
        )
        assert result.success, result.error
        assert result.data["cost_cny"] == pytest.approx(1.5)
        assert result.data["pricing"]["resolution"] == "480P"

    @pytest.mark.parametrize(
        "usage",
        [
            {},
            {"duration": 5.0, "output_video_duration": 5.0, "input_video_duration": 0},
            {"SR": 1440, "output_video_duration": 5.0, "input_video_duration": 0},
            {"SR": True, "output_video_duration": 5.0, "input_video_duration": 0},
            {"SR": 720.5, "output_video_duration": 5.0, "input_video_duration": 0},
            {"SR": 720},
            {"SR": 720, "output_video_duration": 5.0},
            {"SR": 720, "input_video_duration": 3.0},
            {"SR": 720, "duration": 8.0},
            {"SR": 720, "duration": 3.0, "output_video_duration": 5.0},
            {"SR": 720, "output_video_duration": -1, "input_video_duration": 0},
            {"SR": 720, "output_video_duration": "5", "input_video_duration": 0},
            {"SR": 720, "output_video_duration": float("nan"),
             "input_video_duration": 0},
        ],
    )
    def test_missing_or_malformed_usage_is_never_guessed(self, usage):
        cost = pricing.cost_from_usage(usage, None, model="happywan-prime", env=BEIJING)
        assert cost.cost_usd is None and cost.cost_cny is None
        assert cost.status == "official_cny_rate_but_usage_missing"
        assert cost.pricing is None

    def test_missing_side_follows_from_the_documented_total(self):
        cost = pricing.cost_from_usage(
            {"SR": 720, "duration": 15.0, "output_video_duration": 5.0},
            None,
            model="happywan-prime",
            env=BEIJING,
        )
        # 10 x 0.54 + 5 x 0.9
        assert cost.cost_cny == pytest.approx(9.9)
        cost = pricing.cost_from_usage(
            {"SR": 720, "duration": 15.0, "input_video_duration": 10.0},
            None,
            model="happywan-prime",
            env=BEIJING,
        )
        assert cost.cost_cny == pytest.approx(9.9)

    def test_known_request_without_video_input_bills_output_only(self):
        usage = {"SR": 720, "output_video_duration": 5.0}
        cost = pricing.cost_from_usage(
            usage, None, model="happywan-prime", has_video_input=False, env=BEIJING
        )
        assert cost.cost_cny == pytest.approx(4.5)
        assert cost.pricing["input_seconds"] == 0.0

    def test_equal_rates_need_only_the_total(self):
        cost = pricing.cost_from_usage(
            {"SR": 720, "duration": 8.0}, None, model="happywan", env=BEIJING
        )
        assert cost.cost_cny == pytest.approx(4.8)

    @pytest.mark.parametrize(
        ("model", "env"),
        [
            ("happywan-prime-us", BEIJING),
            (None, BEIJING),
            ("happywan", {"DASHSCOPE_REGION": "us-east-1"}),
            ("happywan", {}),
        ],
    )
    def test_unpublished_model_or_region_stays_unquoted(self, model, env):
        usage = {"SR": 720, "output_video_duration": 5.0, "input_video_duration": 0}
        cost = pricing.cost_from_usage(usage, None, model=model, env=env)
        assert (cost.cost_usd, cost.cost_cny, cost.status) == (None, None, "unquoted")

    def test_caller_rate_still_uses_total_duration(self):
        cost = pricing.cost_from_usage(
            {"duration": 12.5}, 0.1, model="happywan", env=BEIJING
        )
        assert cost.cost_usd == pytest.approx(1.25)
        assert cost.cost_cny is None
        assert cost.status == "caller_rate_x_usage_duration"
        missing = pricing.cost_from_usage({}, 0.1, model="happywan", env=BEIJING)
        assert (missing.cost_usd, missing.status) == (
            None,
            "caller_rate_but_usage_missing",
        )


class TestQueryRecovery:
    USAGE = {
        "duration": 15.0,
        "input_video_duration": 10.0,
        "output_video_duration": 5.0,
        "SR": 720,
    }

    def _query(self, monkeypatch, task: dict, **inputs: object):
        _Http(monkeypatch, gets=[_FakeResponse(task)])
        return HappyWanDashscopeVideo().execute(
            {"task_action": "query", "task_id": TASK_ID, **inputs}
        )

    def test_model_from_the_task_prices_a_recovered_task(self, monkeypatch, configured):
        result = self._query(monkeypatch, _task("happywan-prime", self.USAGE))
        assert result.success, result.error
        assert result.data["cost_cny"] == pytest.approx(9.9)
        assert result.cost_usd == pytest.approx(1.375)
        assert result.data["cost_status"] == "official_cny_rate_x_usage_seconds"
        assert result.data["usage"]["SR"] == 720

    def test_caller_named_model_prices_a_response_without_model(
        self, monkeypatch, configured
    ):
        result = self._query(
            monkeypatch, _task(None, self.USAGE), model_variant="prime"
        )
        assert result.success, result.error
        assert result.data["cost_cny"] == pytest.approx(9.9)

    def test_unknown_model_is_not_defaulted(self, monkeypatch, configured):
        result = self._query(monkeypatch, _task(None, self.USAGE))
        assert result.success, result.error
        assert result.cost_usd is None
        assert result.data["cost_cny"] is None
        assert result.data["cost_status"] == "unquoted"

    def test_recovered_prime_task_without_split_is_not_guessed(
        self, monkeypatch, configured
    ):
        usage = {"SR": 720, "output_video_duration": 5.0}
        result = self._query(monkeypatch, _task("happywan-prime", usage))
        assert result.success, result.error
        assert result.cost_usd is None
        assert result.data["cost_status"] == "official_cny_rate_but_usage_missing"

    def test_usd_override_applies_on_query(self, monkeypatch, configured):
        result = self._query(
            monkeypatch,
            _task("happywan-prime", self.USAGE),
            price_per_second_usd=0.1,
        )
        assert result.cost_usd == pytest.approx(1.5)
        assert result.data["cost_status"] == "caller_rate_x_usage_duration"

    def test_bad_model_on_query_fails_before_http(self, configured, no_http):
        result = HappyWanDashscopeVideo().execute(
            {"task_action": "query", "task_id": TASK_ID, "model": "nope"}
        )
        assert result.success is False and "model" in result.error
