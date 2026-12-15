"""Cost handling for HappyWan - published tariff or caller rate, never a guess.

Alibaba's Model Studio pricing page (verified 2026-12-15,
https://help.aliyun.com/zh/model-studio/model-pricing) lists HappyWan in the
Beijing region in CNY per second, tiered by OUTPUT resolution, with separate
rates for input (reference) video seconds and output video seconds:

=================  =======================  =======================
model              input  480P/720P/1080P   output 480P/720P/1080P
=================  =======================  =======================
happywan           0.30 / 0.60 / 1.20       0.30 / 0.60 / 1.20
happywan-prime     0.27 / 0.54 / 1.08       0.45 / 0.90 / 1.80
=================  =======================  =======================

A request without video input is billed for output seconds only. Audio on/off
costs the same.

Rules this module enforces:

* The table applies only to ``cn-beijing`` and the two models above. Any other
  region or model stays unquoted - no rate is borrowed from a neighbour.
* ``price_per_second_usd`` (the caller's own USD rate) still overrides the
  table: cost is then ``rate x usage.duration`` exactly as before.
* CNY is the source currency. USD is derived with ``DASHSCOPE_CNY_PER_USD``
  (default 7.2), a planning rate rather than a billing rate.
* Actual cost needs the API-reported ``usage.SR`` tier and the input/output
  second split. When they are missing, cost is reported as unknown.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from tools._dashscope_happywan.endpoint import REGION_ENV
from tools._dashscope_happywan.request import (
    DEFAULT_DURATION,
    MAX_DURATION,
    RESOLUTIONS,
    SMART_DURATION,
    collect_references,
    parse_duration,
    reference_video_seconds,
    resolve_model,
    resolve_operation,
    resolve_resolution,
)
from tools.provider_pricing import PriceQuoteRequired

RATE_FIELD = "price_per_second_usd"
FX_ENV = "DASHSCOPE_CNY_PER_USD"
DEFAULT_CNY_PER_USD = 7.2
PRICING_REGION = "cn-beijing"
PRICING_SOURCE = "https://help.aliyun.com/zh/model-studio/model-pricing"
PRICING_VERIFIED_ON = "2026-12-15"

STATUS_UNQUOTED = "unquoted"
STATUS_QUOTE_REQUIRED = "quote_required"
STATUS_CALLER_UPPER_BOUND = "caller_rate_upper_bound"
STATUS_OFFICIAL_UPPER_BOUND = "official_cny_rate_upper_bound"
STATUS_FROM_USAGE = "caller_rate_x_usage_duration"
STATUS_MISSING_USAGE = "caller_rate_but_usage_missing"
STATUS_OFFICIAL_FROM_USAGE = "official_cny_rate_x_usage_seconds"
STATUS_OFFICIAL_MISSING_USAGE = "official_cny_rate_but_usage_missing"

_COST_DIGITS = 6
_FX_ERROR = f"{FX_ENV} must be a finite number greater than 0"


@dataclass(frozen=True)
class Rate:
    """CNY per second for one model at one output-resolution tier."""

    input_cny: float
    output_cny: float


# model -> output resolution tier -> rate. cn-beijing only.
OFFICIAL_CNY_PER_SECOND: Mapping[str, Mapping[str, Rate]] = {
    "happywan": {
        "480P": Rate(0.3, 0.3),
        "720P": Rate(0.6, 0.6),
        "1080P": Rate(1.2, 1.2),
    },
    "happywan-prime": {
        "480P": Rate(0.27, 0.45),
        "720P": Rate(0.54, 0.9),
        "1080P": Rate(1.08, 1.8),
    },
}


@dataclass(frozen=True)
class BillableSeconds:
    """Billable seconds split the way the tariff is split."""

    input_seconds: float
    output_seconds: float

    @property
    def total(self) -> float:
        return self.input_seconds + self.output_seconds


@dataclass(frozen=True)
class Quote:
    """A pre-submit upper-bound estimate, or the reason there is none."""

    cost_usd: float | None
    cost_cny: float | None
    status: str
    reason: str | None = None
    pricing: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ActualCost:
    """Cost derived from API-reported usage, with an explicit status."""

    cost_usd: float | None
    cost_cny: float | None
    status: str
    pricing: Mapping[str, Any] | None = None


def caller_rate(inputs: Mapping[str, Any]) -> float | None:
    """The caller-supplied USD-per-second rate, validated; None when absent."""
    raw = inputs.get(RATE_FIELD)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{RATE_FIELD} must be a finite number greater than 0")
    rate = float(raw)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"{RATE_FIELD} must be a finite number greater than 0")
    return rate


def cny_per_usd(env: Mapping[str, str] | None = None) -> float:
    """The configured CNY-per-USD planning rate (default 7.2), validated."""
    source = os.environ if env is None else env
    raw = source.get(FX_ENV)
    if raw is None or not str(raw).strip():
        return DEFAULT_CNY_PER_USD
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(_FX_ERROR) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(_FX_ERROR)
    return value


def configured_region(env: Mapping[str, str] | None = None) -> str | None:
    source = os.environ if env is None else env
    return source.get(REGION_ENV) or None


def official_rate(
    model: str | None, resolution: str | None, region: str | None
) -> Rate | None:
    """The published rate, or None when this combination is not published."""
    if region != PRICING_REGION or model is None or resolution is None:
        return None
    return OFFICIAL_CNY_PER_SECOND.get(model, {}).get(resolution)


def published_tariff() -> dict[str, Any]:
    """The built-in table in a JSON-friendly shape, for ``get_info``."""
    return {
        "region": PRICING_REGION,
        "currency": "CNY",
        "unit": "per second, tiered by output resolution",
        "source": PRICING_SOURCE,
        "verified_on": PRICING_VERIFIED_ON,
        "rates": {
            model: {
                tier: {"input": rate.input_cny, "output": rate.output_cny}
                for tier, rate in tiers.items()
            }
            for model, tiers in OFFICIAL_CNY_PER_SECOND.items()
        },
    }


def billable_seconds_upper_bound(inputs: Mapping[str, Any]) -> BillableSeconds:
    """Upper bound of billable seconds for a request, before submitting it."""
    operation = resolve_operation(inputs)
    smart_default = operation in {"video_edit", "video_extend"}
    duration = parse_duration(
        inputs.get("duration"),
        default=SMART_DURATION if smart_default else DEFAULT_DURATION,
    )
    output_seconds = float(MAX_DURATION if duration == SMART_DURATION else duration)
    if operation in {"text_to_video", "image_to_video"}:
        return BillableSeconds(0.0, output_seconds)
    video_count = len(collect_references(inputs, "video"))
    if not video_count:
        return BillableSeconds(0.0, output_seconds)
    declared = reference_video_seconds(inputs, video_count)
    # Undeclared reference length: assume the documented 45-second maximum.
    input_seconds = float(MAX_DURATION if declared is None else declared)
    return BillableSeconds(input_seconds, output_seconds)


def quote(inputs: Mapping[str, Any], env: Mapping[str, str] | None = None) -> Quote:
    """Pre-submit upper bound: caller rate first, then the published tariff."""
    seconds = billable_seconds_upper_bound(inputs)
    rate_usd = caller_rate(inputs)
    if rate_usd is not None:
        return Quote(
            cost_usd=round(rate_usd * seconds.total, _COST_DIGITS),
            cost_cny=None,
            status=STATUS_CALLER_UPPER_BOUND,
            pricing={
                "basis": "caller_rate",
                "usd_per_second": rate_usd,
                "billable_seconds_upper_bound": seconds.total,
            },
        )
    model = resolve_model(inputs)
    resolution = resolve_resolution(inputs)
    region = configured_region(env)
    rate = official_rate(model, resolution, region)
    if rate is None:
        return Quote(
            cost_usd=None,
            cost_cny=None,
            status=STATUS_QUOTE_REQUIRED,
            reason=_quote_required_reason(model, region),
        )
    return _priced(
        Quote, STATUS_OFFICIAL_UPPER_BOUND, rate, seconds, model, resolution, env
    )


def estimate_cost_usd(
    inputs: Mapping[str, Any], env: Mapping[str, str] | None = None
) -> float:
    """Pre-submit upper-bound estimate in USD. Raises when nothing is quoted."""
    result = quote(inputs, env)
    if result.cost_usd is None:
        raise PriceQuoteRequired(result.reason or "no price is available")
    return result.cost_usd


def cost_from_usage(
    usage: object,
    rate: float | None,
    *,
    model: str | None = None,
    has_video_input: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> ActualCost:
    """Actual cost from the API-reported usage. Missing data is never guessed.

    ``has_video_input`` is what the adapter knows about the request itself:
    False when it built a request without reference video, None when unknown
    (a recovered task queried by ID).
    """
    report = usage if isinstance(usage, Mapping) else {}
    if rate is not None:
        total = _seconds(report.get("duration"))
        if total is None:
            return ActualCost(None, None, STATUS_MISSING_USAGE)
        return ActualCost(round(rate * total, _COST_DIGITS), None, STATUS_FROM_USAGE)

    resolution = _resolution_tier(report.get("SR"))
    region = configured_region(env)
    if model not in OFFICIAL_CNY_PER_SECOND or region != PRICING_REGION:
        return ActualCost(None, None, STATUS_UNQUOTED)
    official = official_rate(model, resolution, region)
    if official is None:  # usage.SR missing or not a published tier
        return ActualCost(None, None, STATUS_OFFICIAL_MISSING_USAGE)
    seconds = _usage_split(report, official, has_video_input)
    if seconds is None:
        return ActualCost(None, None, STATUS_OFFICIAL_MISSING_USAGE)
    return _priced(
        ActualCost, STATUS_OFFICIAL_FROM_USAGE, official, seconds, model, resolution, env
    )


def _priced(
    kind: type,
    status: str,
    rate: Rate,
    seconds: BillableSeconds,
    model: str,
    resolution: str,
    env: Mapping[str, str] | None,
) -> Any:
    fx = cny_per_usd(env)
    input_cny = round(rate.input_cny * seconds.input_seconds, _COST_DIGITS)
    output_cny = round(rate.output_cny * seconds.output_seconds, _COST_DIGITS)
    cost_cny = round(input_cny + output_cny, _COST_DIGITS)
    return kind(
        cost_usd=round(cost_cny / fx, _COST_DIGITS),
        cost_cny=cost_cny,
        status=status,
        pricing={
            "basis": "official_tariff",
            "region": PRICING_REGION,
            "model": model,
            "resolution": resolution,
            "input_cny_per_second": rate.input_cny,
            "output_cny_per_second": rate.output_cny,
            "input_seconds": seconds.input_seconds,
            "output_seconds": seconds.output_seconds,
            "input_cost_cny": input_cny,
            "output_cost_cny": output_cny,
            "cny_per_usd": fx,
            "source": PRICING_SOURCE,
            "verified_on": PRICING_VERIFIED_ON,
        },
    )


def _quote_required_reason(model: str, region: str | None) -> str:
    if region != PRICING_REGION:
        where = f"region {region}" if region else f"an unset {REGION_ENV}"
        cause = f"The built-in HappyWan tariff covers only {PRICING_REGION}, not {where}."
    else:
        cause = f"No published {PRICING_REGION} price is built in for model {model}."
    return (
        f"{cause} Read the current per-second rate for your model, region and "
        f"resolution from the Model Studio console and pass it as {RATE_FIELD}."
    )


def _seconds(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def _resolution_tier(value: object) -> str | None:
    """Map ``usage.SR`` (720, "720", "720P") to a tariff tier, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, float):
        if not value.is_integer():
            return None
        value = int(value)
    if isinstance(value, int):
        tier = f"{value}P"
    elif isinstance(value, str):
        text = value.strip().upper()
        tier = text if text.endswith("P") else f"{text}P"
    else:
        return None
    return tier if tier in RESOLUTIONS else None


def _usage_split(
    report: Mapping[str, Any], rate: Rate, has_video_input: bool | None
) -> BillableSeconds | None:
    """Input/output seconds proven by the usage report, else None."""
    total = _seconds(report.get("duration"))
    output_seconds = _seconds(report.get("output_video_duration"))
    input_seconds = _seconds(report.get("input_video_duration"))
    if input_seconds is None and has_video_input is False:
        input_seconds = 0.0
    # usage.duration is documented as input + output seconds, so one missing
    # side follows exactly from the other two.
    if input_seconds is None and total is not None and output_seconds is not None:
        input_seconds = _difference(total, output_seconds)
    if output_seconds is None and total is not None and input_seconds is not None:
        output_seconds = _difference(total, input_seconds)
    if input_seconds is not None and output_seconds is not None:
        return BillableSeconds(input_seconds, output_seconds)
    if total is not None and rate.input_cny == rate.output_cny:
        # Same rate on both sides: the split cannot change the amount.
        return BillableSeconds(0.0, total)
    return None


def _difference(total: float, part: float) -> float | None:
    rest = round(total - part, _COST_DIGITS)
    return rest if rest >= 0 else None
