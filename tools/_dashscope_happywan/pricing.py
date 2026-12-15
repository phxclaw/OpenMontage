"""Cost handling for HappyWan - evidence only, never a guessed tariff.

The official API reference (verified 2026-12-15) publishes NO unit price. It
only establishes what is billed:

* ``usage.duration`` is the total video seconds: output seconds, plus input
  reference-video seconds when a reference video is supplied;
* audio on/off costs the same.

So this adapter reports cost as unknown ("unquoted") unless the caller passes
``price_per_second_usd`` - their own rate, read from their Model Studio
console/bill for the chosen model, region and resolution. With that rate, cost
is ``rate x usage.duration`` as reported by the API.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from tools._dashscope_happywan.request import (
    MAX_DURATION,
    SMART_DURATION,
    DEFAULT_DURATION,
    collect_references,
    parse_duration,
    reference_video_seconds,
    resolve_operation,
)
from tools.provider_pricing import PriceQuoteRequired

RATE_FIELD = "price_per_second_usd"
STATUS_UNQUOTED = "unquoted"
STATUS_FROM_USAGE = "caller_rate_x_usage_duration"
STATUS_MISSING_USAGE = "caller_rate_but_usage_missing"

QUOTE_REQUIRED_MESSAGE = (
    "Alibaba's HappyWan API reference publishes no unit price. Read the "
    "current per-second rate for your model, region and resolution from the "
    f"Model Studio console and pass it as {RATE_FIELD}."
)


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


def billable_seconds_upper_bound(inputs: Mapping[str, Any]) -> float:
    """Upper bound of billable seconds for a request, before submitting it."""
    operation = resolve_operation(inputs)
    smart_default = operation in {"video_edit", "video_extend"}
    duration = parse_duration(
        inputs.get("duration"),
        default=SMART_DURATION if smart_default else DEFAULT_DURATION,
    )
    output_seconds = MAX_DURATION if duration == SMART_DURATION else duration
    if operation in {"text_to_video", "image_to_video"}:
        return float(output_seconds)
    video_count = len(collect_references(inputs, "video"))
    if not video_count:
        return float(output_seconds)
    declared = reference_video_seconds(inputs, video_count)
    # Undeclared reference length: assume the documented 45-second maximum.
    return float(output_seconds) + (MAX_DURATION if declared is None else declared)


def estimate_cost_usd(inputs: Mapping[str, Any]) -> float:
    """Pre-submit upper-bound estimate. Raises when no rate was supplied."""
    rate = caller_rate(inputs)
    if rate is None:
        raise PriceQuoteRequired(QUOTE_REQUIRED_MESSAGE)
    return round(rate * billable_seconds_upper_bound(inputs), 6)


def cost_from_usage(
    usage: object, rate: float | None
) -> tuple[float | None, str]:
    """Actual cost from the API-reported usage, with an explicit status."""
    if rate is None:
        return None, STATUS_UNQUOTED
    seconds = usage.get("duration") if isinstance(usage, dict) else None
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(float(seconds))
        or seconds < 0
    ):
        return None, STATUS_MISSING_USAGE
    return round(rate * float(seconds), 6), STATUS_FROM_USAGE
