"""Alibaba HappyWan (standard and Prime) on the official Model Studio API.

Direct adapter for Alibaba Cloud Model Studio (Bailian / 百炼), independent of
``happywan_fal_video``. The API is asynchronous: create a task, poll it, then
download the 24-hour result URL immediately.

HappyWan is served only from the workspace-dedicated domain
``{WorkspaceId}.{region}.maas.aliyuncs.com`` - not ``dashscope.aliyuncs.com`` -
so this tool needs a workspace ID and region in addition to the API key.

Contract verified 2026-12-15:
https://help.aliyun.com/zh/model-studio/happywan-video-generation-api-reference
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tools._dashscope_happywan import client, pricing
from tools._dashscope_happywan.endpoint import (
    API_KEY_ENV,
    DOMAIN_SUFFIX,
    REGION_ENV,
    REGIONS,
    WORKSPACE_ENV,
    WORKSPACE_PLACEHOLDER,
    ConfigError,
    Endpoint,
    resolve_api_key,
    resolve_endpoint,
    validate_task_id,
)
from tools._dashscope_happywan.input_schema import INPUT_SCHEMA
from tools._dashscope_happywan.media import inline_bytes
from tools._dashscope_happywan.request import (
    MODEL_IDS,
    OUTPUT_FORMATS,
    BuiltRequest,
    build_request,
    resolve_model,
)
from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)

_ACTIONS = ("generate", "create", "query")
_DEFAULT_POLL_INTERVAL = 15.0  # the reference suggests ~15 s between queries
_MAX_POLL_INTERVAL = 60.0
_DEFAULT_TIMEOUT = 1800.0
# usage fields documented in the API reference; nothing else is passed on.
_USAGE_FIELDS = (
    "video_count",
    "duration",
    "input_video_duration",
    "output_video_duration",
    "fps",
    "SR",
    "ratio",
)
_ESTIMATE_NOTE = (
    "Upper bound before submission. Actual cost is computed from the task's "
    "usage: usage.SR picks the tier, input and output seconds are priced "
    "separately."
)
_QUERY_COST_NOTE = (
    "Cost is computed from the task's usage. If the query response carries no "
    "model, repeat model or model_variant so the published tariff can apply; "
    "otherwise cost stays unquoted."
)
_RECOVERY_NOTE = (
    "Do not resubmit: call task_action=query with this task_id (valid 24 h) "
    "to resume and download."
)


class HappyWanDashscopeVideo(BaseTool):
    """Generate HappyWan video through Alibaba Model Studio's official API."""

    name = "happywan_dashscope_video"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "video_generation"
    provider = "dashscope"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.ASYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API

    dependencies = [
        f"env:{API_KEY_ENV}",
        f"env:{WORKSPACE_ENV}",
        f"env:{REGION_ENV}",
    ]
    install_instructions = (
        f"Set {API_KEY_ENV} (Model Studio API key, without 'Bearer'), "
        f"{WORKSPACE_ENV} (the bare workspace ID) and {REGION_ENV} "
        f"(one of: {', '.join(REGIONS)}). The model, endpoint and key must "
        "all belong to that region. HappyWan is only served from the "
        f"workspace domain {WORKSPACE_PLACEHOLDER}.{{region}}.{DOMAIN_SUFFIX}."
    )
    agent_skills = ["dashscope", "ai-video-gen"]

    capabilities = [
        "text_to_video",
        "image_to_video",
        "reference_to_video",
        "video_edit",
        "video_extend",
        "task_create",
        "task_query",
    ]
    # The scoring engine's generic control flags ("reference_image",
    # "aspect_ratio") are deliberately not claimed: happywan_fal_video does
    # not claim them either, so adding this adapter cannot reorder the
    # selector's automatic ranking.
    supports = {
        "text_to_video": True,
        "image_to_video": True,
        "reference_to_video": True,
        "video_edit": True,
        "video_extend": True,
        "first_frame": True,
        "last_frame": True,
        "multiple_reference_images": True,
        "reference_video": True,
        "reference_audio": True,
        "native_audio": True,
        "local_image_data_uri": True,
        "local_audio_data_uri": True,
        "local_video": False,
        "oss_temporary_url": True,
        "return_last_frame": True,
    }
    best_for = [
        "HappyWan / HappyWan Prime straight from Alibaba Model Studio, no gateway",
        "clips of 2-45 seconds with native audio and first/last-frame control",
        "multimodal references: up to 50 images, 10 videos and 10 audio clips",
    ]
    not_good_for = [
        "offline generation",
        "local reference video (needs a public or oss:// URL)",
        "budgeting outside cn-beijing without a console-verified per-second rate",
    ]
    fallback_tools = ["happywan_fal_video"]

    input_schema = INPUT_SCHEMA

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=2048, network_required=True
    )
    # A create is never auto-retried: a blind retry can bill a duplicate task.
    retry_policy = RetryPolicy(max_retries=0)
    idempotency_key_fields = [
        "prompt",
        "operation",
        "model",
        "model_variant",
        "duration",
        "aspect_ratio",
        "resolution",
        "audio",
        "generate_audio",
        "watermark",
        "reference_image_url",
        "reference_image_path",
        "end_image_url",
        "end_image_path",
        "reference_image_urls",
        "reference_image_paths",
        "reference_video_urls",
        "reference_audio_urls",
        "reference_audio_paths",
    ]
    side_effects = [
        "submits a paid task to the Alibaba Model Studio API",
        "writes the completed video (and optional last frame) next to output_path",
    ]
    user_visible_verification = [
        "Watch the downloaded clip for motion, continuity and synchronized audio",
        "Confirm the local file exists before the 24-hour result URL expires",
    ]

    # ---- status / info / cost ----

    def get_status(self) -> ToolStatus:
        try:
            resolve_endpoint()
            resolve_api_key()
        except ConfigError:
            return ToolStatus.UNAVAILABLE
        return ToolStatus.AVAILABLE

    def get_info(self) -> dict[str, Any]:
        return {
            **super().get_info(),
            "official_models": list(MODEL_IDS),
            "supported_regions": list(REGIONS),
            "endpoint_template": (
                f"https://{WORKSPACE_PLACEHOLDER}.{{region}}.{DOMAIN_SUFFIX}"
            ),
            "pricing_status": "official_cny_tariff_cn_beijing_only",
            "pricing": pricing.published_tariff(),
            "pricing_fx_env": pricing.FX_ENV,
            "pricing_override_field": pricing.RATE_FIELD,
            "verified_on": "2026-12-15",
        }

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        """USD upper bound: caller rate, else the cn-beijing CNY tariff.

        Raises ``PriceQuoteRequired`` when neither applies.
        """
        return pricing.estimate_cost_usd(inputs)

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        # The reference only says "several minutes"; this is a planning hint.
        return 300.0

    def dry_run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Validate configuration and inputs locally. Never sends a request."""
        action = inputs.get("task_action", "generate")
        plan: dict[str, Any] = {
            "tool": self.name,
            "task_action": action,
            "status": self.get_status().value,
            "would_execute": False,
            "paid_submission": False,
        }
        endpoint: Endpoint | None = None
        try:
            if action not in _ACTIONS:
                raise ValueError(f"task_action must be one of: {', '.join(_ACTIONS)}")
            endpoint = resolve_endpoint()
            resolve_api_key()
            base = endpoint.masked_base_url
            plan["api_contract"] = {
                "create": f"POST {base}{_path(endpoint.create_url, endpoint)}",
                "query": f"GET {base}/api/v1/tasks/{{task_id}}",
            }
            self._poll_settings(inputs)
            if action == "query":
                validate_task_id(inputs.get("task_id"))
                self._query_model(inputs)
                if pricing.caller_rate(inputs) is None:
                    pricing.cny_per_usd()
                plan["cost_note"] = _QUERY_COST_NOTE
            else:
                built = build_request(inputs)
                self._output_path(inputs, built)
                plan = {**plan, **self._describe(built), **self._quote(inputs)}
            plan["valid"] = True
        except (TypeError, ValueError, OSError) as exc:
            plan["valid"] = False
            plan["error"] = client.redact_for(endpoint, None, exc)
        return plan

    # ---- execution ----

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        """Create, query, or create-and-finish a HappyWan task."""
        started = time.time()
        action = inputs.get("task_action", "generate")
        endpoint: Endpoint | None = None
        api_key: str | None = None
        built: BuiltRequest | None = None
        try:
            # Everything local and free happens before any paid request.
            if action not in _ACTIONS:
                raise ValueError(f"task_action must be one of: {', '.join(_ACTIONS)}")
            rate = pricing.caller_rate(inputs)
            if rate is None:
                # A bad FX setting must fail here, not after a paid task.
                pricing.cny_per_usd()
            interval, timeout = self._poll_settings(inputs)
            if action == "query":
                task_id = validate_task_id(inputs.get("task_id"))
                output_path = self._query_output_path(inputs)
                self._query_model(inputs)
            else:
                built = build_request(inputs)
                output_path = self._output_path(inputs, built)
                pricing.quote(inputs)
            endpoint = resolve_endpoint()
            api_key = resolve_api_key()
        except (TypeError, ValueError, OSError) as exc:
            return ToolResult(
                success=False, error=client.redact_for(endpoint, api_key, exc)
            )

        known: dict[str, Any] = {}

        def scrub(text: object) -> str:
            return client.redact_for(endpoint, api_key, text)

        try:
            if built is None:
                known = {"task_id": task_id}
                task = client.query_task(endpoint, api_key, task_id)
            else:
                body = client.submit_task(
                    endpoint, api_key, built.payload, uses_oss_url=built.uses_oss_url
                )
                task_id = body["output"]["task_id"]
                known = {"task_id": task_id}
                if action == "create":
                    return self._created(body, built, inputs)
                task = client.poll_task(
                    endpoint,
                    api_key,
                    task_id,
                    interval_seconds=interval,
                    timeout_seconds=timeout,
                )
            return self._finish(
                task, task_id, built, inputs, output_path, rate, started, scrub
            )
        except Exception as exc:  # transport, API, timeout, download, disk
            return self._failure(exc, endpoint, api_key, known, started)

    # ---- result builders ----

    def _created(
        self,
        body: dict[str, Any],
        built: BuiltRequest,
        inputs: dict[str, Any],
    ) -> ToolResult:
        quote = pricing.quote(inputs)
        return ToolResult(
            success=True,
            data={
                "provider": self.provider,
                "task_id": body["output"]["task_id"],
                "status": client.task_status(body) or "PENDING",
                "request_id": body.get("request_id"),
                "model": built.model,
                "operation": built.operation,
                "recovery_action": "query",
                # Upper bound only; the task's own usage gives the real cost.
                "cost_status": (
                    pricing.STATUS_UNQUOTED
                    if quote.cost_usd is None
                    else quote.status
                ),
                "estimated_cost_usd": quote.cost_usd,
                "estimated_cost_cny": quote.cost_cny,
                "pricing": _plain(quote.pricing),
            },
            cost_usd=quote.cost_usd,
            model=built.model,
        )

    def _finish(
        self,
        task: dict[str, Any],
        task_id: str,
        built: BuiltRequest | None,
        inputs: dict[str, Any],
        output_path: Path | None,
        rate: float | None,
        started: float,
        scrub: Callable[[object], str],
    ) -> ToolResult:
        status = client.task_status(task)
        output = task.get("output") if isinstance(task.get("output"), dict) else {}
        model = str(task.get("model") or (built.model if built else "") or "")
        base = {
            "provider": self.provider,
            "task_id": task_id,
            "status": status,
            "request_id": task.get("request_id"),
            "model": model or None,
        }
        elapsed = round(time.time() - started, 2)

        if status in client.IN_PROGRESS_STATUSES:
            return ToolResult(
                success=True,
                data={**base, "recovery_action": "query"},
                cost_usd=None,
                duration_seconds=elapsed,
                model=model or None,
            )
        if status != client.SUCCEEDED:
            detail = scrub(client.task_failure_detail(task))
            hint = (
                " (task IDs expire 24 h after creation)" if status == "UNKNOWN" else ""
            )
            return ToolResult(
                success=False,
                data=base,
                error=f"HappyWan task {status or 'state unknown'}{hint}"
                + (f": {detail}" if detail else ""),
                duration_seconds=elapsed,
                model=model or None,
            )

        raw_usage = task.get("usage") if isinstance(task.get("usage"), dict) else {}
        usage = {key: raw_usage[key] for key in _USAGE_FIELDS if key in raw_usage}
        cost = pricing.cost_from_usage(
            usage,
            rate,
            model=model or self._query_model(inputs),
            has_video_input=(
                None
                if built is None
                else bool(built.media_counts.get("reference_video"))
            ),
        )
        output_format = str(output.get("output_format") or "mp4").lower()
        downloading = output_path is not None
        data = {
            **base,
            "operation": built.operation if built else None,
            "prompt": inputs.get("prompt"),
            # The signed URL is a 24-hour bearer link. It is returned in full
            # only when nothing was downloaded and the caller still needs it.
            "video_url": _result_url(output.get("video_url"), keep=not downloading),
            "last_frame_url": _result_url(
                output.get("last_frame_url"), keep=not downloading
            ),
            "format": output_format,
            "usage": usage,
            "cost_status": cost.status,
            "cost_usd": cost.cost_usd,
            "cost_cny": cost.cost_cny,
            "pricing": _plain(cost.pricing),
        }
        artifacts: list[str] = []
        if output_path is not None:
            if output_path.suffix.lower() != f".{output_format}":
                raise ValueError(
                    f"output_path must end in .{output_format}: the task "
                    f"produced {output_format}"
                )
            client.download_file(output.get("video_url"), output_path)
            from tools.video._shared import probe_output

            data = {
                **data,
                "output": str(output_path),
                "output_path": str(output_path),
                **probe_output(output_path),
                **self._save_last_frame(
                    output.get("last_frame_url"), output_path, scrub
                ),
            }
            artifacts = [
                str(output_path),
                *([data["last_frame_path"]] if data.get("last_frame_path") else []),
            ]
        return ToolResult(
            success=True,
            data=data,
            artifacts=artifacts,
            cost_usd=cost.cost_usd,
            duration_seconds=round(time.time() - started, 2),
            model=model or None,
        )

    @staticmethod
    def _save_last_frame(
        url: object, output_path: Path, scrub: Callable[[object], str]
    ) -> dict[str, Any]:
        """Download the optional last frame; a failure never loses the video."""
        if not url:
            return {}
        target = output_path.with_name(f"{output_path.stem}_last_frame.jpg")
        try:
            client.download_file(url, target)
        except Exception as exc:
            return {"last_frame_warning": scrub(exc)}
        return {"last_frame_path": str(target)}

    def _failure(
        self,
        exc: Exception,
        endpoint: Endpoint,
        api_key: str,
        known: dict[str, Any],
        started: float,
    ) -> ToolResult:
        message = client.redact_for(endpoint, api_key, exc)
        if known:
            data = {**known, "recovery_action": "query"}
            message = f"{message}. {_RECOVERY_NOTE}"
        elif getattr(exc, "outcome_unknown", False):
            data = {"status": "submit_outcome_unknown"}
            message = (
                f"{message}. No usable task_id was returned, so a billable "
                "task may or may not exist; check the Model Studio console "
                "before retrying."
            )
        else:
            data = {"status": "not_submitted"}
        return ToolResult(
            success=False,
            data=data,
            error=f"HappyWan request failed: {message}",
            duration_seconds=round(time.time() - started, 2),
        )

    # ---- local helpers ----

    @staticmethod
    def _poll_settings(inputs: dict[str, Any]) -> tuple[float, float]:
        interval = inputs.get("poll_interval_seconds", _DEFAULT_POLL_INTERVAL)
        timeout = inputs.get("timeout_seconds", _DEFAULT_TIMEOUT)
        for name, value in (
            ("poll_interval_seconds", interval),
            ("timeout_seconds", timeout),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number")
        if not 0 <= interval <= _MAX_POLL_INTERVAL:
            raise ValueError(
                f"poll_interval_seconds must be between 0 and {_MAX_POLL_INTERVAL:g}"
            )
        if not timeout > 0:
            raise ValueError("timeout_seconds must be greater than 0")
        return float(interval), float(timeout)

    @staticmethod
    def _output_path(inputs: dict[str, Any], built: BuiltRequest) -> Path:
        output_format = built.payload["parameters"].get("output_format", "mp4")
        raw = inputs.get("output_path") or f"happywan_dashscope_output.{output_format}"
        path = Path(str(raw)).expanduser()
        if path.suffix.lower() != f".{output_format}":
            raise ValueError(
                f"output_path must end in .{output_format} to match output_format"
            )
        return path

    @staticmethod
    def _query_output_path(inputs: dict[str, Any]) -> Path | None:
        raw = inputs.get("output_path")
        if not raw:
            return None
        path = Path(str(raw)).expanduser()
        if path.suffix.lower().lstrip(".") not in OUTPUT_FORMATS:
            raise ValueError("output_path must end in .mp4 or .mov")
        return path

    @staticmethod
    def _query_model(inputs: dict[str, Any]) -> str | None:
        """The model a query caller named explicitly - never a default.

        A task query response may omit the model, and a recovered task has no
        local request to read it from; pricing it then needs the caller to
        repeat ``model`` or ``model_variant``.
        """
        if inputs.get("model") is None and inputs.get("model_variant") is None:
            return None
        return resolve_model(inputs)

    @staticmethod
    def _describe(built: BuiltRequest) -> dict[str, Any]:
        """Request summary for dry runs - never the inline media itself."""
        urls = [item["url"] for item in built.payload["input"].get("media", [])]
        return {
            "model": built.model,
            "operation": built.operation,
            "parameters": dict(built.payload["parameters"]),
            "media_counts": dict(built.media_counts),
            "inline_media_bytes": inline_bytes(urls),
            "uses_oss_url": built.uses_oss_url,
        }

    @staticmethod
    def _quote(inputs: dict[str, Any]) -> dict[str, Any]:
        quote = pricing.quote(inputs)
        return {
            "estimated_cost_usd": quote.cost_usd,
            "estimated_cost_cny": quote.cost_cny,
            "cost_status": quote.status,
            "quote_reason": quote.reason,
            "pricing": _plain(quote.pricing),
            "cost_estimate_note": _ESTIMATE_NOTE,
        }


def _plain(pricing_detail: object) -> dict[str, Any] | None:
    return dict(pricing_detail) if isinstance(pricing_detail, dict) else None


def _result_url(url: object, *, keep: bool) -> str | None:
    """A result URL as-is, or with its signed query string removed."""
    if not isinstance(url, str) or not url:
        return None
    return url if keep else client.redact(url)


def _path(url: str, endpoint: Endpoint) -> str:
    return url[len(endpoint.base_url) :]
