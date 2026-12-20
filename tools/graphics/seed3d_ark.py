"""Image-to-3D through Volcengine Ark's Doubao Seed3D 2.0 (``doubao-seed3d-2-0-260328``).

One image in, one textured PBR mesh out. The task is asynchronous: a billable
``POST`` creates it, free ``GET`` reads poll it, and the result arrives as a
signed ``content.file_url`` that Ark deletes after 24 hours.

Ark bills per successfully generated file, so the create request is sent at
most once per call and never retried. A job record written next to the output
before that request makes a second submission for the same asset an explicit
choice (``allow_resubmit``) instead of an accident after a timeout.

Sources (checked 2026-12-20):
https://ark.volcengine.com/docs/3d-generation,
https://ark.volcengine.com/docs/create-3d-generation-task-api,
https://ark.volcengine.com/docs/get-3d-generation-task-api,
https://ark.volcengine.com/docs/delete-3d-api,
https://ark.volcengine.com/docs/model-pricing.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

from tools._seed3d_ark import archive, client, images, jobs
from tools._seed3d_ark.client import CreateUnconfirmed, Seed3DError, safe_text
from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ResumeSupport,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)


_ACTIONS = ("generate", "query", "cancel")
_FILE_FORMATS = ("glb", "obj", "usd", "usdz")
_DEFAULT_FILE_FORMAT = "glb"
# Ark's three face-count tiers, passed as --subdivisionlevel.
_FACE_COUNTS = {"low": 100_000, "medium": 500_000, "high": 1_000_000}
_DEFAULT_SUBDIVISION_LEVEL = "medium"
_MODEL_ENV = "ARK_SEED3D_MODEL"
# CNY per successfully generated 3D file, from Ark's model-pricing page.
_PRICE_CNY_PER_GENERATION = 2.40
_CNY_PER_USD_ENV = "ARK_CNY_PER_USD"
_DEFAULT_CNY_PER_USD = 7.2
_DEFAULT_POLL_INTERVAL_SECONDS = 10
_DEFAULT_TIMEOUT_SECONDS = 1200
_RESULT_LIFETIME_NOTE = "Ark deletes the generated file 24 hours after the task finishes"
_UNTRACKED_BILLING_NOTE = (
    f"Ark billed CNY {_PRICE_CNY_PER_GENERATION:.2f} when this task succeeded. It is not added to this "
    "call's cost because no job record ties the task to this output_path"
)
_DOCS_URL = "https://ark.volcengine.com/docs/3d-generation"


def _cny_per_usd() -> float:
    raw = os.environ.get(_CNY_PER_USD_ENV)
    try:
        value = float(raw) if raw else _DEFAULT_CNY_PER_USD
    except ValueError as exc:
        raise Seed3DError(f"{_CNY_PER_USD_ENV} must be a number greater than 0") from exc
    if not math.isfinite(value) or value <= 0:
        raise Seed3DError(f"{_CNY_PER_USD_ENV} must be a number greater than 0")
    return value


def _usd(cny: float) -> float:
    if not cny:
        return 0.0
    return round(cny / _cny_per_usd(), 4)


def _is_generate(inputs: dict[str, Any]) -> bool:
    """Anything that is not explicitly a query or cancel is priced as a paid generation."""
    return str(inputs.get("task_action") or "generate").strip().lower() not in {"query", "cancel"}


def _choice(inputs: dict[str, Any], name: str, allowed: tuple[str, ...], default: str) -> str:
    value = str(inputs.get(name) or default).strip().lower()
    if value not in allowed:
        raise Seed3DError(f"{name} must be one of {', '.join(allowed)}; got {inputs.get(name)!r}")
    return value


def _number(inputs: dict[str, Any], name: str, default: float, low: float, high: float) -> float:
    try:
        value = float(inputs.get(name, default))
    except (TypeError, ValueError) as exc:
        raise Seed3DError(f"{name} must be a number between {low:g} and {high:g}") from exc
    if not low <= value <= high:
        raise Seed3DError(f"{name} must be between {low:g} and {high:g}")
    return value


def _model(inputs: dict[str, Any]) -> str:
    value = str(inputs.get("model") or os.environ.get(_MODEL_ENV) or client.DEFAULT_MODEL).strip()
    if not client.MODEL_PATTERN.fullmatch(value):
        raise Seed3DError("model must be an Ark model id or endpoint id (letters, digits, '.', '_', '-')")
    return value


def _output(inputs: dict[str, Any], file_format: str) -> Path | None:
    raw = inputs.get("output_path")
    if not raw:
        return None
    return Path(str(raw)).expanduser().resolve().with_suffix(f".{file_format}")


def _existing_targets(output: Path) -> list[str]:
    targets = (output, output.with_name(f"{output.stem}_files"))
    return [str(path) for path in targets if path.exists()]


def _payload(model: str, image_reference: str, subdivision_level: str, file_format: str) -> dict[str, Any]:
    """The create body. Ark reads both options from ``--flags`` in the text item."""
    return {
        "model": model,
        "content": [
            {"type": "text", "text": f"--subdivisionlevel {subdivision_level} --fileformat {file_format}"},
            {"type": "image_url", "image_url": {"url": image_reference}},
        ],
    }


def _plan(inputs: dict[str, Any]) -> dict[str, Any]:
    """Validate ``inputs`` and resolve every default. No network, nothing written."""
    action = _choice(inputs, "task_action", _ACTIONS, "generate")
    file_format = _choice(inputs, "file_format", _FILE_FORMATS, _DEFAULT_FILE_FORMAT)
    plan: dict[str, Any] = {
        "action": action,
        "file_format": file_format,
        "format_requested": bool(inputs.get("file_format")),
        "output": _output(inputs, file_format),
        "overwrite": bool(inputs.get("overwrite", False)),
        "keep_archive": bool(inputs.get("keep_archive", False)),
        "poll_interval": _number(inputs, "poll_interval_seconds", _DEFAULT_POLL_INTERVAL_SECONDS, 1, 60),
        "timeout": _number(inputs, "timeout_seconds", _DEFAULT_TIMEOUT_SECONDS, 30, 3600),
        "wait": bool(inputs.get("wait", True)),
    }
    _cny_per_usd()
    if action != "generate":
        return {**plan, "task_id": _task_id(inputs, plan["output"])}
    if plan["output"] is None:
        raise Seed3DError("output_path is required")
    existing = _existing_targets(plan["output"])
    if existing and not plan["overwrite"]:
        raise Seed3DError(f"{', '.join(existing)} already exists; pass overwrite: true or choose another output_path")
    model = _model(inputs)
    subdivision_level = _choice(inputs, "subdivision_level", tuple(_FACE_COUNTS), _DEFAULT_SUBDIVISION_LEVEL)
    image = images.image_input(inputs.get("image_url"), inputs.get("image_path"))
    payload = _payload(model, image.reference, subdivision_level, file_format)
    if len(json.dumps(payload)) > images.MAX_REQUEST_BYTES:
        raise Seed3DError("the request would exceed Ark's 64 MB body limit; pass a public image_url instead")
    return {
        **plan,
        "model": model,
        "subdivision_level": subdivision_level,
        "image": image.summary,
        "payload": payload,
        "allow_resubmit": bool(inputs.get("allow_resubmit", False)),
    }


def _task_id(inputs: dict[str, Any], output: Path | None) -> str:
    """The task to read or cancel: given directly, or taken from the output's job record."""
    if inputs.get("task_id"):
        return client.validate_task_id(inputs["task_id"])
    record = jobs.read_job(jobs.job_path(output)) if output else None
    if record and record.get("task_id"):
        return client.validate_task_id(record["task_id"])
    raise Seed3DError("task_id is required (or an output_path whose job record holds one)")


def _job_for(plan: dict[str, Any]) -> tuple[Path | None, dict[str, Any] | None]:
    """The job record that belongs to this plan's task, if the output has one."""
    if plan["output"] is None:
        return None, None
    path = jobs.job_path(plan["output"])
    record = jobs.read_job(path)
    if record and record.get("task_id") == plan.get("task_id"):
        return path, record
    return None, None


def _plain(value: Any) -> str | None:
    """A provider-supplied label, kept only if it is a short plain token."""
    return value if isinstance(value, str) and client.MODEL_PATTERN.fullmatch(value) else None


def _usage(task: dict[str, Any]) -> dict[str, Any]:
    """Token counts only; nothing else from the provider's usage object is passed on."""
    usage = task.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    return {name: value for name, value in usage.items() if isinstance(value, (int, float))}


def _file_url(task: dict[str, Any]) -> str | None:
    content = task.get("content")
    url = content.get("file_url") if isinstance(content, dict) else None
    return url if isinstance(url, str) and url else None


def _task_summary(task: dict[str, Any], task_id: str) -> dict[str, Any]:
    """What a task says about itself, minus the signed download URL."""
    return {
        "provider": "ark",
        "task_id": task_id,
        "status": safe_text(client.task_status(task)),
        "model": _plain(task.get("model")),
        "file_format": _plain(task.get("fileformat")),
        "subdivision_level": _plain(task.get("subdivisionlevel")),
        "created_at": task.get("created_at"),
        "updated_at": task.get("updated_at"),
        "usage": _usage(task),
        "result_available": _file_url(task) is not None,
    }


class Seed3DArk(BaseTool):
    name = "seed3d_ark"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "3d_asset_generation"
    provider = "ark"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.ASYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API
    dependencies = ["env:ARK_API_KEY"]
    install_instructions = (
        "Set ARK_API_KEY to the API key body from Volcengine Ark (without the 'Bearer ' prefix); "
        "create one at https://console.volcengine.com/ark/region:cn-beijing/apiKey and activate "
        "Doubao-Seed3D-2.0 in the Ark console. Optional: ARK_SEED3D_MODEL, ARK_BASE_URL, ARK_CNY_PER_USD."
    )
    agent_skills = ["3d-asset-generation", "threejs-loaders", "threejs-materials"]
    capabilities = ["image_to_3d", "textured_mesh", "pbr_mesh"]
    supports = {
        "text_to_3d": False,
        "image_to_3d": True,
        "multi_image_to_3d": False,
        "texture": True,
        "pbr": True,
        "face_count_tiers": dict(_FACE_COUNTS),
        "file_formats": list(_FILE_FORMATS),
        "glb": True,
        "obj": True,
        "usd": True,
        "usdz": True,
        "seed": False,
        "dry_run": True,
        "resume_by_task_id": True,
    }
    best_for = [
        "A unique object that must match one concept or product image",
        "Dense textured PBR meshes: 100k, 500k or 1M faces",
        "Assets needed as OBJ, USD or USDZ as well as GLB",
    ]
    not_good_for = [
        "Text-only prompts; Seed3D needs an input image and ignores prompt text",
        "Several reference views of one object (one image per task)",
        "Whole scenes or worlds in one mesh",
        "Reproducible reruns that need a seed",
    ]
    input_schema = {
        "type": "object",
        "properties": {
            "task_action": {"type": "string", "enum": list(_ACTIONS), "default": "generate"},
            "image_path": {"type": "string"},
            "image_url": {"type": "string"},
            "output_path": {"type": "string"},
            "subdivision_level": {
                "type": "string",
                "enum": list(_FACE_COUNTS),
                "default": _DEFAULT_SUBDIVISION_LEVEL,
                "description": "Face-count tier: low 100,000, medium 500,000, high 1,000,000 faces.",
            },
            "file_format": {"type": "string", "enum": list(_FILE_FORMATS), "default": _DEFAULT_FILE_FORMAT},
            "model": {"type": "string"},
            "task_id": {"type": "string"},
            "wait": {"type": "boolean", "default": True},
            "poll_interval_seconds": {
                "type": "number", "minimum": 1, "maximum": 60, "default": _DEFAULT_POLL_INTERVAL_SECONDS,
            },
            "timeout_seconds": {
                "type": "number", "minimum": 30, "maximum": 3600, "default": _DEFAULT_TIMEOUT_SECONDS,
            },
            "keep_archive": {"type": "boolean", "default": False},
            "overwrite": {"type": "boolean", "default": False},
            "allow_resubmit": {"type": "boolean", "default": False},
            "dry_run": {"type": "boolean", "default": False},
        },
    }
    output_schema = {"type": "object"}
    artifact_schema = {"artifact": "3d_asset"}
    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=512, disk_mb=4000, network_required=True)
    # Creating a task is billed, so a failed run is never retried automatically.
    retry_policy = RetryPolicy(max_retries=0, retryable_errors=[])
    resume_support = ResumeSupport.FROM_CHECKPOINT
    idempotency_key_fields = ["image_path", "image_url", "subdivision_level", "file_format", "model"]
    side_effects = [
        "calls Volcengine Ark and is billed per successfully generated 3D file",
        "sends a local input image to Ark as base64 data",
        "writes the generated model files, a provenance manifest, and a job record while a task is open",
    ]
    user_visible_verification = [
        "Inspect silhouette, back-side completion, texture seams, and material response before scene assembly",
        "Confirm the local files before the remote result is deleted 24 hours after generation",
    ]

    def get_status(self) -> ToolStatus:
        return ToolStatus.UNAVAILABLE if client.api_key_problem(client.api_key()) else ToolStatus.AVAILABLE

    def estimate_cost_cny(self, inputs: dict[str, Any]) -> float:
        return _PRICE_CNY_PER_GENERATION if _is_generate(inputs) else 0.0

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return _usd(self.estimate_cost_cny(inputs))

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        # Ark: "several minutes to over ten minutes", depending on load.
        return 600.0 if _is_generate(inputs) else 5.0

    def dry_run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Validate and price locally. Sends nothing and writes nothing."""
        report: dict[str, Any] = {
            "tool": self.name,
            "task_action": str(inputs.get("task_action") or "generate"),
            "status": self.get_status().value,
            "would_execute": False,
            "paid_submission": False,
        }
        try:
            plan = _plan(inputs)
            report = {**report, "api_contract": self._api_contract(), **self._describe(plan, inputs), "valid": True}
        except (Seed3DError, OSError, ValueError) as exc:
            report = {**report, "valid": False, "error": safe_text(exc)}
        key_problem = client.api_key_problem(client.api_key())
        return {**report, "credential_problem": key_problem} if key_problem else report

    @staticmethod
    def _api_contract() -> dict[str, str]:
        return {
            "create": f"POST {client.tasks_url()}",
            "query": f"GET {client.tasks_url('{task_id}')}",
            "cancel": f"DELETE {client.tasks_url('{task_id}')}",
        }

    def _describe(self, plan: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
        if plan["action"] != "generate":
            return {"task_id": plan["task_id"], "estimated_cost_cny": 0.0, "estimated_cost_usd": 0.0}
        record = jobs.read_job(jobs.job_path(plan["output"]))
        blocked = jobs.blocks_resubmit(record) and not plan["allow_resubmit"]
        text_item = plan["payload"]["content"][0]
        return {
            "operation": "image_to_3d",
            "model": plan["model"],
            "subdivision_level": plan["subdivision_level"],
            "face_count": _FACE_COUNTS[plan["subdivision_level"]],
            "file_format": plan["file_format"],
            "image": plan["image"],
            "output_path": str(plan["output"]),
            "request_preview": {
                "model": plan["model"],
                "content": [text_item, {"type": "image_url", "image_url": {"url": "[image omitted]"}}],
            },
            "estimated_cost_cny": self.estimate_cost_cny(inputs),
            "estimated_cost_usd": self.estimate_cost(inputs),
            "cost_estimate_status": (
                "official_price" if plan["model"] == client.DEFAULT_MODEL else "assumed_seed3d_2_0_price"
            ),
            "cost_estimate_note": (
                f"CNY {_PRICE_CNY_PER_GENERATION:.2f} per successfully generated file (Ark model-pricing, "
                "checked 2026-12-20); failed tasks are not billed. USD uses ARK_CNY_PER_USD, a planning rate."
            ),
            "estimated_runtime_seconds": self.estimate_runtime(inputs),
            "blocked_by_open_job": bool(blocked),
            "open_job": {"status": record.get("status"), "task_id": record.get("task_id")} if blocked else None,
        }

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        started = time.time()
        if inputs.get("dry_run"):
            report = self.dry_run(inputs)
            return ToolResult(success=bool(report.get("valid")), data=report, error=report.get("error"))
        key = client.api_key()
        try:
            plan = _plan(inputs)
            problem = client.api_key_problem(key)
            if problem:
                raise Seed3DError(f"{problem}. {self.install_instructions}")
            client.base_url()
            handler = {"generate": self._generate, "query": self._query, "cancel": self._cancel}[plan["action"]]
            return handler(plan, str(key), started)
        except (Seed3DError, OSError, ValueError) as exc:
            detail = str(exc) if isinstance(exc, Seed3DError) else f"{type(exc).__name__}: {exc}"
            return self._failure(detail, key, started)
        except Exception as exc:  # a tool reports failures; it does not raise them
            return self._failure(f"unexpected {type(exc).__name__}", key, started)

    @staticmethod
    def _failure(
        detail: str,
        key: str | None,
        started: float,
        *,
        data: dict[str, Any] | None = None,
        cost_cny: float = 0.0,
    ) -> ToolResult:
        return ToolResult(
            success=False,
            error=safe_text(f"Ark Seed3D failed: {detail}", key),
            data={"provider": "ark", **(data or {}), "cost_cny": cost_cny},
            cost_usd=_usd(cost_cny),
            duration_seconds=round(time.time() - started, 2),
        )

    def _new_record(self, plan: dict[str, Any], open_job: dict[str, Any] | None, started: float) -> dict[str, Any]:
        """The job record for a submission that is about to be sent."""
        replaced = open_job or {}
        earlier = [*replaced.get("previous_task_ids", []), replaced.get("task_id")]
        return {
            "tool": self.name,
            "status": "create_unconfirmed",
            "task_id": None,
            "previous_task_ids": [task for task in earlier if task],
            "model": plan["model"],
            "subdivision_level": plan["subdivision_level"],
            "file_format": plan["file_format"],
            "image": plan["image"],
            "output_path": str(plan["output"]),
            "submitted_at": int(started),
            "cost_reported": False,
        }

    def _generate(self, plan: dict[str, Any], key: str, started: float) -> ToolResult:
        output: Path = plan["output"]
        job_file = jobs.job_path(output)
        open_job = jobs.read_job(job_file)
        if jobs.blocks_resubmit(open_job) and not plan["allow_resubmit"]:
            return self._refuse_resubmit(open_job or {}, job_file, key, started)
        record = self._new_record(plan, open_job, started)
        # Written before the billable request, so a crash mid-request still leaves a trace.
        # A new record is created exclusively, so two concurrent runs cannot both submit.
        if not jobs.claim_job(job_file, record, replace=open_job is not None):
            return self._refuse_resubmit(jobs.read_job(job_file) or {}, job_file, key, started)
        try:
            task_id = client.create_task(plan["payload"], key)
        except CreateUnconfirmed as exc:
            return self._failure(
                f"{exc}. A task may exist and may be billed: check the Ark console task list before "
                f"submitting again. Further submissions for this output are blocked by {job_file} "
                "until you pass allow_resubmit: true",
                key, started, data={"job_record": str(job_file), "create_unconfirmed": True},
            )
        except Seed3DError:
            jobs.write_job(job_file, {**record, "status": "rejected"})
            raise
        record = {**record, "status": "queued", "task_id": task_id}
        try:
            jobs.write_job(job_file, record)
        except OSError as exc:
            # The task exists and may be billed: its id must reach the caller even if the disk refuses it.
            return self._failure(
                f"task {task_id} was created but its job record could not be saved ({type(exc).__name__}). "
                f"Do not submit it again; collect it with task_action 'query' and task_id {task_id}",
                key, started, data={"task_id": task_id, "job_record": str(job_file)},
            )
        if not plan["wait"]:
            return ToolResult(
                success=True,
                data={
                    "provider": "ark", "model": plan["model"], "operation": "image_to_3d", "task_id": task_id,
                    "status": "queued", "job_record": str(job_file), "cost_cny": 0.0,
                    "next_step": "call again with task_action 'query' and the same output_path to collect it",
                },
                model=plan["model"],
                duration_seconds=round(time.time() - started, 2),
            )
        return self._wait(plan, key, started, record, job_file)

    def _refuse_resubmit(self, record: dict[str, Any], job_file: Path, key: str, started: float) -> ToolResult:
        task_id = record.get("task_id")
        where = (
            f"task {task_id} ({record.get('status')}) is on record; collect it with task_action 'query'"
            if task_id
            else "an earlier create request for it was sent without a confirmed answer; check the Ark console"
        )
        return self._failure(
            f"not submitting a second paid task for this output: {where}. To submit anyway pass "
            f"allow_resubmit: true (job record: {job_file})",
            key, started, data={"task_id": task_id, "job_record": str(job_file), "resubmit_blocked": True},
        )

    def _wait(
        self, plan: dict[str, Any], key: str, started: float, record: dict[str, Any] | None, job_file: Path | None,
    ) -> ToolResult:
        task_id = (record or plan)["task_id"]
        try:
            task = client.poll_task(task_id, key, interval=plan["poll_interval"], timeout=plan["timeout"])
        except Seed3DError as exc:
            return self._failure(
                f"{exc}. The task may still finish and be billed, so do not submit it again; collect it "
                "with task_action 'query' and the same output_path",
                key, started, data={"task_id": task_id, "job_record": str(job_file) if job_file else None},
            )
        return self._settle(task, plan, key, started, record, job_file)

    def _settle(
        self,
        task: dict[str, Any],
        plan: dict[str, Any],
        key: str,
        started: float,
        record: dict[str, Any] | None,
        job_file: Path | None,
    ) -> ToolResult:
        """Act on a task in a terminal status: report a failure or collect the result."""
        summary = _task_summary(task, (record or plan)["task_id"])
        status = summary["status"]
        if status != "succeeded":
            if job_file and record:
                jobs.write_job(job_file, {**record, "status": status})
            reason = client.error_text(task.get("error"))
            return self._failure(
                f"task {summary['task_id']} {status}" + (f": {reason}" if reason else "") + "; it was not billed",
                key, started, data=summary,
            )
        # Reported once: by the call whose job record first sees the task succeed. Without a
        # record there is no way to know whether an earlier call already reported the charge.
        cost_cny = _PRICE_CNY_PER_GENERATION if record and not record.get("cost_reported") else 0.0
        billing = {} if record else {"billing_note": _UNTRACKED_BILLING_NOTE}
        try:
            if job_file and record:
                jobs.write_job(job_file, {**record, "status": "succeeded", "cost_reported": True})
            stored = self._collect(task, plan, record)
            manifest = self._write_provenance(summary, stored, plan, record)
        except Exception as exc:  # whatever went wrong, the charge and the task id must be reported
            detail = str(exc) if isinstance(exc, Seed3DError) else type(exc).__name__
            return self._failure(
                f"task {summary['task_id']} succeeded and was billed, but its result was not stored: {detail}. "
                f"Do not submit it again; collect it with task_action 'query' ({_RESULT_LIFETIME_NOTE})",
                key, started, data={**summary, **billing}, cost_cny=cost_cny,
            )
        if job_file:
            job_file.unlink(missing_ok=True)
        return ToolResult(
            success=True,
            data={**summary, **stored, **billing, "operation": "image_to_3d", "provenance": str(manifest),
                  "cost_cny": cost_cny},
            artifacts=[*stored["files"], str(manifest)],
            cost_usd=_usd(cost_cny),
            duration_seconds=round(time.time() - started, 2),
            model=str(summary["model"] or plan.get("model") or ""),
        )

    @staticmethod
    def _collect(task: dict[str, Any], plan: dict[str, Any], record: dict[str, Any] | None) -> dict[str, Any]:
        """Download and unpack a succeeded task's result next to the output path."""
        if plan["output"] is None:
            raise Seed3DError("no output_path was given")
        produced = str(task.get("fileformat") or "").lower()
        asked = plan["file_format"] if plan["format_requested"] else (record or {}).get("file_format")
        file_format = produced or asked or plan["file_format"]
        if file_format not in _FILE_FORMATS:
            raise Seed3DError(f"Ark reported an unknown file format {file_format!r}")
        output: Path = plan["output"].with_suffix(f".{file_format}")
        existing = _existing_targets(output)
        if existing and not plan["overwrite"]:
            raise Seed3DError(f"{', '.join(existing)} already exists; pass overwrite: true")
        url = _file_url(task)
        if url is None:
            raise Seed3DError("Ark returned no file_url (the result may already have been deleted)")
        host = archive.download_host(url)
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_name(f"{output.name}.download.part")
        try:
            size = archive.download(url, partial)
            stored = archive.store_result(partial, output, file_format, keep_archive=plan["keep_archive"])
        finally:
            partial.unlink(missing_ok=True)
        warnings = []
        if asked and produced and asked != produced:
            warnings.append(f"asked for {asked} but Ark produced {produced}")
        return {**stored, "file_format": file_format, "download_bytes": size, "download_host": host, "warnings": warnings}

    @staticmethod
    def _write_provenance(
        summary: dict[str, Any],
        stored: dict[str, Any],
        plan: dict[str, Any],
        record: dict[str, Any] | None,
    ) -> Path:
        source = record or plan
        asked_level = source.get("subdivision_level")
        level = summary["subdivision_level"] or asked_level
        manifest = Path(stored["output"]).with_suffix(".provenance.json")
        manifest.write_text(json.dumps({
            "version": "1.0",
            "provider": "ark",
            "model": summary["model"] or source.get("model"),
            "operation": "image_to_3d",
            "task_id": summary["task_id"],
            "parameters": {
                "subdivision_level": level,
                "face_count": _FACE_COUNTS.get(str(level)),
                "file_format": stored["file_format"],
            },
            "image": source.get("image"),
            "usage": summary["usage"],
            "price_cny_per_generation": _PRICE_CNY_PER_GENERATION,
            "source_url": _DOCS_URL,
            "output": stored["output"],
            "files": stored["files"],
            "warnings": stored["warnings"],
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        return manifest

    def _query(self, plan: dict[str, Any], key: str, started: float) -> ToolResult:
        """Read a task; with an output_path, also wait for it and collect its result."""
        job_file, record = _job_for(plan)
        task = client.query_task(plan["task_id"], key)
        status = client.task_status(task)
        if plan["output"] is not None and status in client.TERMINAL_STATUSES:
            return self._settle(task, plan, key, started, record, job_file)
        if plan["output"] is not None and status in client.ACTIVE_STATUSES and plan["wait"]:
            return self._wait(plan, key, started, record, job_file)
        return ToolResult(
            success=True,
            data={**_task_summary(task, plan["task_id"]),
                  "error": safe_text(client.error_text(task.get("error")), key) or None,
                  "cost_cny": 0.0, "note": _RESULT_LIFETIME_NOTE},
            duration_seconds=round(time.time() - started, 2),
        )

    def _cancel(self, plan: dict[str, Any], key: str, started: float) -> ToolResult:
        """Cancel a queued task. For any other status Ark's DELETE would do something else."""
        task_id = plan["task_id"]
        job_file, record = _job_for(plan)
        status = client.task_status(client.query_task(task_id, key))
        if status != "queued":
            return self._failure(
                f"task {task_id} is {status or 'in an unknown state'}; Ark can cancel only queued tasks "
                "(a running task cannot be stopped, and DELETE on a finished task erases its record)",
                key, started, data={"task_id": task_id, "status": status},
            )
        client.cancel_task(task_id, key)
        if job_file and record:
            jobs.write_job(job_file, {**record, "status": "cancelled"})
        return ToolResult(
            success=True,
            data={"provider": "ark", "task_id": task_id, "status": "cancelled", "cost_cny": 0.0},
            duration_seconds=round(time.time() - started, 2),
        )
