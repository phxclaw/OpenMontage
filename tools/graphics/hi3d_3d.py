"""Image-to-3D through the Hi3D (Hitem3D) open platform, default model ``hi3dv3.0``.

One image, or two to four views of one object, in; one mesh out. The task is
asynchronous: an access token is fetched with the access key and secret key, a
multipart ``POST`` uploads the images and creates the task, ``GET`` reads poll
it, and the result arrives as ``data.url``, a link that is valid for one hour.

Hi3D deducts credits when the task is submitted and refunds them if it fails,
so the submit request is sent at most once per call and never retried. A job
record written next to the output before that request makes a second
submission for the same asset an explicit choice (``allow_resubmit``) instead
of an accident after a timeout.

Sources (checked 2026-12-20; docs changelog dated 2026-12-01):
https://docs.hi3d.cn/en/api/getting-started/quickstart,
https://docs.hi3d.cn/en/api/api-reference/list/get-token,
https://docs.hi3d.cn/en/api/api-reference/list/create-task,
https://docs.hi3d.cn/en/api/api-reference/list/query-task,
https://docs.hi3d.cn/en/api/api-reference/errors,
https://docs.hi3d.cn/en/api/getting-started/pricing,
https://docs.hi3d.cn/en/api/getting-started/faq.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

from tools._hi3d import catalog, client, download, images, jobs, options
from tools._hi3d.client import Hi3DError, Session, SubmitUnconfirmed, safe_text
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


_ACTIONS = ("generate", "query")
_FILE_FORMATS = tuple(sorted(catalog.FORMAT_CODES, key=lambda name: name != catalog.DEFAULT_FILE_FORMAT))
_RESOLUTIONS = tuple(dict.fromkeys(value for values in catalog.RESOLUTIONS.values() for value in values))
_CNY_PER_USD_ENV = "HI3D_CNY_PER_USD"
_DEFAULT_CNY_PER_USD = 7.2
_DEFAULT_POLL_INTERVAL_SECONDS = 10
# Hi3D gives up on a task after 60 minutes; most finish far sooner.
_DEFAULT_TIMEOUT_SECONDS = 1200
_MAX_TIMEOUT_SECONDS = 3600
_RESULT_LIFETIME_NOTE = (
    "the download link is valid for one hour; a query with output_path fetches the result through a fresh one"
)
_UNTRACKED_BILLING_NOTE = (
    "Hi3D deducted credits for this task when it was submitted. They are not added to this call's cost "
    "because no job record ties the task to this output_path"
)
_DOCS_URL = "https://docs.hi3d.cn/en/api/api-reference/list/create-task"
_PRICING_URL = "https://docs.hi3d.cn/en/api/getting-started/pricing"
_KEYS_URL = "https://platform.hi3d.cn/console/apiKey"


def _cny_per_usd() -> float:
    raw = os.environ.get(_CNY_PER_USD_ENV)
    try:
        value = float(raw) if raw else _DEFAULT_CNY_PER_USD
    except ValueError as exc:
        raise Hi3DError(f"{_CNY_PER_USD_ENV} must be a number greater than 0") from exc
    if not math.isfinite(value) or value <= 0:
        raise Hi3DError(f"{_CNY_PER_USD_ENV} must be a number greater than 0")
    return value


def _cny(credits: float) -> float:
    return round(credits * catalog.CNY_PER_CREDIT, 2)


def _usd(cny: float) -> float:
    if not cny:
        return 0.0
    return round(cny / _cny_per_usd(), 4)


def _usd_estimate(cny: float) -> float:
    """Like ``_usd`` but never raises: an estimate falls back to the default planning rate."""
    try:
        return _usd(cny)
    except Hi3DError:
        return round(cny / _DEFAULT_CNY_PER_USD, 4)


def _is_generate(inputs: dict[str, Any]) -> bool:
    """Anything that is not explicitly a query is priced as a paid generation."""
    return str(inputs.get("task_action") or "generate").strip().lower() != "query"


def _output(inputs: dict[str, Any], file_format: str) -> Path | None:
    """The model path: a known model extension is replaced, anything else is kept and extended."""
    raw = inputs.get("output_path")
    if not raw:
        return None
    try:
        path = Path(str(raw)).expanduser().resolve()
    except RuntimeError as exc:
        raise Hi3DError("output_path could not be resolved") from exc
    if path.suffix.lower().lstrip(".") in catalog.FORMAT_CODES:
        return path.with_suffix(f".{file_format}")
    return path.with_name(f"{path.name}.{file_format}")


def _existing_targets(output: Path) -> list[str]:
    targets = (output, download.bundle_path(output), download.unverified_path(output))
    return [str(path) for path in targets if path.exists()]


def _plan(inputs: dict[str, Any]) -> dict[str, Any]:
    """Validate ``inputs`` and resolve every default. No network, nothing written."""
    action = options.choice(inputs, "task_action", _ACTIONS, "generate")
    file_format = options.choice(inputs, "file_format", _FILE_FORMATS, catalog.DEFAULT_FILE_FORMAT)
    plan: dict[str, Any] = {
        "action": action,
        "file_format": file_format,
        "format_requested": bool(inputs.get("file_format")),
        "output": _output(inputs, file_format),
        "overwrite": options.flag(inputs, "overwrite", False),
        "poll_interval": options.number(inputs, "poll_interval_seconds", _DEFAULT_POLL_INTERVAL_SECONDS, 5, 60),
        "timeout": options.number(inputs, "timeout_seconds", _DEFAULT_TIMEOUT_SECONDS, 30, _MAX_TIMEOUT_SECONDS),
        "wait": options.flag(inputs, "wait", True),
    }
    _cny_per_usd()
    if action != "generate":
        return {**plan, "task_id": _task_id(inputs, plan["output"])}
    if plan["output"] is None:
        raise Hi3DError("output_path is required")
    existing = _existing_targets(plan["output"])
    if existing and not plan["overwrite"]:
        raise Hi3DError(f"{', '.join(existing)} already exists; pass overwrite: true or choose another output_path")
    plan = {
        **plan,
        **options.model_options(inputs),
        "remove_background": options.flag(inputs, "remove_background", True),
        "face_count": options.face_count(inputs),
        "allow_resubmit": options.flag(inputs, "allow_resubmit", False),
    }
    plan = {**plan, "delight_strength": options.delight_strength(inputs, plan["model"])}
    image_set = images.image_set(inputs.get("image_path"), inputs.get("view_image_paths"))
    if image_set.views_bit and plan["resolution"] in catalog.SINGLE_IMAGE_ONLY_RESOLUTIONS:
        raise Hi3DError(f"resolution {plan['resolution']} takes one image only; use image_path")
    return {
        **plan,
        "images": [upload.summary for upload in image_set.uploads],
        "fields": options.form_fields(plan, image_set.views_bit),
        "files": [(upload.field, (upload.filename, upload.content, upload.mime)) for upload in image_set.uploads],
    }


def _task_id(inputs: dict[str, Any], output: Path | None) -> str:
    """The task to read: given directly, or taken from the output's job record."""
    if inputs.get("task_id"):
        return client.validate_task_id(inputs["task_id"])
    record = jobs.read_job(jobs.job_path(output)) if output else None
    if record and record.get("task_id"):
        return client.validate_task_id(record["task_id"])
    raise Hi3DError("task_id is required (or an output_path whose job record holds one)")


def _job_for(plan: dict[str, Any]) -> tuple[Path | None, dict[str, Any] | None]:
    """The job record that belongs to this plan's task, if the output has one.

    A record whose submit answer was lost has no task id yet. When the caller
    names the task for that same output, the record is completed with it, so
    the charge is still reported once.
    """
    if plan["output"] is None:
        return None, None
    path = jobs.job_path(plan["output"])
    record = jobs.read_job(path)
    if record and record.get("task_id") == plan.get("task_id"):
        return path, record
    if record and record.get("status") == "submit_unconfirmed" and not record.get("task_id"):
        adopted = {**record, "status": "submitted", "task_id": plan["task_id"]}
        jobs.write_job(path, adopted)
        return path, adopted
    return None, None


def _credits_consumed(task: dict[str, Any]) -> float | None:
    """``credits_consumed`` as Hi3D recorded it, or None when it is missing or unusable."""
    value = task.get("credits_consumed")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def _result_url(task: dict[str, Any]) -> str | None:
    url = task.get("url")
    return url if isinstance(url, str) and url else None


def _task_summary(task: dict[str, Any], task_id: str) -> dict[str, Any]:
    """What a task says about itself, minus the download and cover links."""
    return {
        "provider": "hi3d",
        "task_id": task_id,
        "status": safe_text(client.task_state(task)),
        "credits_consumed": _credits_consumed(task),
        "result_available": _result_url(task) is not None,
    }


class Hi3D3D(BaseTool):
    name = "hi3d_3d"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "3d_asset_generation"
    provider = "hi3d"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.ASYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API
    dependencies = [f"env:{client.ACCESS_KEY_ENV}", f"env:{client.SECRET_KEY_ENV}"]
    install_instructions = (
        f"Set {client.ACCESS_KEY_ENV} and {client.SECRET_KEY_ENV} to an enabled Hi3D (Hitem3D) open-platform "
        f"Access Key and Secret Key; create them at {_KEYS_URL} after activating a trial package or buying API "
        f"credits. Optional: {client.BASE_URL_ENV} (default {client.DEFAULT_BASE_URL}), {_CNY_PER_USD_ENV}."
    )
    agent_skills = ["3d-asset-generation", "threejs-loaders", "threejs-materials"]
    capabilities = ["image_to_3d", "multi_image_to_3d", "textured_mesh", "pbr_mesh", "geometry_only_mesh"]
    supports = {
        "text_to_3d": False,
        "image_to_3d": True,
        "multi_image_to_3d": True,
        "views": list(catalog.VIEWS),
        "texture": True,
        "pbr": True,
        "geometry_only": True,
        "models": {model: list(resolutions) for model, resolutions in catalog.RESOLUTIONS.items()},
        "default_model": catalog.DEFAULT_MODEL,
        "face_count_range": [catalog.MIN_FACES, catalog.MAX_FACES],
        "file_formats": list(_FILE_FORMATS),
        "glb": True,
        "seed": False,
        "cancel": False,
        "dry_run": True,
        "resume_by_task_id": True,
    }
    best_for = [
        "A unique object that must match one concept image or two to four orthogonal views of it",
        "High-detail geometry: up to 5,000,000 faces at 2048 resolution with hi3dv3.0",
        "Print and DCC hand-off formats: STL, 3MF, FBX, OBJ and USDZ as well as GLB",
        "Cheap drafts with the 2048flash resolution before a quality run",
    ]
    not_good_for = [
        "Text-only prompts; Hi3D needs an input image",
        "Whole scenes or worlds in one mesh",
        "Reproducible reruns that need a seed",
        "Jobs that must be cancelled after submission; the API has no cancel",
    ]
    input_schema = {
        "type": "object",
        "properties": {
            "task_action": {"type": "string", "enum": list(_ACTIONS), "default": "generate"},
            "image_path": {"type": "string", "description": "One local png, jpeg or webp image, up to 20 MB."},
            "view_image_paths": {
                "type": "object",
                "description": "Two to four local views of one object, front included. Not with image_path.",
                "properties": {view: {"type": "string"} for view in catalog.VIEWS},
                "required": ["front"],
                "additionalProperties": False,
            },
            "output_path": {"type": "string"},
            "model": {"type": "string", "enum": list(options.MODELS), "default": catalog.DEFAULT_MODEL},
            "resolution": {
                "type": "string",
                "enum": list(_RESOLUTIONS),
                "description": "Depends on the model; hi3dv3.0 defaults to 2048quality, other models need it set.",
            },
            "generation_mode": {"type": "string", "enum": list(options.MODES), "default": catalog.DEFAULT_MODE},
            "pbr": {"type": "boolean", "description": "PBR maps (+5 credits). Default true where supported."},
            "remove_background": {"type": "boolean", "default": True},
            "delight_strength": {"type": "number", "minimum": 0, "maximum": 1, "multipleOf": 0.1},
            "face_count": {"type": "integer", "minimum": catalog.MIN_FACES, "maximum": catalog.MAX_FACES},
            "file_format": {"type": "string", "enum": list(_FILE_FORMATS), "default": catalog.DEFAULT_FILE_FORMAT},
            "task_id": {"type": "string"},
            "wait": {"type": "boolean", "default": True},
            "poll_interval_seconds": {
                "type": "number", "minimum": 5, "maximum": 60, "default": _DEFAULT_POLL_INTERVAL_SECONDS,
            },
            "timeout_seconds": {
                "type": "number", "minimum": 30, "maximum": _MAX_TIMEOUT_SECONDS, "default": _DEFAULT_TIMEOUT_SECONDS,
            },
            "overwrite": {"type": "boolean", "default": False},
            "allow_resubmit": {"type": "boolean", "default": False},
            "dry_run": {"type": "boolean", "default": False},
        },
    }
    output_schema = {"type": "object"}
    artifact_schema = {"artifact": "3d_asset"}
    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=512, disk_mb=4000, network_required=True)
    # Submitting a task deducts credits, so a failed run is never retried automatically.
    retry_policy = RetryPolicy(max_retries=0, retryable_errors=[])
    resume_support = ResumeSupport.FROM_CHECKPOINT
    idempotency_key_fields = [
        "image_path", "view_image_paths", "model", "resolution", "generation_mode", "pbr", "remove_background",
        "delight_strength", "face_count", "file_format",
    ]
    side_effects = [
        "calls the Hi3D open platform, which deducts credits when a task is submitted",
        "uploads the local input images to Hi3D",
        "writes the generated model file, a provenance manifest, and a job record while a task is open",
    ]
    user_visible_verification = [
        "Inspect silhouette, back-side completion, texture seams, and material response before scene assembly",
        "Confirm the local file exists; the remote download link expires after one hour",
    ]

    def get_status(self) -> ToolStatus:
        problem = client.credential_problem(client.credentials())
        return ToolStatus.UNAVAILABLE if problem else ToolStatus.AVAILABLE

    def estimate_credits(self, inputs: dict[str, Any]) -> int:
        """Credits a call would cost; the default configuration's price when the options are invalid."""
        if not _is_generate(inputs):
            return 0
        try:
            return options.model_options(inputs)["credits"]
        except Hi3DError:
            return options.model_options({})["credits"]

    def estimate_cost_cny(self, inputs: dict[str, Any]) -> float:
        return _cny(self.estimate_credits(inputs))

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return _usd_estimate(self.estimate_cost_cny(inputs))

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        # Not published; the vendor's CLI notes "2-15 minutes". Hi3D's own cut-off is 60 minutes.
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
            report = {**report, "api_contract": self._api_contract(), **self._describe(plan), "valid": True}
        except (Hi3DError, OSError, ValueError) as exc:
            report = {**report, "valid": False, "error": safe_text(exc)}
        except Exception as exc:  # a dry run reports problems; it does not raise them
            report = {**report, "valid": False, "error": f"unexpected {type(exc).__name__}"}
        problem = client.credential_problem(client.credentials())
        return {**report, "credential_problem": problem} if problem else report

    @staticmethod
    def _api_contract() -> dict[str, str]:
        return {
            "token": f"POST {client.endpoint(client.TOKEN_PATH)}",
            "submit": f"POST {client.endpoint(client.SUBMIT_PATH)}",
            "query": f"GET {client.endpoint(client.QUERY_PATH)}?task_id={{task_id}}",
        }

    @staticmethod
    def _describe(plan: dict[str, Any]) -> dict[str, Any]:
        if plan["action"] != "generate":
            return {"task_id": plan["task_id"], "estimated_credits": 0, "estimated_cost_cny": 0.0,
                    "estimated_cost_usd": 0.0}
        record = jobs.read_job(jobs.job_path(plan["output"]))
        blocked = jobs.blocks_resubmit(record) and not plan["allow_resubmit"]
        cost_cny = _cny(plan["credits"])
        default_site = client.base_url() == client.DEFAULT_BASE_URL
        return {
            "operation": "image_to_3d",
            "model": plan["model"],
            "resolution": plan["resolution"],
            "generation_mode": plan["generation_mode"],
            "pbr": plan["pbr"],
            "file_format": plan["file_format"],
            "images": plan["images"],
            "output_path": str(plan["output"]),
            "request_preview": {
                "fields": plan["fields"],
                "files": [{"field": field, "filename": part[0], "content_type": part[2]}
                          for field, part in plan["files"]],
            },
            "estimated_credits": plan["credits"],
            "estimated_cost_cny": cost_cny,
            "estimated_cost_usd": _usd(cost_cny),
            "cost_estimate_status": "official_price" if default_site else "assumed_china_site_price",
            "cost_estimate_note": (
                f"{plan['credits']} credits at CNY {catalog.CNY_PER_CREDIT:.2f} per credit ({_PRICING_URL}, "
                "checked 2026-12-20). Credits are deducted on submission and refunded if the task fails. "
                f"USD uses {_CNY_PER_USD_ENV}, a planning rate."
            ),
            "estimated_runtime_seconds": 600.0,
            "blocked_by_open_job": bool(blocked),
            "open_job": {"status": record.get("status"), "task_id": record.get("task_id")} if blocked else None,
        }

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        started = time.time()
        if inputs.get("dry_run"):
            report = self.dry_run(inputs)
            return ToolResult(success=bool(report.get("valid")), data=report, error=report.get("error"))
        creds = client.credentials()
        session = Session(creds)
        try:
            plan = _plan(inputs)
            problem = client.credential_problem(creds)
            if problem:
                raise Hi3DError(f"{problem}. {self.install_instructions}")
            client.base_url()
            handler = {"generate": self._generate, "query": self._query}[plan["action"]]
            return handler(plan, session, started)
        except (Hi3DError, OSError, ValueError) as exc:
            detail = str(exc) if isinstance(exc, Hi3DError) else f"{type(exc).__name__}: {exc}"
            return self._failure(detail, session, started)
        except Exception as exc:  # a tool reports failures; it does not raise them
            return self._failure(f"unexpected {type(exc).__name__}", session, started)

    @staticmethod
    def _failure(
        detail: str,
        session: Session,
        started: float,
        *,
        data: dict[str, Any] | None = None,
        cost_cny: float = 0.0,
    ) -> ToolResult:
        return ToolResult(
            success=False,
            error=safe_text(f"Hi3D failed: {detail}", *session.secrets),
            data={"provider": "hi3d", **(data or {}), "cost_cny": cost_cny},
            cost_usd=_usd(cost_cny),
            duration_seconds=round(time.time() - started, 2),
        )

    def _new_record(self, plan: dict[str, Any], open_job: dict[str, Any] | None, started: float) -> dict[str, Any]:
        """The job record for a submission that is about to be sent."""
        replaced = open_job or {}
        earlier = [*replaced.get("previous_task_ids", []), replaced.get("task_id")]
        return {
            "tool": self.name,
            "status": "submit_unconfirmed",
            "task_id": None,
            "previous_task_ids": [task for task in earlier if task],
            "model": plan["model"],
            "resolution": plan["resolution"],
            "generation_mode": plan["generation_mode"],
            "pbr": plan["pbr"],
            "file_format": plan["file_format"],
            "estimated_credits": plan["credits"],
            "images": plan["images"],
            "output_path": str(plan["output"]),
            "submitted_at": int(started),
            "cost_reported": False,
        }

    def _generate(self, plan: dict[str, Any], session: Session, started: float) -> ToolResult:
        job_file = jobs.job_path(plan["output"])
        # Reading the record, deciding, and submitting happen under one lock, so two
        # concurrent runs cannot both pay for this output.
        with jobs.submission_lock(job_file) as held:
            if not held:
                return self._failure(
                    "another run is submitting a task for this output right now. If no other run is active, "
                    f"a stopped run left {jobs.lock_path(job_file)} behind: check the job record and the Hi3D "
                    "console, then delete that file",
                    session, started, data={"job_record": str(job_file), "resubmit_blocked": True},
                )
            outcome = self._submit(plan, session, started, job_file)
        if isinstance(outcome, ToolResult):
            return outcome
        if not plan["wait"]:
            return ToolResult(
                success=True,
                data={
                    "provider": "hi3d", "model": plan["model"], "operation": "image_to_3d",
                    "task_id": outcome["task_id"], "status": "submitted", "job_record": str(job_file),
                    "estimated_credits": plan["credits"], "cost_cny": 0.0,
                    "next_step": "call again with task_action 'query' and the same output_path to collect it",
                },
                model=plan["model"],
                duration_seconds=round(time.time() - started, 2),
            )
        return self._wait(plan, session, started, outcome, job_file)

    def _submit(
        self, plan: dict[str, Any], session: Session, started: float, job_file: Path,
    ) -> ToolResult | dict[str, Any]:
        """Send the one paid request. Returns the job record of the new task, or the result that ends the call."""
        open_job = jobs.read_job(job_file)
        if jobs.blocks_resubmit(open_job) and not plan["allow_resubmit"]:
            return self._refuse_resubmit(open_job or {}, job_file, session, started)
        record = self._new_record(plan, open_job, started)
        # Written before the credit-deducting request, so a crash mid-request still leaves a trace.
        jobs.write_job(job_file, record)
        try:
            token = client.submit_token(session)
        except Exception:  # nothing billable was sent, whatever went wrong
            self._withdraw(job_file, record, open_job)
            raise
        try:
            task_id = client.submit_task(plan["fields"], plan["files"], token)
        except SubmitUnconfirmed as exc:
            return self._failure(
                f"{exc}. A task may exist and its credits may be deducted: check the task records in the Hi3D "
                f"console before submitting again. If it exists, collect it with task_action 'query', its "
                f"task_id and the same output_path. Further submissions for this output are blocked by "
                f"{job_file} until you pass allow_resubmit: true",
                session, started, data={"job_record": str(job_file), "submit_unconfirmed": True},
            )
        except Hi3DError:
            self._withdraw(job_file, record, open_job)
            raise
        record = {**record, "status": "submitted", "task_id": task_id}
        try:
            jobs.write_job(job_file, record)
        except OSError as exc:
            # The task exists and is paid for: its id must reach the caller even if the disk refuses it.
            return self._failure(
                f"task {task_id} was created but its job record could not be saved ({type(exc).__name__}). "
                f"Do not submit it again; collect it with task_action 'query', task_id {task_id} and the same "
                "output_path",
                session, started,
                data={"task_id": task_id, "job_record": str(job_file), "estimated_credits": plan["credits"]},
            )
        return record

    @staticmethod
    def _withdraw(job_file: Path, record: dict[str, Any], open_job: dict[str, Any] | None) -> None:
        """Undo the record of a submission that created no task.

        An earlier record that still guards a paid task is put back, so a
        refused resubmission never loses that task's id or its protection.
        """
        if open_job is not None and jobs.blocks_resubmit(open_job):
            jobs.write_job(job_file, open_job)
        else:
            jobs.write_job(job_file, {**record, "status": "rejected"})

    def _refuse_resubmit(
        self, record: dict[str, Any], job_file: Path, session: Session, started: float,
    ) -> ToolResult:
        task_id = record.get("task_id")
        where = (
            f"task {task_id} ({record.get('status')}) is on record; collect it with task_action 'query'"
            if task_id
            else "an earlier submit request for it was sent without a confirmed answer; check the Hi3D console"
        )
        return self._failure(
            f"not submitting a second paid task for this output: {where}. To submit anyway pass "
            f"allow_resubmit: true (job record: {job_file})",
            session, started, data={"task_id": task_id, "job_record": str(job_file), "resubmit_blocked": True},
        )

    def _wait(
        self,
        plan: dict[str, Any],
        session: Session,
        started: float,
        record: dict[str, Any] | None,
        job_file: Path | None,
    ) -> ToolResult:
        task_id = (record or plan)["task_id"]
        try:
            task = client.poll_task(task_id, session, interval=plan["poll_interval"], timeout=plan["timeout"])
        except Hi3DError as exc:
            return self._failure(
                f"{exc}. Its credits were deducted at submission and the task may still finish, so do not "
                "submit it again; collect it with task_action 'query' and the same output_path",
                session, started, data={"task_id": task_id, "job_record": str(job_file) if job_file else None},
            )
        return self._settle(task, plan, session, started, record, job_file)

    def _settle(
        self,
        task: dict[str, Any],
        plan: dict[str, Any],
        session: Session,
        started: float,
        record: dict[str, Any] | None,
        job_file: Path | None,
    ) -> ToolResult:
        """Act on a task in a terminal state: report a failure or collect the result."""
        summary = _task_summary(task, (record or plan)["task_id"])
        if summary["status"] != "success":
            if job_file and record:
                jobs.write_job(job_file, {**record, "status": "failed"})
            reason = safe_text(task.get("failure") or "", *session.secrets)
            return self._failure(
                f"task {summary['task_id']} failed" + (f": {reason}" if reason else "") + "; Hi3D refunds the "
                "credits of a failed task (check the credit records in the console for the refund)",
                session, started, data=summary,
            )
        # Reported once: by the call whose job record first sees the task succeed. Without a
        # record there is no way to know whether an earlier call already reported the charge.
        cost_cny = self._charge_cny(summary, record) if record and not record.get("cost_reported") else 0.0
        billing = {} if record else {"billing_note": _UNTRACKED_BILLING_NOTE}
        try:
            if job_file and record:
                jobs.write_job(job_file, {**record, "status": "success", "cost_reported": True})
            stored = self._collect(task, plan, record)
            manifest = self._write_provenance(summary, stored, plan, record)
        except Exception as exc:  # whatever went wrong, the charge and the task id must be reported
            detail = str(exc) if isinstance(exc, Hi3DError) else type(exc).__name__
            return self._failure(
                f"task {summary['task_id']} succeeded and was paid for, but its result was not stored: {detail}. "
                f"Do not submit it again; collect it with task_action 'query' ({_RESULT_LIFETIME_NOTE})",
                session, started, data={**summary, **billing}, cost_cny=cost_cny,
            )
        if job_file:
            job_file.unlink(missing_ok=True)
        model = str((record or {}).get("model") or "")
        return ToolResult(
            success=True,
            data={**summary, **stored, **billing, "model": model or None, "operation": "image_to_3d",
                  "provenance": str(manifest), "cost_cny": cost_cny},
            artifacts=[*stored["files"], str(manifest)],
            cost_usd=_usd(cost_cny),
            duration_seconds=round(time.time() - started, 2),
            model=model,
        )

    @staticmethod
    def _charge_cny(summary: dict[str, Any], record: dict[str, Any]) -> float:
        """What the task cost: Hi3D's own figure when it gives one, else the price-table estimate."""
        consumed = summary["credits_consumed"]
        estimated = record.get("estimated_credits")
        credits = consumed if consumed is not None else estimated if isinstance(estimated, (int, float)) else 0
        return _cny(credits)

    @staticmethod
    def _collect(task: dict[str, Any], plan: dict[str, Any], record: dict[str, Any] | None) -> dict[str, Any]:
        """Download a succeeded task's result to the output path and check it."""
        if plan["output"] is None:
            raise Hi3DError("no output_path was given")
        # The task does not report its format: an explicit request wins, then the job record.
        asked = plan["file_format"] if plan["format_requested"] else (record or {}).get("file_format")
        file_format = asked if asked in catalog.FORMAT_CODES else plan["file_format"]
        output: Path = plan["output"].with_suffix(f".{file_format}")
        existing = _existing_targets(output)
        if existing and not plan["overwrite"]:
            raise Hi3DError(f"{', '.join(existing)} already exists; pass overwrite: true")
        url = _result_url(task)
        if url is None:
            raise Hi3DError("Hi3D returned no result url")
        host = download.download_host(url)
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_name(f"{output.name}.download.part")
        try:
            size = download.download(url, partial)
            stored = download.store_result(partial, output, file_format)
        finally:
            partial.unlink(missing_ok=True)
        warnings = [
            f"Hi3D delivered the {file_format} result as a zip bundle; it was stored unopened"
        ] if stored["bundled"] else []
        return {**stored, "file_format": file_format, "download_bytes": size, "download_host": host,
                "warnings": warnings}

    @staticmethod
    def _write_provenance(
        summary: dict[str, Any],
        stored: dict[str, Any],
        plan: dict[str, Any],
        record: dict[str, Any] | None,
    ) -> Path:
        source = record or {}
        manifest = Path(stored["output"]).with_name(f"{plan['output'].stem}.provenance.json")
        manifest.write_text(json.dumps({
            "version": "1.0",
            "provider": "hi3d",
            "model": source.get("model"),
            "operation": "image_to_3d",
            "task_id": summary["task_id"],
            "parameters": {
                "resolution": source.get("resolution"),
                "generation_mode": source.get("generation_mode"),
                "pbr": source.get("pbr"),
                "file_format": stored["file_format"],
            },
            "images": source.get("images"),
            "credits_consumed": summary["credits_consumed"],
            "estimated_credits": source.get("estimated_credits"),
            "price_cny_per_credit": catalog.CNY_PER_CREDIT,
            "source_url": _DOCS_URL,
            "output": stored["output"],
            "files": stored["files"],
            "bundled": stored["bundled"],
            "warnings": stored["warnings"],
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        return manifest

    def _query(self, plan: dict[str, Any], session: Session, started: float) -> ToolResult:
        """Read a task; with an output_path, also wait for it and collect its result."""
        job_file, record = _job_for(plan)
        task = client.query_task(plan["task_id"], session)
        state = client.task_state(task)
        if plan["output"] is not None and state in client.TERMINAL_STATES:
            return self._settle(task, plan, session, started, record, job_file)
        if plan["output"] is not None and state in client.ACTIVE_STATES and plan["wait"]:
            return self._wait(plan, session, started, record, job_file)
        return ToolResult(
            success=True,
            data={**_task_summary(task, plan["task_id"]),
                  "error": safe_text(task.get("failure") or "", *session.secrets) or None,
                  "cost_cny": 0.0, "note": _RESULT_LIFETIME_NOTE},
            duration_seconds=round(time.time() - started, 2),
        )
