"""Build and validate the HappyWan ``video-synthesis`` request body.

Every rule here comes from the official API reference (verified 2026-12-15).
Validation is local and free: a request that would be rejected - or would bill
for something the caller did not intend - never reaches the paid endpoint.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from tools._dashscope_happywan import media

MODEL_VARIANTS = {
    "standard": "happywan",
    "prime": "happywan-prime",
    "prime-us": "happywan-prime-us",
}
MODEL_IDS = tuple(MODEL_VARIANTS.values())
DEFAULT_VARIANT = "standard"

OPERATIONS = (
    "text_to_video",
    "image_to_video",
    "reference_to_video",
    "video_edit",
    "video_extend",
)
# operation -> parameters.reference_task_type
_TASK_TYPES = {
    "text_to_video": "auto",
    "image_to_video": "auto",
    "reference_to_video": "reference",
    "video_edit": "edit",
    "video_extend": "extend",
}

RESOLUTIONS = ("480P", "720P", "1080P")
RATIOS = ("adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
OUTPUT_FORMATS = ("mp4", "mov")
MIN_DURATION = 2
MAX_DURATION = 45
SMART_DURATION = -1
MAX_PROMPT_CHARS = 25000
MAX_REFERENCE_IMAGES = 50
MAX_REFERENCE_VIDEOS = 10
MAX_REFERENCE_AUDIOS = 10

# OpenMontage defaults. The API defaults (1080P, smart duration) are the most
# expensive choices, so an unspecified request stays small and predictable.
DEFAULT_RESOLUTION = "720P"
DEFAULT_RATIO = "adaptive"
DEFAULT_DURATION = 5

_FIRST_FRAME_KEYS = (
    "reference_image_url",
    "reference_image_path",
    "image_url",
    "image_path",
)
_LAST_FRAME_KEYS = ("end_image_url", "end_image_path")
_REFERENCE_KEYS = {
    "image": (
        "reference_image_urls",
        "reference_image_paths",
        "reference_image_url",
        "reference_image_path",
    ),
    "video": (
        "reference_video_urls",
        "reference_video_paths",
        "reference_video_url",
        "reference_video_path",
    ),
    "audio": (
        "reference_audio_urls",
        "reference_audio_paths",
        "reference_audio_url",
        "reference_audio_path",
    ),
}
_REFERENCE_LIMITS = {
    "image": MAX_REFERENCE_IMAGES,
    "video": MAX_REFERENCE_VIDEOS,
    "audio": MAX_REFERENCE_AUDIOS,
}


@dataclass(frozen=True)
class BuiltRequest:
    """A validated request plus the facts the caller needs about it."""

    payload: dict[str, Any]
    operation: str
    model: str
    uses_oss_url: bool
    media_counts: dict[str, int]
    reference_video_seconds: float | None


def resolve_model(inputs: Mapping[str, Any]) -> str:
    """Resolve ``model`` / ``model_variant`` to an official model name."""
    variant = inputs.get("model_variant")
    model = inputs.get("model")
    if any(
        value is not None and not isinstance(value, str) for value in (variant, model)
    ):
        raise ValueError("model and model_variant must be strings")
    if variant is not None and variant not in MODEL_VARIANTS:
        raise ValueError(
            f"model_variant must be one of: {', '.join(MODEL_VARIANTS)}"
        )
    if model is None:
        return MODEL_VARIANTS[variant or DEFAULT_VARIANT]
    if model not in MODEL_IDS:
        raise ValueError(f"model must be one of: {', '.join(MODEL_IDS)}")
    if variant is not None and MODEL_VARIANTS[variant] != model:
        raise ValueError("model and model_variant select different models")
    return model


def resolve_operation(inputs: Mapping[str, Any]) -> str:
    operation = inputs.get("operation")
    if operation is None:
        if _present(inputs, _FIRST_FRAME_KEYS + _LAST_FRAME_KEYS):
            return "image_to_video"
        if any(_present(inputs, keys) for keys in _REFERENCE_KEYS.values()):
            return "reference_to_video"
        return "text_to_video"
    if operation not in OPERATIONS:
        raise ValueError(f"operation must be one of: {', '.join(OPERATIONS)}")
    return operation


def resolve_resolution(inputs: Mapping[str, Any]) -> str:
    """The output resolution tier (480P / 720P / 1080P) a request asks for."""
    resolution = str(inputs.get("resolution") or DEFAULT_RESOLUTION).upper()
    if resolution not in RESOLUTIONS:
        raise ValueError("resolution must be 480p, 720p or 1080p")
    return resolution


def parse_duration(value: Any, *, default: int) -> int:
    """Whole seconds in [2, 45], or -1 / 'auto' for smart duration."""
    if value is None:
        return default
    if value == "auto":
        return SMART_DURATION
    message = (
        f"duration must be a whole number of seconds from {MIN_DURATION} to "
        f"{MAX_DURATION}, or -1 / 'auto' for smart duration"
    )
    if isinstance(value, bool):
        raise ValueError(message)
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError as exc:
            raise ValueError(message) from exc
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(message)
        value = int(value)
    if not isinstance(value, int):
        raise ValueError(message)
    if value != SMART_DURATION and not MIN_DURATION <= value <= MAX_DURATION:
        raise ValueError(message)
    return value


def reference_video_seconds(
    inputs: Mapping[str, Any], video_count: int
) -> float | None:
    """Validated total of caller-declared reference video durations."""
    declared = inputs.get("reference_video_durations")
    if not declared:
        return None
    if isinstance(declared, (str, bytes)) or len(declared) != video_count:
        raise ValueError(
            "reference_video_durations must match the number of reference videos"
        )
    seconds = [_number(value, "reference_video_durations") for value in declared]
    if any(
        not media.MIN_CLIP_SECONDS <= value <= media.MAX_CLIP_SECONDS
        for value in seconds
    ):
        raise ValueError("each reference video must be 2 to 45 seconds long")
    total = sum(seconds)
    if total > media.MAX_CLIP_SECONDS:
        raise ValueError("reference videos together must not exceed 45 seconds")
    return total


def collect_references(inputs: Mapping[str, Any], kind: str) -> list[str]:
    """Ordered references of one kind: list keys first, then singular keys."""
    refs: list[str] = []
    for key in _REFERENCE_KEYS[kind]:
        value = inputs.get(key)
        if not value:
            continue
        if isinstance(value, (list, tuple)):
            refs = [*refs, *value]
        else:
            refs = [*refs, value]
    return refs


def build_request(inputs: Mapping[str, Any]) -> BuiltRequest:
    """Validate ``inputs`` and return the request body. Never mutates ``inputs``."""
    operation = resolve_operation(inputs)
    model = resolve_model(inputs)
    prompt = _prompt(inputs)
    media_items = _media_items(inputs, operation)
    if operation == "text_to_video" and not prompt:
        raise ValueError("prompt is required for text_to_video")
    if not prompt and not media_items:
        raise ValueError("either prompt or media is required")

    urls = [item["url"] for item in media_items]
    media.check_inline_total(urls)
    counts = {
        media_type: sum(1 for item in media_items if item["type"] == media_type)
        for media_type in dict.fromkeys(item["type"] for item in media_items)
    }
    request_input: dict[str, Any] = {
        **({"prompt": prompt} if prompt else {}),
        **({"media": media_items} if media_items else {}),
    }
    return BuiltRequest(
        payload={
            "model": model,
            "input": request_input,
            "parameters": _parameters(inputs, operation),
        },
        operation=operation,
        model=model,
        uses_oss_url=any(media.is_oss_url(url) for url in urls),
        media_counts=counts,
        reference_video_seconds=reference_video_seconds(
            inputs, counts.get("reference_video", 0)
        ),
    )


def _present(inputs: Mapping[str, Any], keys: tuple[str, ...]) -> bool:
    return any(inputs.get(key) for key in keys)


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must contain numbers")
    return float(value)


def _prompt(inputs: Mapping[str, Any]) -> str:
    raw = inputs.get("prompt")
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError("prompt must be a string")
    prompt = raw.strip()
    if raw and not prompt:
        raise ValueError("prompt must not be blank")
    if len(prompt) > MAX_PROMPT_CHARS:
        # The API silently truncates; failing here keeps the brief intact.
        raise ValueError(f"prompt must be at most {MAX_PROMPT_CHARS} characters")
    return prompt


def _single(inputs: Mapping[str, Any], keys: tuple[str, ...], label: str) -> Any:
    values = [inputs[key] for key in keys if inputs.get(key)]
    if len(values) > 1:
        raise ValueError(f"provide only one {label} ({', '.join(keys)})")
    return values[0] if values else None


def _media_items(inputs: Mapping[str, Any], operation: str) -> list[dict[str, str]]:
    if operation == "image_to_video":
        return _frame_items(inputs)

    if _present(inputs, _LAST_FRAME_KEYS):
        raise ValueError(
            "first/last frames cannot be combined with reference media; "
            "use operation=image_to_video for frames"
        )
    if _present(inputs, ("image_url", "image_path")):
        # Dropping it silently would bill a request the caller did not intend.
        raise ValueError(
            "image_url/image_path are first-frame inputs; use "
            "operation=image_to_video, or reference_image_urls for references"
        )
    references = {kind: collect_references(inputs, kind) for kind in _REFERENCE_KEYS}
    if operation == "text_to_video":
        if any(references.values()):
            raise ValueError(
                "text_to_video does not accept media; use image_to_video or "
                "reference_to_video"
            )
        return []

    for kind, refs in references.items():
        if len(refs) > _REFERENCE_LIMITS[kind]:
            raise ValueError(
                f"at most {_REFERENCE_LIMITS[kind]} reference {kind} items are allowed"
            )
    if operation == "reference_to_video" and not any(references.values()):
        raise ValueError(
            "reference_to_video requires at least one reference image, video or audio"
        )
    if operation in {"video_edit", "video_extend"} and not references["video"]:
        raise ValueError(f"{operation} requires at least one reference video")
    if operation == "video_extend" and (references["image"] or references["audio"]):
        raise ValueError("video_extend accepts only reference video")

    return _resolve_items(
        [
            (f"reference_{kind}", kind, ref)
            for kind in ("image", "video", "audio")
            for ref in references[kind]
        ]
    )


def _resolve_items(specs: list[tuple[str, str, Any]]) -> list[dict[str, str]]:
    """Resolve media one by one, enforcing the inline guard as files load."""
    items: list[dict[str, str]] = []
    for media_type, kind, ref in specs:
        items = [*items, {"type": media_type, "url": media.resolve_media_url(kind, ref)}]
        media.check_inline_total([item["url"] for item in items])
    return items


def _frame_items(inputs: Mapping[str, Any]) -> list[dict[str, str]]:
    plural = tuple(
        key
        for keys in _REFERENCE_KEYS.values()
        for key in keys
        if key not in _FIRST_FRAME_KEYS
    )
    if _present(inputs, plural):
        raise ValueError(
            "first/last frames cannot be combined with reference media; "
            "use operation=reference_to_video for references"
        )
    first = _single(inputs, _FIRST_FRAME_KEYS, "first frame")
    last = _single(inputs, _LAST_FRAME_KEYS, "last frame")
    if first is None and last is None:
        raise ValueError("image_to_video requires a first or last frame image")
    frames = (("first_frame", first), ("last_frame", last))
    return _resolve_items(
        [(frame_type, "image", ref) for frame_type, ref in frames if ref is not None]
    )


def _bool(inputs: Mapping[str, Any], key: str, default: bool) -> bool:
    value = inputs.get(key)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be true or false")
    return value


def _parameters(inputs: Mapping[str, Any], operation: str) -> dict[str, Any]:
    resolution = resolve_resolution(inputs)

    adaptive_only = operation in {"video_edit", "video_extend"}
    ratio = inputs.get("aspect_ratio") or DEFAULT_RATIO
    if ratio not in RATIOS:
        raise ValueError(f"aspect_ratio must be one of: {', '.join(RATIOS)}")
    if adaptive_only and ratio != "adaptive":
        raise ValueError(f"{operation} requires aspect_ratio=adaptive")

    smart_default = operation in {"video_edit", "video_extend"}
    duration = parse_duration(
        inputs.get("duration"),
        default=SMART_DURATION if smart_default else DEFAULT_DURATION,
    )
    if operation == "video_edit" and duration != SMART_DURATION:
        raise ValueError("video_edit requires duration=-1 (the API decides)")

    audio_key = "audio" if inputs.get("audio") is not None else "generate_audio"
    output_format = inputs.get("output_format")
    if output_format is not None and output_format not in OUTPUT_FORMATS:
        raise ValueError("output_format must be mp4 or mov")

    return {
        "reference_task_type": _TASK_TYPES[operation],
        "resolution": resolution,
        "ratio": ratio,
        "duration": duration,
        "audio": _bool(inputs, audio_key, True),
        "watermark": _bool(inputs, "watermark", False),
        **(
            {"return_last_frame": True}
            if _bool(inputs, "return_last_frame", False)
            else {}
        ),
        **({"output_format": output_format} if output_format else {}),
    }
