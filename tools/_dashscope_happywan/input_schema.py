"""JSON Schema for ``happywan_dashscope_video`` inputs.

Deliberate omissions that keep existing routing unchanged:

* ``model`` has no ``enum`` - an enum would make ``{"model": "happywan"}``
  ambiguous with ``happywan_fal_video`` in ``video_selector``. Pick this
  adapter with ``preferred_tool`` and choose the model with ``model_variant``.
* there is no ``image_url`` property - ``video_selector`` uploads local images
  to fal for tools that expose it; this adapter inlines them itself.
"""

from __future__ import annotations

from typing import Any

from tools._dashscope_happywan.pricing import RATE_FIELD
from tools._dashscope_happywan.request import (
    MODEL_IDS,
    MODEL_VARIANTS,
    OPERATIONS,
    OUTPUT_FORMATS,
    RATIOS,
)

_URL_OR_PATH = (
    "Each item is a public http(s) URL, an oss:// temporary URL, a Base64 "
    "Data URI, or a local file path (inlined as a Data URI)."
)
_STRING_LIST = {"type": "array", "items": {"type": "string"}}

INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "task_action": {
            "type": "string",
            "enum": ["generate", "create", "query"],
            "default": "generate",
            "description": (
                "generate = create, poll and download; create = submit only; "
                "query = check (and, with output_path, download) an existing task."
            ),
        },
        "task_id": {
            "type": "string",
            "description": "Required for task_action=query. Valid for 24 hours.",
        },
        "prompt": {
            "type": "string",
            "maxLength": 25000,
            "description": (
                "Chinese or English. Required for text_to_video; otherwise "
                "prompt or media is required. Refer to references as 图 1 / "
                "视频 1 / 音频 1, numbered per type in list order."
            ),
        },
        "operation": {
            "type": "string",
            "enum": list(OPERATIONS),
            "description": (
                "Inferred when omitted: a first/last frame selects "
                "image_to_video, reference media selects reference_to_video, "
                "otherwise text_to_video."
            ),
        },
        "model_variant": {
            "type": "string",
            "enum": list(MODEL_VARIANTS),
            "default": "standard",
            "description": (
                "standard = happywan; prime = happywan-prime (faster, same "
                "capabilities); prime-us = happywan-prime-us."
            ),
        },
        "model": {
            "type": "string",
            "description": (
                "Optional exact official model name instead of model_variant: "
                + ", ".join(MODEL_IDS)
                + "."
            ),
        },
        "duration": {
            "description": (
                "Whole seconds 2-45, or -1 / 'auto' for smart duration (the "
                "model picks 2-45 s). Default 5; video_edit must use -1."
            ),
            "default": 5,
        },
        "resolution": {
            "type": "string",
            "enum": ["480p", "720p", "1080p"],
            "default": "720p",
        },
        "aspect_ratio": {
            "type": "string",
            "enum": list(RATIOS),
            "default": "adaptive",
            "description": "video_edit and video_extend require adaptive.",
        },
        "audio": {
            "type": "boolean",
            "default": True,
            "description": "Include an audio track. Same price on or off.",
        },
        "generate_audio": {
            "type": "boolean",
            "description": "Alias of audio (selector convention).",
        },
        "watermark": {"type": "boolean", "default": False},
        "return_last_frame": {
            "type": "boolean",
            "default": False,
            "description": "Also save <output stem>_last_frame.jpg.",
        },
        "output_format": {
            "type": "string",
            "enum": list(OUTPUT_FORMATS),
            "default": "mp4",
        },
        "reference_image_url": {
            "type": "string",
            "description": "image_to_video: the first frame (URL or Data URI).",
        },
        "reference_image_path": {
            "type": "string",
            "description": "image_to_video: the first frame as a local file.",
        },
        "end_image_url": {
            "type": "string",
            "description": "image_to_video: the last frame (URL or Data URI).",
        },
        "end_image_path": {
            "type": "string",
            "description": "image_to_video: the last frame as a local file.",
        },
        "reference_image_urls": {
            **_STRING_LIST,
            "maxItems": 50,
            "description": "Reference images (max 50). " + _URL_OR_PATH,
        },
        "reference_image_paths": {
            **_STRING_LIST,
            "maxItems": 50,
            "description": "Appended after reference_image_urls. " + _URL_OR_PATH,
        },
        "reference_video_url": {"type": "string"},
        "reference_video_urls": {
            **_STRING_LIST,
            "maxItems": 10,
            "description": (
                "Reference videos (max 10, each 2-45 s, 45 s in total): "
                "public http(s) or oss:// URLs only. Local video and Base64 "
                "are not accepted by the API. Reference seconds are billed."
            ),
        },
        "reference_video_durations": {
            "type": "array",
            "items": {"type": "number", "minimum": 2, "maximum": 45},
            "description": (
                "Optional seconds per reference video, for limit checks and a "
                "tighter cost estimate."
            ),
        },
        "reference_audio_url": {"type": "string"},
        "reference_audio_path": {"type": "string"},
        "reference_audio_urls": {
            **_STRING_LIST,
            "maxItems": 10,
            "description": "Reference audio, wav/mp3 (max 10). " + _URL_OR_PATH,
        },
        "reference_audio_paths": {
            **_STRING_LIST,
            "maxItems": 10,
            "description": "Appended after reference_audio_urls. " + _URL_OR_PATH,
        },
        RATE_FIELD: {
            "type": "number",
            "exclusiveMinimum": 0,
            "description": (
                "Optional override: your own USD rate per billed video "
                "second (rate x usage.duration). Without it the published "
                "cn-beijing CNY tariff for happywan / happywan-prime is "
                "applied automatically; any other region or model is "
                "reported as unquoted."
            ),
        },
        "poll_interval_seconds": {
            "type": "number",
            "minimum": 0,
            "maximum": 60,
            "default": 15,
        },
        "timeout_seconds": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 1800,
        },
        "output_path": {
            "type": "string",
            "description": "Must end in .mp4 (or .mov with output_format=mov).",
        },
    },
}
