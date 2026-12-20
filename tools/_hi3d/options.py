"""Validate the model options of a Hi3D generation and turn them into form fields.

Everything is checked against the documented table in ``catalog`` before any
request is made, so a call that Hi3D would refuse never reaches it.
"""

from __future__ import annotations

from typing import Any

from tools._hi3d import catalog
from tools._hi3d.client import Hi3DError


MODES = tuple(catalog.REQUEST_TYPES)
MODELS = tuple(catalog.RESOLUTIONS)


def choice(inputs: dict[str, Any], name: str, allowed: tuple[str, ...], default: str) -> str:
    value = str(inputs.get(name) or default).strip().lower()
    if value not in allowed:
        raise Hi3DError(f"{name} must be one of {', '.join(allowed)}; got {inputs.get(name)!r}")
    return value


def number(inputs: dict[str, Any], name: str, default: float, low: float, high: float) -> float:
    value = inputs.get(name, default)
    if isinstance(value, bool):
        raise Hi3DError(f"{name} must be a number between {low:g} and {high:g}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise Hi3DError(f"{name} must be a number between {low:g} and {high:g}") from exc
    if not low <= parsed <= high:
        raise Hi3DError(f"{name} must be between {low:g} and {high:g}")
    return parsed


def flag(inputs: dict[str, Any], name: str, default: bool) -> bool:
    """A strict boolean: the string "false" must not silently switch a paid option on."""
    value = inputs.get(name)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise Hi3DError(f"{name} must be true or false")
    return value


def resolution_for(inputs: dict[str, Any], model: str) -> str:
    allowed = catalog.RESOLUTIONS[model]
    default = catalog.DEFAULT_RESOLUTIONS.get(model)
    if not inputs.get("resolution") and default is None:
        raise Hi3DError(f"resolution is required for {model}; choose one of {', '.join(allowed)}")
    value = str(inputs.get("resolution") or default).strip().lower()
    if value not in allowed:
        raise Hi3DError(f"resolution for {model} must be one of {', '.join(allowed)}; got {inputs.get('resolution')!r}")
    return value


def pbr_flag(inputs: dict[str, Any], model: str, mode: str) -> bool:
    """Whether PBR maps are requested. On by default wherever Hi3D offers them."""
    available = mode != "geometry" and catalog.supports_pbr(model)
    wanted = flag(inputs, "pbr", available)
    if wanted and not available:
        reason = "generation_mode is geometry" if mode == "geometry" else f"{model} does not support it"
        raise Hi3DError(f"pbr cannot be true: {reason}")
    return wanted


def face_count(inputs: dict[str, Any]) -> int | None:
    if inputs.get("face_count") is None:
        return None
    value = number(inputs, "face_count", 0, catalog.MIN_FACES, catalog.MAX_FACES)
    if value != int(value):
        raise Hi3DError("face_count must be a whole number")
    return int(value)


def delight_strength(inputs: dict[str, Any], model: str) -> str | None:
    """``shading``: 0.0-1.0 in tenths, on the models that have it. Sent only when asked for."""
    if inputs.get("delight_strength") is None:
        return None
    if not catalog.supports_pbr(model):
        raise Hi3DError(f"delight_strength is not supported by {model}")
    value = number(inputs, "delight_strength", 0.5, 0.0, 1.0)
    if abs(value * 10 - round(value * 10)) > 1e-9:
        raise Hi3DError("delight_strength must be a multiple of 0.1")
    return f"{value:.1f}"


def model_options(inputs: dict[str, Any]) -> dict[str, Any]:
    """The model options of a generation, validated against the documented table."""
    model = choice(inputs, "model", MODELS, catalog.DEFAULT_MODEL)
    mode = choice(inputs, "generation_mode", MODES, catalog.DEFAULT_MODE)
    resolution = resolution_for(inputs, model)
    pbr = pbr_flag(inputs, model, mode)
    return {
        "model": model,
        "generation_mode": mode,
        "resolution": resolution,
        "pbr": pbr,
        "credits": catalog.credits(model, resolution, mode, pbr),
    }


def form_fields(plan: dict[str, Any], views_bit: str | None) -> dict[str, str]:
    """The text parts of the multipart submit request. Every value is sent explicitly."""
    fields = {
        "request_type": str(catalog.REQUEST_TYPES[plan["generation_mode"]]),
        "model": plan["model"],
        "resolution": plan["resolution"],
        "format": str(catalog.FORMAT_CODES[plan["file_format"]]),
        "rmbg": "1" if plan["remove_background"] else "0",
    }
    if plan["generation_mode"] != "geometry" and catalog.supports_pbr(plan["model"]):
        fields = {**fields, "pbr": "1" if plan["pbr"] else "0"}
    optional = {"face": plan["face_count"], "shading": plan["delight_strength"], "multi_images_bit": views_bit}
    return {**fields, **{name: str(value) for name, value in optional.items() if value is not None}}
