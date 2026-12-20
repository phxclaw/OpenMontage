"""What Hi3D's image-to-3D endpoint accepts and what it costs.

Every value here is copied from the official open-platform pages (checked
2026-12-20, docs changelog dated 2026-12-01); nothing is inferred:

* models, resolutions, formats, views:
  https://docs.hi3d.cn/en/api/api-reference/list/create-task
* credits and the credit price:
  https://docs.hi3d.cn/en/api/getting-started/pricing
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping


DEFAULT_MODEL = "hi3dv3.0"

# model -> resolutions it accepts, in the order the docs list them.
RESOLUTIONS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "hi3dv3.0": ("2048quality", "2048master", "2048flash"),
    "hitem3dv2.1": ("1536fast", "1536pro"),
    "hitem3dv2.0": ("1536", "1536pro"),
    "hitem3dv1.5": ("512", "1024", "1536", "1536pro"),
    "scene-portraitv2.1": ("1536profast", "1536pro"),
    "scene-portraitv2.0": ("1536pro",),
    "scene-portraitv1.5": ("1536",),
})
# The docs state a default resolution only for hi3dv3.0.
DEFAULT_RESOLUTIONS: Mapping[str, str] = MappingProxyType({"hi3dv3.0": "2048quality"})
# "2048flash currently supports one image only."
SINGLE_IMAGE_ONLY_RESOLUTIONS = frozenset({"2048flash"})

# (model, resolution) -> credits for (geometry, texture, PBR). None: PBR unsupported.
CREDITS: Mapping[tuple[str, str], tuple[int, int, int | None]] = MappingProxyType({
    ("hi3dv3.0", "2048flash"): (5, 5, 5),
    ("hi3dv3.0", "2048quality"): (30, 10, 5),
    ("hi3dv3.0", "2048master"): (130, 10, 5),
    ("hitem3dv2.1", "1536fast"): (10, 10, 5),
    ("hitem3dv2.1", "1536pro"): (30, 10, 5),
    ("hitem3dv2.0", "1536"): (20, 10, 5),
    ("hitem3dv2.0", "1536pro"): (30, 10, 5),
    ("hitem3dv1.5", "512"): (5, 10, None),
    ("hitem3dv1.5", "1024"): (10, 10, None),
    ("hitem3dv1.5", "1536"): (20, 10, None),
    ("hitem3dv1.5", "1536pro"): (30, 10, None),
    ("scene-portraitv2.1", "1536profast"): (10, 10, 5),
    ("scene-portraitv2.1", "1536pro"): (30, 10, 5),
    ("scene-portraitv2.0", "1536pro"): (30, 10, 5),
    ("scene-portraitv1.5", "1536"): (20, 10, None),
})
# Published for the China site (api.hitem3d.cn). Other regions bill in their own currency.
CNY_PER_CREDIT = 0.14

# generation_mode -> request_type. Type 2 (texture an existing mesh) is not offered here.
REQUEST_TYPES: Mapping[str, int] = MappingProxyType({"geometry_and_texture": 3, "geometry": 1})
DEFAULT_MODE = "geometry_and_texture"

# file_format -> the ``format`` code.
FORMAT_CODES: Mapping[str, int] = MappingProxyType({"obj": 1, "glb": 2, "stl": 3, "fbx": 4, "usdz": 5, "3mf": 6})
DEFAULT_FILE_FORMAT = "glb"

# Order of ``multi_images`` parts and of the positions in ``multi_images_bit``.
VIEWS = ("front", "back", "left", "right")
MIN_VIEWS = 2

MIN_FACES = 100_000
MAX_FACES = 5_000_000


def supports_pbr(model: str) -> bool:
    """True for the v2.0, v2.1 and v3.0 models, which also accept ``shading``."""
    return all(credits[2] is not None for (name, _), credits in CREDITS.items() if name == model)


def credits(model: str, resolution: str, mode: str, pbr: bool) -> int:
    """Credits one task costs. ``pbr`` counts only with texture, on a model that has it."""
    geometry, texture, pbr_credits = CREDITS[(model, resolution)]
    if mode == "geometry":
        return geometry
    return geometry + texture + ((pbr_credits or 0) if pbr else 0)
