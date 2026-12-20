"""Contracts for the Hi3D image-to-3D tool. Every Hi3D call is mocked; nothing is billed."""

from __future__ import annotations

import io
import ipaddress
import json
import struct
import zipfile
from pathlib import Path

import jsonschema
import pytest
import requests
from PIL import Image

from tools._hi3d import catalog, client, download, images, jobs
from tools.base_tool import ToolStatus
from tools.graphics.hi3d_3d import Hi3D3D
from tools.tool_registry import ToolRegistry


ACCESS_KEY = "ak-test-0123456789"
SECRET_KEY = "sk-test-secret-abcdefghij"
API = "https://api.hitem3d.cn/open-api/v1"
TOKEN_URL = f"{API}/auth/token"
SUBMIT_URL = f"{API}/submit-task"
QUERY_URL = f"{API}/query-task"
SIGNATURE = "Signature=s3cr3tsig"
RESULT_URL = f"https://cdn.hitem3d.cn/results/model.glb?{SIGNATURE}&Expires=3600"
COVER_URL = f"https://cdn.hitem3d.cn/results/cover.png?{SIGNATURE}"
TASK_ID = "task-20261220-abcde"


def _glb(payload: bytes = b"mesh-bytes") -> bytes:
    """A minimal, structurally valid binary glTF 2.0 file."""
    document = json.dumps({"asset": {"version": "2.0"}}).encode()
    document += b" " * (-len(document) % 4)
    body = struct.pack("<I4s", len(document), b"JSON") + document
    binary = payload + b"\x00" * (-len(payload) % 4)
    body += struct.pack("<I4s", len(binary), b"BIN\x00") + binary
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


GLB = _glb()


def _image_bytes(size=(512, 512), fmt="PNG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 120, 40)).save(buffer, format=fmt)
    return buffer.getvalue()


def _zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, data in members.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


def _ok(data) -> dict:
    return {"code": 200, "data": data, "msg": "success"}


def _task(state="success", *, credits=45, url=RESULT_URL) -> dict:
    """A query answer, shaped like the examples in the official query-task page."""
    data = {"task_id": TASK_ID, "state": state}
    if state == "success":
        data = {**data, "credits_consumed": credits, "id": "result-1", "url": url, "cover_url": COVER_URL}
    if state == "failed":
        data = {**data, "credits_consumed": 0}
    return _ok(data)


class _Response:
    def __init__(self, payload=None, status_code=200, content=b"", headers=None):
        self._payload = payload
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload

    def iter_content(self, chunk_size=1):
        for start in range(0, len(self.content), chunk_size):
            yield self.content[start:start + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _Clock:
    """Stands in for ``time`` inside the client: sleeping only moves the clock."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _answer(item):
    if isinstance(item, Exception):
        raise item
    return item if isinstance(item, _Response) else _Response(item)


class _Hi3D:
    """A scripted Hi3D: records every request and answers from queues."""

    def __init__(self, monkeypatch, *, tokens=None, submit=None, tasks=None, downloads=None,
                 keys=(ACCESS_KEY, SECRET_KEY)):
        self.token_requests: list[dict] = []
        self.submits: list[dict] = []
        self.task_reads: list[dict] = []
        self.downloads: list[tuple[str, dict]] = []
        self.issued: list[str] = []
        self.clock = _Clock()
        self._tokens = list(tokens or [])
        self._submit = submit or (lambda: _Response(_ok({"task_id": TASK_ID})))
        self._tasks = list(tasks or [_task()])
        self._downloads = downloads if downloads is not None else {RESULT_URL: _Response(content=GLB)}
        for name, value in zip(("HI3D_ACCESS_KEY", "HI3D_SECRET_KEY"), keys):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        for name in ("HI3D_BASE_URL", "HI3D_CNY_PER_USD"):
            monkeypatch.delenv(name, raising=False)
        self.dns: dict[str, str] = {}
        monkeypatch.setattr(client, "time", self.clock)
        monkeypatch.setattr(download.socket, "getaddrinfo", self._resolve)
        monkeypatch.setattr(requests, "post", self._on_post)
        monkeypatch.setattr(requests, "get", self._on_get)

    @property
    def requests_sent(self) -> int:
        return len(self.token_requests) + len(self.submits) + len(self.task_reads) + len(self.downloads)

    def _resolve(self, host, port, *args, **kwargs):
        """Offline DNS: IP literals resolve to themselves, names to a public address unless scripted."""
        try:
            address = str(ipaddress.ip_address(host))
        except ValueError:
            address = self.dns.get(host, "93.184.216.34")
        return [(2, 1, 6, "", (address, port))]

    def _on_post(self, url, headers=None, auth=None, data=None, files=None, json=None, timeout=None,
                 allow_redirects=True):
        assert timeout, "every request must carry a timeout"
        assert allow_redirects is False, "a credentialed request must never follow a redirect"
        if url.endswith("/auth/token"):
            self.token_requests.append({"url": url, "auth": auth, "headers": headers})
            assert headers == {"Content-Type": "application/json"}
            assert data is None and files is None and json is None
            if self._tokens:
                return _answer(self._tokens.pop(0))
            token = f"access-token-{len(self.issued) + 1}-zyxwvu"
            self.issued.append(token)
            return _Response({"code": 200, "message": "success",
                              "data": {"accessToken": token, "tokenType": "Bearer", "nonce": "n-1"}})
        assert url.endswith("/submit-task")
        assert json is None, "the submit request is multipart, not JSON"
        self.submits.append({"url": url, "headers": headers, "data": data, "files": files})
        return self._submit()

    def _on_get(self, url, headers=None, params=None, timeout=None, stream=False, allow_redirects=True):
        assert timeout, "every request must carry a timeout"
        if url.endswith("/query-task"):
            assert allow_redirects is False, "a credentialed request must never follow a redirect"
            self.task_reads.append({"url": url, "headers": headers, "params": params})
            item = self._tasks.pop(0) if len(self._tasks) > 1 else self._tasks[0]
            return _answer(item)
        self.downloads.append((url, {"headers": headers, "allow_redirects": allow_redirects, "stream": stream}))
        return _answer(self._downloads[url])


@pytest.fixture
def image(tmp_path) -> Path:
    path = tmp_path / "concept.png"
    path.write_bytes(_image_bytes())
    return path


def _run(tmp_path, image, **inputs):
    return Hi3D3D().execute({"image_path": str(image), "output_path": str(tmp_path / "out" / "hero"), **inputs})


def _job(tmp_path) -> Path:
    return tmp_path / "out" / "hero.hi3d-job.json"


def _everything(result) -> str:
    return json.dumps({"data": result.data, "error": result.error, "artifacts": result.artifacts}, default=str)


# --- discovery, status, schema -------------------------------------------------


def test_registry_discovers_hi3d_as_3d_asset_generation_only():
    registry = ToolRegistry()
    registry.discover("tools")
    assert "hi3d_3d" in {tool.name for tool in registry.get_by_capability("3d_asset_generation")}
    assert "hi3d_3d" not in {tool.name for tool in registry.get_by_capability("video_generation")}
    info = registry.get("hi3d_3d").get_info()
    assert info["provider"] == "hi3d"
    assert info["capability"] == "3d_asset_generation"
    assert info["dependencies"] == ["env:HI3D_ACCESS_KEY", "env:HI3D_SECRET_KEY"]
    assert "HI3D_ACCESS_KEY" in info["install_instructions"] and "HI3D_SECRET_KEY" in info["install_instructions"]


@pytest.mark.parametrize(
    "access,secret,expected",
    [
        (None, None, ToolStatus.UNAVAILABLE),
        (ACCESS_KEY, None, ToolStatus.UNAVAILABLE),
        (None, SECRET_KEY, ToolStatus.UNAVAILABLE),
        (ACCESS_KEY, "  ", ToolStatus.UNAVAILABLE),
        ("has:colon", SECRET_KEY, ToolStatus.UNAVAILABLE),
        (ACCESS_KEY, SECRET_KEY, ToolStatus.AVAILABLE),
    ],
)
def test_status_needs_both_keys(monkeypatch, access, secret, expected):
    for name, value in (("HI3D_ACCESS_KEY", access), ("HI3D_SECRET_KEY", secret)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert Hi3D3D().get_status() == expected


def test_published_schema_matches_the_tool_contract():
    schema = json.loads(Path("schemas/tools/hi3d_3d.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    tool_properties = Hi3D3D.input_schema["properties"]
    assert set(schema["properties"]) == set(tool_properties)
    for name in ("task_action", "model", "resolution", "generation_mode", "file_format"):
        assert schema["properties"][name]["enum"] == tool_properties[name]["enum"]
    assert set(schema["properties"]["view_image_paths"]["properties"]) == {"front", "back", "left", "right"}
    assert tool_properties["file_format"]["default"] == "glb"
    assert tool_properties["model"]["default"] == "hi3dv3.0"
    jsonschema.validate({"image_path": "a.png", "output_path": "a.glb", "file_format": "3mf"}, schema)
    jsonschema.validate({"view_image_paths": {"front": "f.png", "left": "l.png"}, "output_path": "a"}, schema)
    for bad in ({"file_format": "usd"}, {"model": "hi3dv4.0"}, {"view_image_paths": {"left": "l.png"}},
                {"view_image_paths": {"front": "f.png", "top": "t.png"}}, {"prompt": "a robot"}):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(bad, schema)


def test_catalog_is_the_documented_model_table():
    """Model ids, resolutions and format codes exactly as the official create-task page lists them."""
    assert catalog.DEFAULT_MODEL == "hi3dv3.0"
    assert dict(catalog.RESOLUTIONS) == {
        "hi3dv3.0": ("2048quality", "2048master", "2048flash"),
        "hitem3dv2.1": ("1536fast", "1536pro"),
        "hitem3dv2.0": ("1536", "1536pro"),
        "hitem3dv1.5": ("512", "1024", "1536", "1536pro"),
        "scene-portraitv2.1": ("1536profast", "1536pro"),
        "scene-portraitv2.0": ("1536pro",),
        "scene-portraitv1.5": ("1536",),
    }
    assert dict(catalog.FORMAT_CODES) == {"obj": 1, "glb": 2, "stl": 3, "fbx": 4, "usdz": 5, "3mf": 6}
    assert dict(catalog.REQUEST_TYPES) == {"geometry_and_texture": 3, "geometry": 1}
    assert set(catalog.CREDITS) == {(model, res) for model, values in catalog.RESOLUTIONS.items() for res in values}
    assert [model for model in catalog.RESOLUTIONS if not catalog.supports_pbr(model)] == [
        "hitem3dv1.5", "scene-portraitv1.5",
    ]


def test_tool_never_retries_automatically():
    assert Hi3D3D.retry_policy.max_retries == 0


# --- pricing ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "model,resolution,total_credits,list_price_cny",
    [
        ("hi3dv3.0", "2048flash", 15, 2.10),
        ("hi3dv3.0", "2048quality", 45, 6.30),
        ("hi3dv3.0", "2048master", 145, 20.30),
        ("hitem3dv2.1", "1536fast", 25, 3.50),
        ("hitem3dv2.1", "1536pro", 45, 6.30),
        ("hitem3dv2.0", "1536", 35, 4.90),
        ("hitem3dv2.0", "1536pro", 45, 6.30),
        ("hitem3dv1.5", "512", 15, 2.10),
        ("hitem3dv1.5", "1024", 20, 2.80),
        ("hitem3dv1.5", "1536", 30, 4.20),
        ("hitem3dv1.5", "1536pro", 40, 5.60),
        ("scene-portraitv2.1", "1536profast", 25, 3.50),
        ("scene-portraitv2.1", "1536pro", 45, 6.30),
        ("scene-portraitv2.0", "1536pro", 45, 6.30),
        ("scene-portraitv1.5", "1536", 30, 4.20),
    ],
)
def test_full_price_matches_the_official_pricing_table(monkeypatch, model, resolution, total_credits, list_price_cny):
    monkeypatch.delenv("HI3D_CNY_PER_USD", raising=False)
    tool = Hi3D3D()
    inputs = {"model": model, "resolution": resolution}
    assert tool.estimate_credits(inputs) == total_credits
    assert tool.estimate_cost_cny(inputs) == pytest.approx(list_price_cny)
    assert tool.estimate_cost(inputs) == round(list_price_cny / 7.2, 4)


@pytest.mark.parametrize(
    "inputs,credits",
    [
        ({}, 45),
        ({"task_action": "GENERATE"}, 45),
        ({"pbr": False}, 40),
        ({"generation_mode": "geometry"}, 30),
        ({"resolution": "2048flash", "generation_mode": "geometry"}, 5),
        ({"resolution": "2048master", "pbr": False}, 140),
        ({"model": "nonsense"}, 45),
        ({"task_action": "query"}, 0),
    ],
)
def test_estimate_follows_the_options_that_change_the_price(inputs, credits):
    assert Hi3D3D().estimate_credits(inputs) == credits


def test_bad_exchange_rate_is_refused_before_any_request(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    for value in ("abc", "0", "-1", "nan"):
        monkeypatch.setenv("HI3D_CNY_PER_USD", value)
        result = _run(tmp_path, image)
        assert not result.success and "HI3D_CNY_PER_USD must be a number greater than 0" in result.error
    assert hi3d.requests_sent == 0


# --- dry run --------------------------------------------------------------------


def test_dry_run_validates_and_prices_without_any_request(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    report = Hi3D3D().dry_run({"image_path": str(image), "output_path": str(tmp_path / "hero.glb")})
    assert report["valid"] is True
    assert report["would_execute"] is False and report["paid_submission"] is False
    assert report["model"] == "hi3dv3.0" and report["resolution"] == "2048quality"
    assert report["request_preview"]["fields"] == {
        "request_type": "3", "model": "hi3dv3.0", "resolution": "2048quality", "format": "2", "rmbg": "1", "pbr": "1",
    }
    assert report["request_preview"]["files"] == [
        {"field": "images", "filename": "image.png", "content_type": "image/png"},
    ]
    assert report["estimated_credits"] == 45
    assert report["estimated_cost_cny"] == pytest.approx(6.30)
    assert report["estimated_cost_usd"] == round(6.30 / 7.2, 4)
    assert report["cost_estimate_status"] == "official_price"
    assert report["api_contract"] == {
        "token": f"POST {TOKEN_URL}", "submit": f"POST {SUBMIT_URL}", "query": f"GET {QUERY_URL}?task_id={{task_id}}",
    }
    assert report["images"][0]["format"] == "png" and report["images"][0]["width"] == 512
    text = json.dumps(report)
    assert ACCESS_KEY not in text and SECRET_KEY not in text
    assert hi3d.requests_sent == 0
    assert not list(tmp_path.glob("*.json"))


def test_execute_with_dry_run_flag_sends_nothing_even_without_keys(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, keys=(None, None))
    result = _run(tmp_path, image, dry_run=True)
    assert result.success and result.cost_usd == 0.0
    assert result.data["valid"] is True
    assert result.data["credential_problem"] == "HI3D_ACCESS_KEY and HI3D_SECRET_KEY are not set"
    assert hi3d.requests_sent == 0
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "inputs,message",
    [
        ({"file_format": "usd"}, "file_format must be one of glb, obj, stl, fbx, usdz, 3mf"),
        ({"model": "hi3dv4.0"}, "model must be one of hi3dv3.0"),
        ({"model": "hitem3dv3.0"}, "model must be one of hi3dv3.0"),
        ({"resolution": "1536pro"}, "resolution for hi3dv3.0 must be one of 2048quality, 2048master, 2048flash"),
        ({"model": "hitem3dv2.1"}, "resolution is required for hitem3dv2.1; choose one of 1536fast, 1536pro"),
        ({"model": "hitem3dv2.0", "resolution": "1536fast"}, "resolution for hitem3dv2.0 must be one of 1536, 1536pro"),
        ({"generation_mode": "texture"}, "generation_mode must be one of geometry_and_texture, geometry"),
        ({"generation_mode": "geometry", "pbr": True}, "pbr cannot be true: generation_mode is geometry"),
        ({"model": "hitem3dv1.5", "resolution": "1024", "pbr": True}, "hitem3dv1.5 does not support it"),
        ({"model": "hitem3dv1.5", "resolution": "1024", "delight_strength": 0.5}, "delight_strength is not supported"),
        ({"pbr": "false"}, "pbr must be true or false"),
        ({"remove_background": 0}, "remove_background must be true or false"),
        ({"delight_strength": 1.5}, "delight_strength must be between 0 and 1"),
        ({"delight_strength": 0.25}, "delight_strength must be a multiple of 0.1"),
        ({"face_count": 99_999}, "face_count must be between 100000 and 5e+06"),
        ({"face_count": 5_000_001}, "face_count must be between 100000 and 5e+06"),
        ({"face_count": 250_000.5}, "face_count must be a whole number"),
        ({"face_count": True}, "face_count must be a number"),
        ({"task_action": "cancel"}, "task_action must be one of generate, query"),
        ({"timeout_seconds": 5}, "timeout_seconds must be between 30 and 3600"),
        ({"timeout_seconds": 7200}, "timeout_seconds must be between 30 and 3600"),
        ({"poll_interval_seconds": 1}, "poll_interval_seconds must be between 5 and 60"),
        ({"output_path": ""}, "output_path is required"),
        ({"view_image_paths": {"front": "f.png", "left": "l.png"}}, "exactly one of image_path or view_image_paths"),
    ],
)
def test_invalid_inputs_are_refused_before_any_request(monkeypatch, tmp_path, image, inputs, message):
    hi3d = _Hi3D(monkeypatch)
    result = _run(tmp_path, image, **inputs)
    assert not result.success and message in result.error
    assert Hi3D3D().dry_run({"image_path": str(image), "output_path": str(tmp_path / "x"), **inputs})["valid"] is False
    assert hi3d.requests_sent == 0
    assert not _job(tmp_path).exists()


# --- input images -----------------------------------------------------------------


@pytest.mark.parametrize("fmt,filename,mime", [("PNG", "image.png", "image/png"), ("JPEG", "image.jpg", "image/jpeg"),
                                               ("WEBP", "image.webp", "image/webp")])
def test_accepted_image_formats_are_uploaded_under_a_neutral_name(monkeypatch, tmp_path, fmt, filename, mime):
    hi3d = _Hi3D(monkeypatch)
    source = tmp_path / "客户机密 secret-product-name.bin"
    data = _image_bytes(fmt=fmt)
    source.write_bytes(data)
    assert _run(tmp_path, source).success
    assert hi3d.submits[0]["files"] == [("images", (filename, data, mime))]


@pytest.mark.parametrize("fmt", ["BMP", "GIF", "TIFF", "PPM"])
def test_image_formats_hi3d_does_not_list_are_refused(monkeypatch, tmp_path, fmt):
    hi3d = _Hi3D(monkeypatch)
    path = tmp_path / "bad.img"
    path.write_bytes(_image_bytes(fmt=fmt))
    result = _run(tmp_path, path)
    assert not result.success and "Hi3D accepts png, jpeg, jpg, webp" in result.error
    assert hi3d.requests_sent == 0


def test_missing_unreadable_empty_and_oversized_images_are_refused(monkeypatch, tmp_path):
    hi3d = _Hi3D(monkeypatch)
    assert "image not found" in _run(tmp_path, tmp_path / "nope.png").error
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image")
    assert "not a readable image" in _run(tmp_path, junk).error
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    assert "empty.png is empty" in _run(tmp_path, empty).error
    monkeypatch.setattr(images, "MAX_IMAGE_BYTES", 10)
    assert "Hi3D accepts images up to 20 MB" in _run(tmp_path, junk).error
    assert hi3d.requests_sent == 0


def test_image_size_limit_is_the_documented_20_mb():
    assert images.MAX_IMAGE_BYTES == 20 * 1024 * 1024


def _views(tmp_path, *names) -> dict[str, str]:
    paths = {}
    for name in names:
        path = tmp_path / f"{name}-view.png"
        path.write_bytes(_image_bytes())
        paths[name] = str(path)
    return paths


def _run_views(tmp_path, views, **inputs):
    return Hi3D3D().execute({"view_image_paths": views, "output_path": str(tmp_path / "out" / "hero"), **inputs})


@pytest.mark.parametrize(
    "given,bit,order",
    [
        (("left", "front"), "1010", ["front", "left"]),
        (("front", "back"), "1100", ["front", "back"]),
        (("right", "front"), "1001", ["front", "right"]),
        (("right", "left", "back", "front"), "1111", ["front", "back", "left", "right"]),
    ],
)
def test_multi_view_images_are_sent_in_documented_order_with_matching_bits(monkeypatch, tmp_path, given, bit, order):
    hi3d = _Hi3D(monkeypatch)
    assert _run_views(tmp_path, _views(tmp_path, *given)).success
    sent = hi3d.submits[0]
    assert sent["data"]["multi_images_bit"] == bit
    assert [field for field, _ in sent["files"]] == ["multi_images"] * len(order)
    assert [part[0] for _, part in sent["files"]] == [f"{name}.png" for name in order]
    assert bit.count("1") == len(sent["files"])


@pytest.mark.parametrize(
    "build,message",
    [
        (lambda views: {"left": views["left"], "back": views["back"]}, "must include the front view"),
        (lambda views: {"front": views["front"]}, "needs two to four views"),
        (lambda views: {"front": views["front"], "back": ""}, "needs two to four views"),
        (lambda views: {**views, "top": views["front"]}, "unknown views top"),
        (lambda views: [views["front"], views["left"]], "must be an object mapping front, back, left, right"),
    ],
)
def test_invalid_view_sets_are_refused_before_any_request(monkeypatch, tmp_path, build, message):
    hi3d = _Hi3D(monkeypatch)
    result = _run_views(tmp_path, build(_views(tmp_path, "front", "back", "left")))
    assert not result.success and message in result.error
    assert hi3d.requests_sent == 0


def test_2048flash_takes_one_image_only(monkeypatch, tmp_path):
    hi3d = _Hi3D(monkeypatch)
    result = _run_views(tmp_path, _views(tmp_path, "front", "left"), resolution="2048flash")
    assert not result.success and "resolution 2048flash takes one image only" in result.error
    assert hi3d.requests_sent == 0


# --- authentication ---------------------------------------------------------------


def test_token_is_fetched_with_basic_auth_then_used_as_bearer(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    assert _run(tmp_path, image).success
    assert hi3d.token_requests == [
        {"url": TOKEN_URL, "auth": (ACCESS_KEY, SECRET_KEY), "headers": {"Content-Type": "application/json"}},
    ]
    bearer = {"Authorization": f"Bearer {hi3d.issued[0]}"}
    assert hi3d.submits[0]["url"] == SUBMIT_URL and hi3d.submits[0]["headers"] == bearer
    assert hi3d.task_reads == [{"url": QUERY_URL, "headers": bearer, "params": {"task_id": TASK_ID}}]


def test_missing_keys_stop_execution_before_any_request(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, keys=(ACCESS_KEY, None))
    result = _run(tmp_path, image)
    assert not result.success
    assert "HI3D_SECRET_KEY is not set" in result.error and "platform.hi3d.cn/console/apiKey" in result.error
    assert hi3d.requests_sent == 0
    assert not _job(tmp_path).exists()


@pytest.mark.parametrize(
    "answer,message,attempts",
    [
        (_Response({"code": 40010000, "msg": "client credentials are invalid"}),
         "code 40010000 client credentials are invalid; check HI3D_ACCESS_KEY and HI3D_SECRET_KEY", 1),
        (_Response({"code": 40010000, "message": "client credentials are invalid"}, status_code=401),
         "HTTP 401, code 40010000 client credentials are invalid", 1),
        (_Response({"code": 200, "data": {"tokenType": "Bearer"}}), "without a usable accessToken", 1),
        (_Response({"code": 200, "data": {"accessToken": "has space"}}), "without a usable accessToken", 1),
        (_Response(None, status_code=403), "HTTP 403", 1),
        (_Response(None, status_code=302, headers={"Location": "https://elsewhere.example/token"}), "HTTP 302", 1),
        (_Response({"code": 10000000, "msg": "system error"}), "(code 10000000 system error); no task was created", 3),
        (_Response(None, status_code=503), "(HTTP 503); no task was created", 3),
        (requests.ConnectionError(f"boom {SECRET_KEY}"), "the token request did not complete (ConnectionError)", 3),
    ],
)
def test_token_failure_submits_nothing_and_leaves_the_output_free(monkeypatch, tmp_path, image, answer, message,
                                                                  attempts):
    hi3d = _Hi3D(monkeypatch, tokens=[answer] * 3)
    result = _run(tmp_path, image)
    assert not result.success and message in result.error
    assert SECRET_KEY not in _everything(result)
    assert len(hi3d.token_requests) == attempts and not hi3d.submits
    assert json.loads(_job(tmp_path).read_text())["status"] == "rejected"
    assert not jobs.lock_path(_job(tmp_path)).exists()
    hi3d._tokens = []  # the token endpoint works again
    assert _run(tmp_path, image).success, "a submission that never happened must not block the next one"


def test_a_token_blip_before_submit_is_retried_because_it_is_free(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, tokens=[_Response(None, status_code=503), requests.ConnectionError("reset")])
    assert _run(tmp_path, image).success
    assert len(hi3d.token_requests) == 3 and len(hi3d.submits) == 1


@pytest.mark.parametrize("access,secret", [("ak-钥匙", SECRET_KEY), (ACCESS_KEY, "sk-ключ")])
def test_keys_that_cannot_be_sent_as_basic_auth_are_refused_cleanly(monkeypatch, tmp_path, image, access, secret):
    hi3d = _Hi3D(monkeypatch, keys=(access, secret))
    result = _run(tmp_path, image)
    assert not result.success and "must contain only Latin-1 characters" in result.error
    assert Hi3D3D().get_status() == ToolStatus.UNAVAILABLE
    assert hi3d.requests_sent == 0 and not _job(tmp_path).exists()


def test_expired_token_is_replaced_once_while_polling(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, tasks=[_task("processing"), _Response(None, status_code=401), _task()])
    assert _run(tmp_path, image).success
    assert len(hi3d.issued) == 2 and len(hi3d.submits) == 1
    assert [read["headers"]["Authorization"] for read in hi3d.task_reads] == [
        f"Bearer {hi3d.issued[0]}", f"Bearer {hi3d.issued[0]}", f"Bearer {hi3d.issued[1]}",
    ]


def test_a_token_refused_twice_ends_the_wait_without_a_second_submission(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, tasks=[_Response(None, status_code=401)])
    result = _run(tmp_path, image)
    assert not result.success and "HTTP 401; the access token was refused" in result.error
    assert "do not submit it again" in result.error and result.data["task_id"] == TASK_ID
    assert len(hi3d.task_reads) == 2 and len(hi3d.submits) == 1


def test_token_is_renewed_after_its_assumed_lifetime(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, tasks=[_task("processing")] * 40 + [_task()])
    assert _run(tmp_path, image, poll_interval_seconds=10).success
    # 40 polls ten seconds apart cross the five-minute mark once.
    assert len(hi3d.issued) == 2
    assert client.TOKEN_MAX_AGE_SECONDS == 300


# --- submit -----------------------------------------------------------------------


def test_default_submit_matches_the_official_single_image_example(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    assert _run(tmp_path, image).success
    sent = hi3d.submits[0]
    assert sent["data"] == {
        "request_type": "3", "model": "hi3dv3.0", "resolution": "2048quality", "format": "2", "rmbg": "1", "pbr": "1",
    }
    assert sent["files"] == [("images", ("image.png", image.read_bytes(), "image/png"))]
    assert "Content-Type" not in sent["headers"], "requests must generate the multipart boundary"


@pytest.mark.parametrize(
    "inputs,expected",
    [
        ({"generation_mode": "geometry"},
         {"request_type": "1", "model": "hi3dv3.0", "resolution": "2048quality", "format": "2", "rmbg": "1"}),
        ({"pbr": False, "remove_background": False, "file_format": "fbx"},
         {"request_type": "3", "model": "hi3dv3.0", "resolution": "2048quality", "format": "4", "rmbg": "0",
          "pbr": "0"}),
        ({"model": "hitem3dv1.5", "resolution": "1536pro", "file_format": "obj"},
         {"request_type": "3", "model": "hitem3dv1.5", "resolution": "1536pro", "format": "1", "rmbg": "1"}),
        ({"model": "scene-portraitv2.1", "resolution": "1536profast", "file_format": "usdz"},
         {"request_type": "3", "model": "scene-portraitv2.1", "resolution": "1536profast", "format": "5", "rmbg": "1",
          "pbr": "1"}),
        ({"resolution": "2048master", "face_count": 5_000_000, "delight_strength": 0.3, "file_format": "3mf"},
         {"request_type": "3", "model": "hi3dv3.0", "resolution": "2048master", "format": "6", "rmbg": "1", "pbr": "1",
          "face": "5000000", "shading": "0.3"}),
        ({"resolution": "2048FLASH", "file_format": "STL", "delight_strength": 0},
         {"request_type": "3", "model": "hi3dv3.0", "resolution": "2048flash", "format": "3", "rmbg": "1", "pbr": "1",
          "shading": "0.0"}),
    ],
)
def test_options_map_to_the_documented_form_fields(monkeypatch, tmp_path, image, inputs, expected):
    downloads = {RESULT_URL: _Response(content=_zip({"model.usda": b"#usda 1.0"}))}
    hi3d = _Hi3D(monkeypatch, downloads=downloads)
    _run(tmp_path, image, **inputs)
    assert hi3d.submits[0]["data"] == expected
    assert "mesh_url" not in expected and "callback_url" not in expected


REJECTIONS = [
    (10030106, "Concurrent task quota reached", "the concurrent task quota is full"),
    (30010000, "balance is not enough", "the credit balance is too low"),
    (10031001, "Upload file size exceeds limit", "an uploaded file is over 20 MB"),
    (10031002, "Face not valid", "face_count is not valid"),
    (10031003, "Resolution not valid", "the model does not support this resolution"),
    (10031005, "images only allow png jpeg jpg webp", "images must be png, jpeg, jpg or webp"),
    (10031006, "model not valid", "the model id is not valid"),
    (10031010, "empty file not allowed", "an uploaded file was empty"),
    (10031015, "multi_images_bit_count_mismatch_error", "multi_images_bit does not match"),
]


@pytest.mark.parametrize("code,msg,hint", REJECTIONS)
def test_documented_rejections_create_no_task_and_allow_a_new_attempt(monkeypatch, tmp_path, image, code, msg, hint):
    hi3d = _Hi3D(monkeypatch, submit=lambda: _Response({"code": code, "msg": msg}))
    result = _run(tmp_path, image)
    assert not result.success
    assert f"code {code} {msg}; {hint}" in result.error and "no task was created" in result.error
    assert result.cost_usd == 0.0 and result.data["cost_cny"] == 0.0
    assert len(hi3d.submits) == 1 and not hi3d.task_reads
    assert json.loads(_job(tmp_path).read_text())["status"] == "rejected"
    assert not jobs.blocks_resubmit(jobs.read_job(_job(tmp_path)))


def test_every_documented_submit_error_code_is_known():
    documented = {10030106, 30010000, *range(10031001, 10031018)}
    assert {str(code) for code in documented} <= set(client._REJECTION_HINTS)


@pytest.mark.parametrize(
    "answer",
    [_Response(None, status_code=429), _Response({"code": 400, "msg": "bad"}, status_code=400),
     _Response(None, status_code=401), _Response(None, status_code=413)],
)
def test_http_client_errors_are_rejections(monkeypatch, tmp_path, image, answer):
    hi3d = _Hi3D(monkeypatch, submit=lambda: answer)
    result = _run(tmp_path, image)
    assert not result.success and "no task was created" in result.error
    assert len(hi3d.submits) == 1
    assert json.loads(_job(tmp_path).read_text())["status"] == "rejected"


def test_connect_timeout_means_nothing_was_sent(monkeypatch, tmp_path, image):
    def refuse():
        raise requests.exceptions.ConnectTimeout("no route")

    hi3d = _Hi3D(monkeypatch, submit=refuse)
    result = _run(tmp_path, image)
    assert not result.success and "could not connect to Hi3D; no task was created" in result.error
    assert len(hi3d.submits) == 1
    assert json.loads(_job(tmp_path).read_text())["status"] == "rejected"


def _raise(exc):
    def answer():
        raise exc
    return answer


@pytest.mark.parametrize(
    "submit,message",
    [
        (_raise(requests.exceptions.ReadTimeout("slow")), "did not complete (ReadTimeout)"),
        (_raise(requests.ConnectionError("reset")), "did not complete (ConnectionError)"),
        (lambda: _Response(None, status_code=502), "HTTP 502"),
        (lambda: _Response(None, status_code=408), "HTTP 408"),
        (lambda: _Response({"code": 500, "msg": "Server error. Please try again later."}), "code 500 Server error"),
        (lambda: _Response({"code": 10000000, "msg": "system error"}), "code 10000000 system error"),
        (lambda: _Response({"code": 77777777, "msg": "undocumented"}), "code 77777777 undocumented"),
        (lambda: _Response(None), "an unreadable answer"),
        (lambda: _Response(None, status_code=307, headers={"Location": "https://elsewhere.example/submit"}),
         "HTTP 307"),
        (lambda: _Response(_ok({})), "returned no usable task id"),
        (lambda: _Response(_ok({"task_id": "two words"})), "returned no usable task id"),
        (lambda: _Response(_ok({"task_id": ""})), "returned no usable task id"),
        (lambda: _Response(_ok({"task_id": True})), "returned no usable task id"),
        (lambda: _Response({"code": 200, "data": None}), "returned no usable task id"),
    ],
)
def test_unconfirmed_submit_is_never_retried_and_blocks_resubmission(monkeypatch, tmp_path, image, submit, message):
    hi3d = _Hi3D(monkeypatch, submit=submit)
    result = _run(tmp_path, image)
    assert not result.success and message in result.error
    assert "A task may exist and its credits may be deducted" in result.error
    assert result.data["submit_unconfirmed"] is True
    assert len(hi3d.submits) == 1, "the credit-deducting request must be sent exactly once"
    assert json.loads(_job(tmp_path).read_text())["status"] == "submit_unconfirmed"
    assert not jobs.lock_path(_job(tmp_path)).exists()

    again = _run(tmp_path, image)
    assert not again.success and again.data["resubmit_blocked"] is True
    assert "an earlier submit request for it was sent without a confirmed answer" in again.error
    assert len(hi3d.submits) == 1


def test_allow_resubmit_is_the_only_way_past_an_open_job(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, tasks=[_task("processing")])
    first = _run(tmp_path, image, timeout_seconds=30)
    assert not first.success and len(hi3d.submits) == 1
    blocked = _run(tmp_path, image, timeout_seconds=30)
    assert blocked.data["resubmit_blocked"] is True and blocked.data["task_id"] == TASK_ID
    assert len(hi3d.submits) == 1
    _run(tmp_path, image, timeout_seconds=30, allow_resubmit=True)
    assert len(hi3d.submits) == 2
    assert json.loads(_job(tmp_path).read_text())["previous_task_ids"] == [TASK_ID]


def test_unreadable_job_record_blocks_submission(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    _job(tmp_path).parent.mkdir(parents=True)
    _job(tmp_path).write_text("{not json", encoding="utf-8")
    result = _run(tmp_path, image)
    assert not result.success and result.data["resubmit_blocked"] is True
    assert hi3d.requests_sent == 0


@pytest.mark.parametrize("task_id", [12345, "_abc", "a/b==", "任务-7", "0199c1f2-7b1e-7c3a-9d2e-5f6a7b8c9d0e"])
def test_any_task_id_shape_hi3d_may_return_is_kept(monkeypatch, tmp_path, image, task_id):
    """The docs only say the id is a string; a paid task must not be lost to a stricter guess."""
    hi3d = _Hi3D(monkeypatch, submit=lambda: _Response(_ok({"task_id": task_id})))
    result = _run(tmp_path, image)
    assert result.success and result.data["task_id"] == str(task_id)
    assert hi3d.task_reads[0]["params"] == {"task_id": str(task_id)}


@pytest.mark.parametrize(
    "refusal",
    [
        {"tokens": [_Response(None, status_code=503)] * 3},
        {"submit": lambda: _Response({"code": 10030106, "msg": "Concurrent task quota reached"})},
        {"submit": _raise(requests.exceptions.ConnectTimeout("no route"))},
    ],
)
def test_refused_resubmission_keeps_the_earlier_paid_task_on_record(monkeypatch, tmp_path, image, refusal):
    _Hi3D(monkeypatch)
    assert _run(tmp_path, image, wait=False).success
    before = json.loads(_job(tmp_path).read_text())

    hi3d = _Hi3D(monkeypatch, **refusal)
    refused = _run(tmp_path, image, allow_resubmit=True)
    assert not refused.success and "no task was created" in refused.error
    assert json.loads(_job(tmp_path).read_text()) == before, "the earlier task's record must be put back"

    blocked = _run(tmp_path, image)
    assert blocked.data["resubmit_blocked"] is True and blocked.data["task_id"] == TASK_ID
    assert len(hi3d.submits) <= 1

    collecting = _Hi3D(monkeypatch)
    collected = Hi3D3D().execute({"task_action": "query", "output_path": str(tmp_path / "out" / "hero")})
    assert collected.success and collected.data["cost_cny"] == pytest.approx(6.30)
    assert not collecting.submits


def test_a_run_that_holds_the_submission_lock_blocks_every_other_run(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    for earlier in (None, {"status": "rejected"}, {"status": "failed"}, {"status": "submitted", "task_id": "t-0"}):
        if earlier is not None:
            jobs.write_job(_job(tmp_path), earlier)
        with jobs.submission_lock(_job(tmp_path)) as held:
            assert held is True
            result = _run(tmp_path, image, allow_resubmit=True)
            assert not result.success and "another run is submitting a task for this output" in result.error
            assert result.data["resubmit_blocked"] is True
        assert not jobs.lock_path(_job(tmp_path)).exists()
    assert hi3d.requests_sent == 0


def test_submission_lock_is_exclusive_and_released(tmp_path):
    path = tmp_path / "deep" / "hero.hi3d-job.json"
    with jobs.submission_lock(path) as first:
        with jobs.submission_lock(path) as second:
            assert (first, second) == (True, False)
        assert jobs.lock_path(path).exists(), "a refused run must not release the holder's lock"
    assert not jobs.lock_path(path).exists()
    with pytest.raises(KeyError):
        with jobs.submission_lock(path):
            raise KeyError("boom")
    assert not jobs.lock_path(path).exists()


def test_lock_is_released_while_waiting_so_the_job_record_is_the_only_guard(monkeypatch, tmp_path, image):
    _Hi3D(monkeypatch, tasks=[_task("processing")])
    assert not _run(tmp_path, image, timeout_seconds=30).success
    assert not jobs.lock_path(_job(tmp_path)).exists()
    assert json.loads(_job(tmp_path).read_text())["status"] == "submitted"


def test_lost_submit_answer_is_adopted_by_a_query_that_names_the_task(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, submit=_raise(requests.exceptions.ReadTimeout("slow")))
    assert _run(tmp_path, image).data["submit_unconfirmed"] is True

    found = "task-found-in-console"
    result = Hi3D3D().execute(
        {"task_action": "query", "task_id": found, "output_path": str(tmp_path / "out" / "hero")}
    )
    assert result.success and (tmp_path / "out" / "hero.glb").read_bytes() == GLB
    assert result.data["cost_cny"] == pytest.approx(6.30) and "billing_note" not in result.data
    assert result.model == "hi3dv3.0"
    assert hi3d.task_reads[0]["params"] == {"task_id": found}
    assert len(hi3d.submits) == 1 and not _job(tmp_path).exists()


def test_adopted_task_that_is_still_running_stays_guarded(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, submit=_raise(requests.exceptions.ReadTimeout("slow")), tasks=[_task("processing")])
    _run(tmp_path, image)
    result = Hi3D3D().execute({"task_action": "query", "task_id": "task-found", "wait": False,
                               "output_path": str(tmp_path / "out" / "hero")})
    assert result.success and result.data["status"] == "processing"
    record = json.loads(_job(tmp_path).read_text())
    assert record["status"] == "submitted" and record["task_id"] == "task-found"
    assert _run(tmp_path, image).data["resubmit_blocked"] is True
    assert len(hi3d.submits) == 1


def test_existing_output_is_protected_before_anything_is_paid(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    target = tmp_path / "out" / "hero.glb"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"earlier work")
    result = _run(tmp_path, image)
    assert not result.success and "already exists; pass overwrite: true" in result.error
    assert hi3d.requests_sent == 0 and target.read_bytes() == b"earlier work"
    assert _run(tmp_path, image, overwrite=True).success
    assert target.read_bytes() == GLB


def test_wait_false_returns_the_task_id_without_polling(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    result = _run(tmp_path, image, wait=False)
    assert result.success and result.data["task_id"] == TASK_ID and result.data["status"] == "submitted"
    assert result.cost_usd == 0.0
    assert not hi3d.task_reads and not hi3d.downloads
    record = json.loads(_job(tmp_path).read_text())
    assert record["status"] == "submitted" and record["task_id"] == TASK_ID and record["estimated_credits"] == 45


# --- polling ------------------------------------------------------------------------


def test_polls_through_every_documented_state_then_collects(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, tasks=[_task("created"), _task("queueing"), _task("processing"), _task("success")])
    result = _run(tmp_path, image, poll_interval_seconds=7)
    assert result.success
    assert len(hi3d.task_reads) == 4 and hi3d.clock.sleeps == [7, 7, 7]
    assert client.ACTIVE_STATES == {"created", "queueing", "processing"}
    assert client.TERMINAL_STATES == {"success", "failed"}


@pytest.mark.parametrize(
    "blip",
    [
        _Response(None, status_code=429),
        _Response(None, status_code=502),
        _Response({"code": 500, "msg": "Server error. Please try again later."}),
        _Response({"code": 10000000, "msg": "system error"}),
        requests.ConnectionError("reset"),
        requests.exceptions.ReadTimeout("slow"),
    ],
)
def test_transient_query_failures_do_not_end_the_wait(monkeypatch, tmp_path, image, blip):
    hi3d = _Hi3D(monkeypatch, tasks=[_task("processing"), blip, blip, _task()])
    result = _run(tmp_path, image)
    assert result.success
    assert len(hi3d.task_reads) == 4 and len(hi3d.submits) == 1


@pytest.mark.parametrize(
    "answer,reason",
    [
        (_task("failed"), "task task-20261220-abcde failed;"),
        (_Response({"code": 50010001, "msg": "generate failed."}),
         "task task-20261220-abcde failed: generate failed.;"),
    ],
)
def test_both_documented_failure_shapes_stop_polling_and_report_the_refund(monkeypatch, tmp_path, image, answer,
                                                                           reason):
    hi3d = _Hi3D(monkeypatch, tasks=[_task("processing"), answer])
    result = _run(tmp_path, image)
    assert not result.success and reason in result.error
    assert "Hi3D refunds the credits of a failed task" in result.error
    assert result.cost_usd == 0.0 and result.data["cost_cny"] == 0.0 and result.data["status"] == "failed"
    assert len(hi3d.task_reads) == 2 and not hi3d.downloads
    assert json.loads(_job(tmp_path).read_text())["status"] == "failed"
    assert not jobs.blocks_resubmit(jobs.read_job(_job(tmp_path)))


def test_unknown_state_is_reported_not_guessed(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, tasks=[_ok({"task_id": TASK_ID, "state": "archived"})])
    result = _run(tmp_path, image)
    assert not result.success and "reported an unknown state: archived" in result.error
    assert "do not submit it again" in result.error
    assert jobs.blocks_resubmit(jobs.read_job(_job(tmp_path)))
    assert len(hi3d.submits) == 1


@pytest.mark.parametrize(
    "answer,message",
    [
        (_Response({"code": 40400000, "msg": "task not found"}), "code 40400000 task not found"),
        (_Response(None, status_code=404), "HTTP 404"),
        (_Response({"code": 200, "data": None, "msg": "success"}), "the answer had no task data"),
    ],
)
def test_unreadable_task_ends_the_wait_and_keeps_the_job(monkeypatch, tmp_path, image, answer, message):
    hi3d = _Hi3D(monkeypatch, tasks=[answer])
    result = _run(tmp_path, image)
    assert not result.success and message in result.error
    assert result.data["task_id"] == TASK_ID
    assert json.loads(_job(tmp_path).read_text())["status"] == "submitted"
    assert len(hi3d.submits) == 1


def test_timeout_keeps_the_job_and_a_later_query_collects_without_paying_again(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, tasks=[_task("processing")])
    result = _run(tmp_path, image, timeout_seconds=45, poll_interval_seconds=20)
    assert not result.success
    assert "was still in progress after 45 seconds" in result.error
    assert "credits were deducted at submission" in result.error and "do not submit it again" in result.error
    assert result.cost_usd == 0.0 and result.data["task_id"] == TASK_ID
    assert hi3d.clock.sleeps == [20, 20, 5], "the last sleep is cut to the remaining budget"
    assert json.loads(_job(tmp_path).read_text())["status"] == "submitted"

    hi3d._tasks = [_task()]
    collected = Hi3D3D().execute({"task_action": "query", "output_path": str(tmp_path / "out" / "hero")})
    assert collected.success and Path(collected.data["output"]).read_bytes() == GLB
    assert collected.data["cost_cny"] == pytest.approx(6.30)
    assert len(hi3d.submits) == 1
    assert not _job(tmp_path).exists()


def test_timeout_bounds_come_from_the_documented_server_limit():
    schema = Hi3D3D.input_schema["properties"]["timeout_seconds"]
    assert schema["maximum"] == 3600 and schema["default"] == 1200


# --- collecting the result ------------------------------------------------------------


def test_success_downloads_validates_and_records_the_glb(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    result = _run(tmp_path, image)
    assert result.success
    output = tmp_path / "out" / "hero.glb"
    assert result.data["output"] == str(output) and output.read_bytes() == GLB
    assert result.data["file_format"] == "glb" and result.data["bundled"] is False
    assert result.data["download_bytes"] == len(GLB) and result.data["download_host"] == "cdn.hitem3d.cn"
    assert result.data["credits_consumed"] == 45
    assert result.data["cost_cny"] == pytest.approx(6.30) and result.cost_usd == round(6.30 / 7.2, 4)
    assert result.model == "hi3dv3.0"
    manifest = tmp_path / "out" / "hero.provenance.json"
    assert result.artifacts == [str(output), str(manifest)]
    provenance = json.loads(manifest.read_text())
    assert provenance["provider"] == "hi3d" and provenance["model"] == "hi3dv3.0"
    assert provenance["task_id"] == TASK_ID and provenance["credits_consumed"] == 45
    assert provenance["parameters"] == {
        "resolution": "2048quality", "generation_mode": "geometry_and_texture", "pbr": True, "file_format": "glb",
    }
    assert len(hi3d.submits) == 1 and len(hi3d.downloads) == 1
    assert not _job(tmp_path).exists()
    assert not list((tmp_path / "out").glob("*.part"))


def test_download_carries_no_credentials_and_only_the_result_is_fetched(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    assert _run(tmp_path, image).success
    assert hi3d.downloads == [(RESULT_URL, {"headers": None, "allow_redirects": False, "stream": True})]


@pytest.mark.parametrize("credits,cny", [(15, 2.10), (45.0, 6.30), (0, 0.0), (None, 6.30), ("45", 6.30), (-3, 6.30),
                                         (True, 6.30)])
def test_cost_uses_hi3d_figure_and_falls_back_to_the_price_table(monkeypatch, tmp_path, image, credits, cny):
    _Hi3D(monkeypatch, tasks=[_task(credits=credits)])
    result = _run(tmp_path, image)
    assert result.success and result.data["cost_cny"] == pytest.approx(cny)


def test_secrets_never_reach_results_records_or_provenance(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    result = _run(tmp_path, image)
    assert result.success
    written = "".join(path.read_text() for path in (tmp_path / "out").glob("*.json"))
    for secret in (ACCESS_KEY, SECRET_KEY, hi3d.issued[0], SIGNATURE, RESULT_URL, COVER_URL):
        assert secret not in _everything(result) and secret not in written


def test_job_record_holds_no_secret_or_image_data(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    assert _run(tmp_path, image, wait=False).success
    text = _job(tmp_path).read_text()
    for secret in (ACCESS_KEY, SECRET_KEY, hi3d.issued[0]):
        assert secret not in text
    assert set(json.loads(text)["images"][0]) == {"view", "path", "format", "width", "height", "bytes"}


def test_provider_text_cannot_leak_secrets_into_errors(monkeypatch, tmp_path, image):
    leak = f"denied for {ACCESS_KEY} / {SECRET_KEY} Authorization: Bearer abcdefghijklmnop see {RESULT_URL}"
    _Hi3D(monkeypatch, submit=lambda: _Response({"code": 10031006, "msg": leak}))
    result = _run(tmp_path, image)
    text = _everything(result)
    for secret in (ACCESS_KEY, SECRET_KEY, "abcdefghijklmnop", SIGNATURE):
        assert secret not in text
    assert "[redacted]" in text


def test_safe_text_redacts_tokens_basic_auth_and_signed_queries():
    text = client.safe_text(
        "Authorization: Basic YWs6c2stc2VjcmV0 and bearer tok-1234567890 at https://h.example/a/b.glb?sig=xyz.",
        "tok-extra-secret",
    )
    assert "YWs6c2stc2VjcmV0" not in text and "tok-1234567890" not in text and "sig=xyz" not in text
    assert "https://h.example/a/b.glb?[redacted]." in text
    assert client.safe_text("x tok-extra-secret y", "tok-extra-secret") == "x [redacted] y"


@pytest.mark.parametrize(
    "content,message",
    [
        (b"<html>expired</html>", "is not a binary glTF (GLB) file"),
        (GLB[:-4], "the downloaded GLB is incomplete"),
        (GLB + b"junk", "the downloaded GLB is incomplete"),
        (struct.pack("<4sII", b"glTF", 1, 12), "is glTF version 1, not 2"),
        (struct.pack("<4sII", b"glTF", 2, 12), "the downloaded GLB has no content"),
        (struct.pack("<4sII", b"glTF", 2, 24) + struct.pack("<I4s", 4, b"BIN\x00") + b"abcd",
         "does not start with a valid JSON chunk"),
        (struct.pack("<4sII", b"glTF", 2, 20) + struct.pack("<I4s", 400, b"JSON"),
         "does not start with a valid JSON chunk"),
        (_zip({"model.glb": GLB}), "is not a binary glTF (GLB) file"),
        (struct.pack("<4sII", b"glTF", 2, 28) + struct.pack("<I4s", 8, b"JSON") + b"not json",
         "does not start with a valid JSON chunk"),
        (struct.pack("<4sII", b"glTF", 2, 24) + struct.pack("<I4s", 4, b"JSON") + b"[1] ",
         "holds no glTF asset description"),
        (struct.pack("<4sII", b"glTF", 2, 32) + struct.pack("<I4s", 12, b"JSON") + b'{"scene":0} ',
         "holds no glTF asset description"),
    ],
)
def test_invalid_glb_is_kept_aside_reported_and_still_charged(monkeypatch, tmp_path, image, content, message):
    hi3d = _Hi3D(monkeypatch, downloads={RESULT_URL: _Response(content=content)})
    result = _run(tmp_path, image)
    kept = tmp_path / "out" / "hero.glb.unverified"
    assert not result.success and message in result.error
    assert "succeeded and was paid for, but its result was not stored" in result.error
    assert f"the downloaded file was kept at {kept}" in result.error
    assert kept.read_bytes() == content
    assert not (tmp_path / "out" / "hero.glb").exists()
    assert result.data["cost_cny"] == pytest.approx(6.30) and result.cost_usd == round(6.30 / 7.2, 4)
    assert json.loads(_job(tmp_path).read_text())["status"] == "success"
    assert len(hi3d.submits) == 1


def test_charge_is_reported_once_across_a_failed_and_a_repeated_collection(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, downloads={RESULT_URL: _Response(None, status_code=403)})
    first = _run(tmp_path, image)
    assert not first.success and "the result download failed (HTTP 403)" in first.error
    assert first.data["cost_cny"] == pytest.approx(6.30)

    hi3d._downloads = {RESULT_URL: _Response(content=GLB)}
    second = Hi3D3D().execute({"task_action": "query", "output_path": str(tmp_path / "out" / "hero")})
    assert second.success and second.data["cost_cny"] == 0.0 and second.cost_usd == 0.0
    assert (tmp_path / "out" / "hero.glb").read_bytes() == GLB
    assert len(hi3d.submits) == 1


@pytest.mark.parametrize(
    "url,message",
    [
        ("http://cdn.hitem3d.cn/model.glb", "is not an https:// URL"),
        ("https://127.0.0.1/model.glb", "does not point at a public host"),
        ("https://10.0.0.8/model.glb", "does not point at a public host"),
        ("https://[::1]/model.glb", "does not point at a public host"),
        ("https://localhost/model.glb", "does not point at a public host"),
        ("https://169.254.169.254/latest/meta-data", "does not point at a public host"),
        ("https://user:pw@cdn.hitem3d.cn/model.glb", "does not point at a public host"),
        ("file:///etc/passwd", "is not an https:// URL"),
    ],
)
def test_unsafe_result_urls_are_never_fetched(monkeypatch, tmp_path, image, url, message):
    hi3d = _Hi3D(monkeypatch, tasks=[_task(url=url)])
    result = _run(tmp_path, image)
    assert not result.success and message in result.error
    assert not hi3d.downloads


def test_result_host_that_resolves_to_a_private_address_is_refused(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    hi3d.dns["cdn.hitem3d.cn"] = "10.1.2.3"
    result = _run(tmp_path, image)
    assert not result.success and "does not point at a public host" in result.error
    assert not hi3d.downloads


def test_missing_result_url_is_reported(monkeypatch, tmp_path, image):
    _Hi3D(monkeypatch, tasks=[_ok({"task_id": TASK_ID, "state": "success", "credits_consumed": 45})])
    result = _run(tmp_path, image)
    assert not result.success and "Hi3D returned no result url" in result.error
    assert result.data["result_available"] is False


def test_redirects_are_followed_by_hand_and_checked(monkeypatch, tmp_path, image):
    final = "https://files.hitem3d.cn/final.glb?sig=abc"
    hi3d = _Hi3D(monkeypatch, downloads={
        RESULT_URL: _Response(status_code=302, headers={"Location": final}),
        final: _Response(content=GLB),
    })
    assert _run(tmp_path, image).success
    assert [url for url, _ in hi3d.downloads] == [RESULT_URL, final]
    assert all(options["allow_redirects"] is False for _, options in hi3d.downloads)


@pytest.mark.parametrize("location", ["http://cdn.hitem3d.cn/final.glb", "https://192.168.1.10/final.glb"])
def test_redirect_to_an_unsafe_location_is_refused(monkeypatch, tmp_path, image, location):
    hi3d = _Hi3D(monkeypatch, downloads={RESULT_URL: _Response(status_code=302, headers={"Location": location})})
    result = _run(tmp_path, image)
    assert not result.success and "refusing to fetch it" in result.error
    assert len(hi3d.downloads) == 1


def test_redirect_loops_end(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch, downloads={RESULT_URL: _Response(status_code=302, headers={"Location": RESULT_URL})})
    result = _run(tmp_path, image)
    assert not result.success and "redirected too many times" in result.error
    assert len(hi3d.downloads) == download.MAX_REDIRECTS + 1


def test_download_errors_do_not_quote_the_signed_link(monkeypatch, tmp_path, image):
    _Hi3D(monkeypatch, downloads={RESULT_URL: requests.ConnectionError(f"failed for {RESULT_URL}")})
    result = _run(tmp_path, image)
    assert not result.success and "did not complete (ConnectionError)" in result.error
    assert SIGNATURE not in _everything(result)


def test_empty_and_oversized_downloads_are_refused(monkeypatch, tmp_path, image):
    _Hi3D(monkeypatch, downloads={RESULT_URL: _Response(content=b"")})
    assert "the result download was empty" in _run(tmp_path, image).error
    monkeypatch.setattr(download, "MAX_DOWNLOAD_BYTES", 8)
    _Hi3D(monkeypatch)
    result = _run(tmp_path, image, allow_resubmit=True)
    assert "larger than 2 GB" in result.error
    assert not list((tmp_path / "out").glob("*.part"))


@pytest.mark.parametrize(
    "file_format,content,stored_name,bundled",
    [
        ("obj", b"v 0 0 0\n", "hero.obj", False),
        ("obj", _zip({"model.obj": b"v 0 0 0\n", "model.mtl": b"newmtl a\n"}), "hero.obj.zip", True),
        ("fbx", b"Kaydara FBX Binary  \x00", "hero.fbx", False),
        ("stl", b"solid hero\nendsolid hero\n", "hero.stl", False),
        ("usdz", _zip({"model.usdc": b"PXR-USDC"}), "hero.usdz", False),
        ("3mf", _zip({"3D/3dmodel.model": b"<model/>"}), "hero.3mf", False),
    ],
)
def test_other_formats_are_stored_as_one_checked_file(monkeypatch, tmp_path, image, file_format, content, stored_name,
                                                      bundled):
    _Hi3D(monkeypatch, downloads={RESULT_URL: _Response(content=content)})
    result = _run(tmp_path, image, file_format=file_format)
    assert result.success
    stored = tmp_path / "out" / stored_name
    assert result.data["output"] == str(stored) and stored.read_bytes() == content
    assert result.data["bundled"] is bundled and bool(result.data["warnings"]) is bundled
    assert json.loads((tmp_path / "out" / "hero.provenance.json").read_text())["bundled"] is bundled


@pytest.mark.parametrize(
    "file_format,content,message",
    [
        ("usdz", b"not a package", "is not a usdz package"),
        ("3mf", GLB, "is not a 3mf package"),
        ("obj", GLB, "is a GLB, not the obj that was requested"),
        ("obj", b"<html><body>link expired</body></html>", "is a web page or an error message, not a obj model"),
        ("fbx", b"\n  <?xml version='1.0'?><Error><Code>AccessDenied</Code></Error>", "is a web page or an error"),
        ("stl", b'{"code": 500, "msg": "Server error"}', "is a web page or an error message"),
    ],
)
def test_results_in_the_wrong_format_are_kept_aside(monkeypatch, tmp_path, image, file_format, content, message):
    _Hi3D(monkeypatch, downloads={RESULT_URL: _Response(content=content)})
    result = _run(tmp_path, image, file_format=file_format)
    assert not result.success and message in result.error
    assert (tmp_path / "out" / f"hero.{file_format}.unverified").read_bytes() == content


# --- query ----------------------------------------------------------------------------


def test_query_by_task_id_reports_status_without_links_or_cost(monkeypatch, tmp_path):
    hi3d = _Hi3D(monkeypatch)
    result = Hi3D3D().execute({"task_action": "query", "task_id": TASK_ID})
    assert result.success and result.cost_usd == 0.0
    assert result.data["status"] == "success" and result.data["result_available"] is True
    assert result.data["credits_consumed"] == 45
    assert SIGNATURE not in _everything(result)
    assert hi3d.task_reads[0]["params"] == {"task_id": TASK_ID}
    assert not hi3d.submits and not hi3d.downloads


def test_query_reports_a_failed_task_reason(monkeypatch):
    _Hi3D(monkeypatch, tasks=[_Response({"code": 50010001, "msg": "generate failed."})])
    result = Hi3D3D().execute({"task_action": "query", "task_id": TASK_ID})
    assert result.success and result.data["status"] == "failed" and result.data["error"] == "generate failed."


def test_query_retries_transient_failures_a_bounded_number_of_times(monkeypatch):
    hi3d = _Hi3D(monkeypatch, tasks=[_Response(None, status_code=503)])
    result = Hi3D3D().execute({"task_action": "query", "task_id": TASK_ID})
    assert not result.success and "could not be read after 3 attempts (HTTP 503)" in result.error
    assert len(hi3d.task_reads) == client.QUERY_ATTEMPTS
    assert hi3d.clock.sleeps == [2.0, 4.0]


def test_query_with_output_but_no_job_record_collects_and_flags_untracked_billing(monkeypatch, tmp_path):
    hi3d = _Hi3D(monkeypatch)
    result = Hi3D3D().execute({"task_action": "query", "task_id": TASK_ID, "output_path": str(tmp_path / "late.glb")})
    assert result.success and (tmp_path / "late.glb").read_bytes() == GLB
    assert result.data["cost_cny"] == 0.0 and "no job record ties the task" in result.data["billing_note"]
    assert not hi3d.submits


def test_query_with_output_waits_for_an_active_task(monkeypatch, tmp_path):
    hi3d = _Hi3D(monkeypatch, tasks=[_task("queueing"), _task("processing"), _task()])
    result = Hi3D3D().execute({"task_action": "query", "task_id": TASK_ID, "output_path": str(tmp_path / "late")})
    assert result.success and len(hi3d.task_reads) == 3
    waiting = _Hi3D(monkeypatch, tasks=[_task("queueing")])
    result = Hi3D3D().execute(
        {"task_action": "query", "task_id": TASK_ID, "output_path": str(tmp_path / "other"), "wait": False}
    )
    assert result.success and result.data["status"] == "queueing" and len(waiting.task_reads) == 1


@pytest.mark.parametrize("inputs", [{}, {"task_id": "two words"}, {"task_id": "tab\there"}, {"task_id": "x" * 257}])
def test_query_needs_a_valid_task_id(monkeypatch, inputs):
    hi3d = _Hi3D(monkeypatch)
    result = Hi3D3D().execute({"task_action": "query", **inputs})
    assert not result.success and "task_id is" in result.error
    assert hi3d.requests_sent == 0


def test_query_uses_the_recorded_format_unless_one_is_requested(monkeypatch, tmp_path, image):
    content = b"v 0 0 0\n"
    hi3d = _Hi3D(monkeypatch, downloads={RESULT_URL: _Response(content=content)})
    assert _run(tmp_path, image, file_format="obj", wait=False).success
    result = Hi3D3D().execute({"task_action": "query", "output_path": str(tmp_path / "out" / "hero")})
    assert result.success and result.data["output"].endswith("hero.obj") and result.data["file_format"] == "obj"
    assert len(hi3d.submits) == 1


# --- configuration ----------------------------------------------------------------------


def test_base_url_override_reaches_every_endpoint_and_flags_the_price(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    monkeypatch.setenv("HI3D_BASE_URL", "https://api.hitem3d.ai/open-api/v1/")
    report = Hi3D3D().dry_run({"image_path": str(image), "output_path": str(tmp_path / "x")})
    assert report["api_contract"]["submit"] == "POST https://api.hitem3d.ai/open-api/v1/submit-task"
    assert report["cost_estimate_status"] == "assumed_china_site_price"
    assert _run(tmp_path, image).success
    assert hi3d.token_requests[0]["url"] == "https://api.hitem3d.ai/open-api/v1/auth/token"
    assert hi3d.submits[0]["url"] == "https://api.hitem3d.ai/open-api/v1/submit-task"
    assert hi3d.task_reads[0]["url"] == "https://api.hitem3d.ai/open-api/v1/query-task"


@pytest.mark.parametrize(
    "value",
    ["http://api.hitem3d.cn", "api.hitem3d.cn", "https://user:pw@api.hitem3d.cn", "https://api.hitem3d.cn?x=1",
     "ftp://api.hitem3d.cn", "https://"],
)
def test_base_url_must_be_plain_https_so_keys_are_never_sent_in_the_clear(monkeypatch, tmp_path, image, value):
    hi3d = _Hi3D(monkeypatch)
    monkeypatch.setenv("HI3D_BASE_URL", value)
    result = _run(tmp_path, image)
    assert not result.success and "HI3D_BASE_URL must be a plain https:// URL" in result.error
    assert hi3d.requests_sent == 0


def test_default_base_url_is_the_documented_host():
    assert client.DEFAULT_BASE_URL == "https://api.hitem3d.cn"
    assert client.API_PREFIX == "/open-api/v1"
    assert (client.TOKEN_PATH, client.SUBMIT_PATH, client.QUERY_PATH) == ("/auth/token", "/submit-task", "/query-task")


def test_unexpected_errors_are_reported_not_raised(monkeypatch, tmp_path, image):
    _Hi3D(monkeypatch)
    monkeypatch.setattr(jobs, "read_job", lambda *args, **kwargs: (_ for _ in ()).throw(KeyError(SECRET_KEY)))
    result = _run(tmp_path, image)
    assert not result.success and result.error == "Hi3D failed: unexpected KeyError"
    assert not jobs.lock_path(_job(tmp_path)).exists()


@pytest.mark.parametrize(
    "inputs", [{"output_path": "~no-such-user-hi3d/x.glb"}, {"image_path": "~no-such-user-hi3d/a.png"}],
)
def test_unresolvable_paths_are_reported_by_dry_run_and_execute(monkeypatch, tmp_path, image, inputs):
    hi3d = _Hi3D(monkeypatch)
    base = {"image_path": str(image), "output_path": str(tmp_path / "x")}
    for call in ({**base, **inputs, "dry_run": True}, {**base, **inputs}):
        result = Hi3D3D().execute(call)
        assert not result.success and result.error
    assert Hi3D3D().dry_run({**base, **inputs})["valid"] is False
    assert hi3d.requests_sent == 0


def test_dry_run_reports_unexpected_errors_instead_of_raising(monkeypatch, tmp_path, image):
    _Hi3D(monkeypatch)
    monkeypatch.setattr(jobs, "read_job", lambda *args, **kwargs: (_ for _ in ()).throw(KeyError(SECRET_KEY)))
    report = Hi3D3D().dry_run({"image_path": str(image), "output_path": str(tmp_path / "x")})
    assert report["valid"] is False and report["error"] == "unexpected KeyError"


def test_estimate_cost_survives_a_bad_exchange_rate(monkeypatch):
    monkeypatch.setenv("HI3D_CNY_PER_USD", "not-a-number")
    assert Hi3D3D().estimate_cost({}) == round(6.30 / 7.2, 4)


@pytest.mark.parametrize(
    "name,file_format,stored",
    [
        ("hero", "glb", "hero.glb"),
        ("hero.glb", "glb", "hero.glb"),
        ("hero.GLB", "obj", "hero.obj"),
        ("hero.obj", "glb", "hero.glb"),
        ("hero.v2", "glb", "hero.v2.glb"),
        ("scan.2026", "stl", "scan.2026.stl"),
        ("hero.final.usdz", "3mf", "hero.final.3mf"),
    ],
)
def test_output_name_keeps_dotted_names_and_swaps_only_model_extensions(monkeypatch, tmp_path, image, name,
                                                                        file_format, stored):
    _Hi3D(monkeypatch)
    report = Hi3D3D().dry_run(
        {"image_path": str(image), "output_path": str(tmp_path / name), "file_format": file_format}
    )
    assert report["valid"] is True and report["output_path"] == str(tmp_path / stored)


def test_versioned_outputs_do_not_share_a_file_or_a_job_record(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    for name in ("hero.v1", "hero.v2"):
        result = Hi3D3D().execute({"image_path": str(image), "output_path": str(tmp_path / name), "wait": False})
        assert result.success
    assert len(hi3d.submits) == 2
    assert {path.name for path in tmp_path.glob("*.hi3d-job.json")} == {
        "hero.v1.hi3d-job.json", "hero.v2.hi3d-job.json",
    }


def test_disk_failure_after_submit_still_reports_the_task_id(monkeypatch, tmp_path, image):
    hi3d = _Hi3D(monkeypatch)
    real_write = jobs.write_job

    def write(path, record):
        if record.get("task_id"):
            raise OSError("disk full")
        real_write(path, record)

    monkeypatch.setattr(jobs, "write_job", write)
    result = _run(tmp_path, image)
    assert not result.success and result.data["task_id"] == TASK_ID
    assert "was created but its job record could not be saved" in result.error
    assert len(hi3d.submits) == 1
