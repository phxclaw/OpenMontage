"""Contracts for the Ark Seed3D image-to-3D tool. Every Ark call is mocked; nothing is billed."""

from __future__ import annotations

import base64
import io
import ipaddress
import json
import stat
import zipfile
from pathlib import Path

import jsonschema
import pytest
import requests
from PIL import Image

from tools._seed3d_ark import archive, client, images, jobs
from tools.base_tool import ToolStatus
from tools.graphics.seed3d_ark import Seed3DArk
from tools.tool_registry import ToolRegistry


KEY = "ark-test-key-0123456789"
BASE = "https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks"
SIGNATURE = "X-Tos-Signature=s3cr3tsig"
FILE_URL = f"https://ark-content.tos-cn-beijing.volces.com/seed3d/result.zip?{SIGNATURE}&X-Tos-Expires=86400"
GLB = b"glTF" + b"\x02\x00\x00\x00" + b"mesh-bytes"
TASK_ID = "cgt-20261220-abcde"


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


def _task(status="succeeded", *, file_format="glb", level="medium", url=FILE_URL, error=None) -> dict:
    return {
        "id": TASK_ID,
        "model": "doubao-seed3d-2-0-260328",
        "status": status,
        "error": error,
        "content": {"file_url": url} if status == "succeeded" else None,
        "usage": {"completion_tokens": 30000, "total_tokens": 30000} if status == "succeeded" else None,
        "fileformat": file_format,
        "subdivisionlevel": level,
        "created_at": 1797730000,
        "updated_at": 1797730300,
    }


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
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _Ark:
    """A scripted Ark: records every request and answers from queues."""

    def __init__(self, monkeypatch, *, create=None, tasks=None, downloads=None, key=KEY):
        self.posts: list[dict] = []
        self.task_reads: list[str] = []
        self.downloads: list[tuple[str, dict]] = []
        self.deletes: list[str] = []
        self.clock = _Clock()
        self._create = create or (lambda: _Response({"id": TASK_ID}))
        self._tasks = list(tasks or [_task()])
        self._downloads = downloads if downloads is not None else {FILE_URL: _Response(content=_zip({"model.glb": GLB}))}
        if key is None:
            monkeypatch.delenv("ARK_API_KEY", raising=False)
        else:
            monkeypatch.setenv("ARK_API_KEY", key)
        for name in ("ARK_BASE_URL", "ARK_SEED3D_MODEL", "ARK_CNY_PER_USD"):
            monkeypatch.delenv(name, raising=False)
        self.dns: dict[str, str] = {}
        monkeypatch.setattr(client, "time", self.clock)
        monkeypatch.setattr(archive.socket, "getaddrinfo", self._resolve)
        monkeypatch.setattr(requests, "post", self._on_post)
        monkeypatch.setattr(requests, "get", self._on_get)
        monkeypatch.setattr(requests, "delete", self._on_delete)

    def _resolve(self, host, port, *args, **kwargs):
        """Offline DNS: IP literals resolve to themselves, names to a public address unless scripted."""
        try:
            address = str(ipaddress.ip_address(host))
        except ValueError:
            address = self.dns.get(host, "93.184.216.34")
        return [(2, 1, 6, "", (address, port))]

    def _on_post(self, url, headers=None, json=None, timeout=None):
        assert url == BASE
        assert headers == {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
        self.posts.append(json)
        return self._create()

    def _on_get(self, url, headers=None, timeout=None, stream=False, allow_redirects=True):
        if url.startswith(BASE):
            assert headers["Authorization"] == f"Bearer {KEY}"
            self.task_reads.append(url)
            answer = self._tasks.pop(0) if len(self._tasks) > 1 else self._tasks[0]
            if isinstance(answer, Exception):
                raise answer
            return answer if isinstance(answer, _Response) else _Response(answer)
        self.downloads.append((url, {"headers": headers, "allow_redirects": allow_redirects, "stream": stream}))
        answer = self._downloads[url]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def _on_delete(self, url, headers=None, timeout=None):
        self.deletes.append(url)
        return _Response({})


@pytest.fixture
def image(tmp_path) -> Path:
    path = tmp_path / "concept.png"
    path.write_bytes(_image_bytes())
    return path


def _run(tmp_path, image, **inputs):
    return Seed3DArk().execute({"image_path": str(image), "output_path": str(tmp_path / "out" / "hero"), **inputs})


def _job(tmp_path) -> Path:
    return tmp_path / "out" / "hero.seed3d-job.json"


def _everything(result) -> str:
    return json.dumps({"data": result.data, "error": result.error, "artifacts": result.artifacts}, default=str)


# --- discovery, status, schema -------------------------------------------------


def test_registry_discovers_seed3d_as_3d_asset_generation_only():
    registry = ToolRegistry()
    registry.discover("tools")
    assert "seed3d_ark" in {tool.name for tool in registry.get_by_capability("3d_asset_generation")}
    assert "seed3d_ark" not in {tool.name for tool in registry.get_by_capability("video_generation")}
    info = registry.get("seed3d_ark").get_info()
    assert info["provider"] == "ark"
    assert info["capability"] == "3d_asset_generation"


@pytest.mark.parametrize(
    "value,expected",
    [(None, ToolStatus.UNAVAILABLE), ("", ToolStatus.UNAVAILABLE), ("Bearer abc", ToolStatus.UNAVAILABLE),
     (KEY, ToolStatus.AVAILABLE)],
)
def test_status_follows_ark_api_key(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("ARK_API_KEY", raising=False)
    else:
        monkeypatch.setenv("ARK_API_KEY", value)
    assert Seed3DArk().get_status() == expected


def test_published_schema_matches_the_tool_contract():
    schema = json.loads(Path("schemas/tools/seed3d_ark.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    tool_properties = Seed3DArk.input_schema["properties"]
    assert set(schema["properties"]) == set(tool_properties)
    for name in ("task_action", "subdivision_level", "file_format"):
        assert schema["properties"][name]["enum"] == tool_properties[name]["enum"]
    assert tool_properties["file_format"]["enum"] == ["glb", "obj", "usd", "usdz"]
    assert tool_properties["file_format"]["default"] == "glb"
    assert tool_properties["subdivision_level"]["enum"] == ["low", "medium", "high"]
    assert Seed3DArk.supports["face_count_tiers"] == {"low": 100000, "medium": 500000, "high": 1000000}
    jsonschema.validate({"image_path": "a.png", "output_path": "a.glb", "file_format": "usdz"}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"image_path": "a.png", "output_path": "a.glb", "file_format": "fbx"}, schema)


def test_tool_never_retries_automatically():
    assert Seed3DArk.retry_policy.max_retries == 0


@pytest.mark.parametrize("action,cny", [(None, 2.40), ("", 2.40), ("GENERATE", 2.40), ("generate", 2.40),
                                        ("query", 0.0), ("cancel", 0.0)])
def test_estimate_prices_every_call_that_would_generate(monkeypatch, action, cny):
    monkeypatch.delenv("ARK_CNY_PER_USD", raising=False)
    tool = Seed3DArk()
    assert tool.estimate_cost_cny({"task_action": action}) == cny
    assert tool.estimate_cost({"task_action": action}) == (round(cny / 7.2, 4) if cny else 0.0)
    assert tool.estimate_cost_cny({}) == 2.40


def test_bad_exchange_rate_is_refused_before_any_request(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch)
    for value in ("abc", "0", "-1", "nan"):
        monkeypatch.setenv("ARK_CNY_PER_USD", value)
        result = _run(tmp_path, image)
        assert not result.success and "ARK_CNY_PER_USD must be a number greater than 0" in result.error
    assert not ark.posts


# --- dry run --------------------------------------------------------------------


def test_dry_run_validates_and_prices_without_any_request(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch)
    report = Seed3DArk().dry_run(
        {"image_path": str(image), "output_path": str(tmp_path / "hero.glb"), "subdivision_level": "high"}
    )
    assert report["valid"] is True
    assert report["would_execute"] is False and report["paid_submission"] is False
    assert report["model"] == "doubao-seed3d-2-0-260328"
    assert report["face_count"] == 1_000_000
    assert report["file_format"] == "glb"
    assert report["request_preview"]["content"][0] == {
        "type": "text", "text": "--subdivisionlevel high --fileformat glb",
    }
    assert report["estimated_cost_cny"] == 2.40
    assert report["estimated_cost_usd"] == round(2.40 / 7.2, 4)
    assert report["api_contract"]["create"] == f"POST {BASE}"
    assert report["image"]["format"] == "png" and report["image"]["width"] == 512
    text = json.dumps(report)
    assert KEY not in text and "base64" not in text
    assert not (ark.posts or ark.task_reads or ark.downloads)
    assert not list(tmp_path.glob("*.json"))


def test_execute_with_dry_run_flag_sends_nothing(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch, key=None)
    result = _run(tmp_path, image, dry_run=True)
    assert result.success and result.cost_usd == 0.0
    assert result.data["valid"] is True
    assert "ARK_API_KEY is not set" in result.data["credential_problem"]
    assert not (ark.posts or ark.task_reads)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "inputs,message",
    [
        ({"file_format": "fbx"}, "file_format must be one of glb, obj, usd, usdz"),
        ({"subdivision_level": "ultra"}, "subdivision_level must be one of low, medium, high"),
        ({"image_url": "https://example.com/a.png"}, "exactly one of image_path or image_url"),
        ({"task_action": "delete"}, "task_action must be one of"),
        ({"timeout_seconds": 5}, "timeout_seconds must be between 30 and 3600"),
        ({"model": "bad model!"}, "model must be an Ark model id"),
        ({"output_path": ""}, "output_path is required"),
    ],
)
def test_invalid_inputs_are_refused_before_any_request(monkeypatch, tmp_path, image, inputs, message):
    ark = _Ark(monkeypatch)
    result = _run(tmp_path, image, **inputs)
    assert not result.success and message in result.error
    assert Seed3DArk().dry_run({"image_path": str(image), "output_path": str(tmp_path / "x"), **inputs})["valid"] is False
    assert not ark.posts


@pytest.mark.parametrize(
    "size,fmt,message",
    [
        ((200, 512), "PNG", "each side must be 300-6000 px"),
        ((6400, 3000), "PNG", "each side must be 300-6000 px"),
        ((2000, 600), "PNG", "width/height must be between 0.4 and 2.5"),
        ((512, 512), "PPM", "Ark accepts jpeg, png, webp, bmp, tiff, gif"),
    ],
)
def test_images_outside_ark_limits_are_refused(monkeypatch, tmp_path, size, fmt, message):
    ark = _Ark(monkeypatch)
    path = tmp_path / "bad.img"
    path.write_bytes(_image_bytes(size, fmt))
    result = _run(tmp_path, path)
    assert not result.success and message in result.error
    assert not ark.posts


def test_missing_unreadable_and_oversized_images_are_refused(monkeypatch, tmp_path):
    ark = _Ark(monkeypatch)
    assert "image not found" in _run(tmp_path, tmp_path / "nope.png").error
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image")
    assert "not a readable image" in _run(tmp_path, junk).error
    monkeypatch.setattr(images, "MAX_IMAGE_BYTES", 10)
    assert "under 30 MB" in _run(tmp_path, junk).error
    assert not ark.posts


@pytest.mark.parametrize(
    "url,message",
    [
        ("ftp://example.com/a.png", "public http(s) URL"),
        ("http://localhost/a.png", "reachable from the public internet"),
        ("http://192.168.1.4/a.png", "reachable from the public internet"),
        ("http://[::1]/a.png", "reachable from the public internet"),
        ("data:image/jpg;base64,AAAA", "is not accepted; use lowercase"),
        ("data:image/PNG;base64,AAAA", "is not accepted; use lowercase"),
        ("data:image/png;base64,***", "not valid base64"),
        ("data:text/plain;base64,AAAA", "must look like data:image/"),
    ],
)
def test_image_urls_ark_cannot_use_are_refused(monkeypatch, tmp_path, url, message):
    ark = _Ark(monkeypatch)
    result = Seed3DArk().execute({"image_url": url, "output_path": str(tmp_path / "hero.glb")})
    assert not result.success and message in result.error
    assert not ark.posts


def test_data_uri_must_match_its_declared_format(monkeypatch, tmp_path):
    ark = _Ark(monkeypatch)
    encoded = base64.b64encode(_image_bytes()).decode("ascii")
    tool = Seed3DArk()
    wrong = tool.execute({"image_url": f"data:image/jpeg;base64,{encoded}", "output_path": str(tmp_path / "a.glb")})
    assert "says jpeg but the image is png" in wrong.error and not ark.posts
    right = tool.execute({"image_url": f"data:image/png;base64,{encoded}", "output_path": str(tmp_path / "a.glb")})
    assert right.success
    assert ark.posts[0]["content"][1]["image_url"]["url"] == f"data:image/png;base64,{encoded}"
    assert "base64" not in _everything(right)


def test_missing_or_prefixed_key_fails_without_a_request(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch, key=None)
    result = _run(tmp_path, image)
    assert not result.success and "ARK_API_KEY is not set" in result.error
    monkeypatch.setenv("ARK_API_KEY", "Bearer sk-secret-value")
    prefixed = _run(tmp_path, image)
    assert "remove the 'Bearer ' prefix" in prefixed.error and "sk-secret-value" not in prefixed.error
    assert not ark.posts and not _job(tmp_path).exists()


def test_base_url_override_must_be_https(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch)
    monkeypatch.setenv("ARK_BASE_URL", "http://ark.example.com/api/v3")
    result = _run(tmp_path, image)
    assert not result.success and "ARK_BASE_URL must be an https:// URL" in result.error
    assert not ark.posts


# --- generate -------------------------------------------------------------------


def test_generate_defaults_to_medium_glb_and_stores_the_model(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch, tasks=[_task("queued"), _task("running"), _task()])
    result = _run(tmp_path, image)
    output = tmp_path / "out" / "hero.glb"

    assert result.success, result.error
    assert len(ark.posts) == 1
    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    assert ark.posts[0] == {
        "model": "doubao-seed3d-2-0-260328",
        "content": [
            {"type": "text", "text": "--subdivisionlevel medium --fileformat glb"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
        ],
    }
    assert ark.task_reads == [f"{BASE}/{TASK_ID}"] * 3
    assert ark.clock.sleeps == [10, 10]
    # The signed URL is its own credential: no API key, no automatic redirects.
    assert ark.downloads == [(FILE_URL, {"headers": None, "allow_redirects": False, "stream": True})]

    assert output.read_bytes() == GLB
    assert result.data["output"] == str(output)
    assert result.data["files"] == [str(output)]
    assert result.data["task_id"] == TASK_ID
    assert result.data["file_format"] == "glb" and result.data["subdivision_level"] == "medium"
    assert result.data["cost_cny"] == 2.40 and result.cost_usd == round(2.40 / 7.2, 4)
    assert result.model == "doubao-seed3d-2-0-260328"
    manifest = json.loads((tmp_path / "out" / "hero.provenance.json").read_text(encoding="utf-8"))
    assert manifest["task_id"] == TASK_ID
    assert manifest["parameters"] == {"subdivision_level": "medium", "face_count": 500000, "file_format": "glb"}
    assert manifest["price_cny_per_generation"] == 2.40 and "billing_note" not in result.data
    assert manifest["image"]["path"] == str(image)
    assert result.artifacts == [str(output), str(tmp_path / "out" / "hero.provenance.json")]
    assert not _job(tmp_path).exists()
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["hero.glb", "hero.provenance.json"]
    leaked = _everything(result) + json.dumps(manifest)
    assert SIGNATURE not in leaked and KEY not in leaked and "base64," not in leaked


@pytest.mark.parametrize("level,file_format", [("low", "obj"), ("high", "usd"), ("medium", "usdz"), ("HIGH", "GLB")])
def test_face_tier_and_format_are_sent_as_text_flags(monkeypatch, tmp_path, image, level, file_format):
    ark = _Ark(monkeypatch, tasks=[_task("running")])
    result = _run(tmp_path, image, subdivision_level=level, file_format=file_format, wait=False)
    assert result.success and result.data["status"] == "queued" and result.cost_usd == 0.0
    assert ark.posts[0]["content"][0]["text"] == (
        f"--subdivisionlevel {level.lower()} --fileformat {file_format.lower()}"
    )
    assert not ark.task_reads
    assert json.loads(_job(tmp_path).read_text())["task_id"] == TASK_ID


def test_public_image_url_is_passed_through_and_its_query_is_not_stored(monkeypatch, tmp_path):
    ark = _Ark(monkeypatch)
    url = "https://cdn.example.com/concepts/robot.png?token=image-secret"
    result = Seed3DArk().execute({"image_url": url, "output_path": str(tmp_path / "robot.glb")})
    assert result.success
    assert ark.posts[0]["content"][1] == {"type": "image_url", "image_url": {"url": url}}
    manifest = (tmp_path / "robot.provenance.json").read_text(encoding="utf-8")
    assert "https://cdn.example.com/concepts/robot.png" in manifest
    assert "image-secret" not in manifest + _everything(result)


def test_model_override_from_env_and_input(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch)
    monkeypatch.setenv("ARK_SEED3D_MODEL", "ep-20261220-env")
    _run(tmp_path, image, wait=False)
    assert ark.posts[0]["model"] == "ep-20261220-env"
    report = Seed3DArk().dry_run(
        {"image_path": str(image), "output_path": str(tmp_path / "b.glb"), "model": "ep-20261220-input"}
    )
    assert report["model"] == "ep-20261220-input"
    assert report["cost_estimate_status"] == "assumed_seed3d_2_0_price"


def test_obj_archive_keeps_its_companion_files_together(monkeypatch, tmp_path, image):
    bundle = _zip({"model.obj": b"mtllib model.mtl\n", "model.mtl": b"map_Kd textures/albedo.png\n",
                   "textures/albedo.png": b"png"})
    ark = _Ark(monkeypatch, tasks=[_task(file_format="obj")], downloads={FILE_URL: _Response(content=bundle)})
    result = _run(tmp_path, image, file_format="obj", keep_archive=True)
    files_dir = tmp_path / "out" / "hero_files"
    assert result.success, result.error
    assert result.data["output"] == str(files_dir / "model.obj")
    assert result.data["files_dir"] == str(files_dir)
    assert (files_dir / "textures" / "albedo.png").read_bytes() == b"png"
    assert len(result.data["files"]) == 3
    assert result.data["archive"] == str(tmp_path / "out" / "hero.seed3d.zip")
    assert (tmp_path / "out" / "hero.seed3d.zip").read_bytes() == bundle
    assert (files_dir / "model.provenance.json").exists()
    assert len(ark.posts) == 1


def test_glb_with_extra_files_still_lands_at_output_path(monkeypatch, tmp_path, image):
    bundle = _zip({"result/model.glb": GLB, "result/preview.png": b"png"})
    _Ark(monkeypatch, downloads={FILE_URL: _Response(content=bundle)})
    result = _run(tmp_path, image)
    assert result.success, result.error
    assert result.data["output"] == str(tmp_path / "out" / "hero.glb")
    assert (tmp_path / "out" / "hero.glb").read_bytes() == GLB
    assert (tmp_path / "out" / "hero_files" / "result" / "preview.png").exists()


def test_usdz_result_that_is_the_package_itself_is_stored_whole(monkeypatch, tmp_path, image):
    package = _zip({"model.usdc": b"usd", "0/texture.png": b"png"})
    _Ark(monkeypatch, tasks=[_task(file_format="usdz")], downloads={FILE_URL: _Response(content=package)})
    result = _run(tmp_path, image, file_format="usdz")
    assert result.success, result.error
    assert (tmp_path / "out" / "hero.usdz").read_bytes() == package
    assert not (tmp_path / "out" / "hero_files").exists()


def test_bare_glb_download_is_accepted(monkeypatch, tmp_path, image):
    _Ark(monkeypatch, downloads={FILE_URL: _Response(content=GLB)})
    result = _run(tmp_path, image)
    assert result.success and (tmp_path / "out" / "hero.glb").read_bytes() == GLB


def test_format_mismatch_is_reported_and_the_real_format_is_used(monkeypatch, tmp_path, image):
    _Ark(monkeypatch, tasks=[_task(file_format="glb")])
    result = _run(tmp_path, image, file_format="obj")
    assert result.success
    assert result.data["output"].endswith("hero.glb")
    assert result.data["warnings"] == ["asked for obj but Ark produced glb"]


def test_existing_output_is_not_overwritten_or_paid_for_again(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch)
    output = tmp_path / "out" / "hero.glb"
    output.parent.mkdir()
    output.write_bytes(b"approved asset")
    result = _run(tmp_path, image)
    assert not result.success and "already exists; pass overwrite: true" in result.error
    assert not ark.posts and output.read_bytes() == b"approved asset"
    assert _run(tmp_path, image, overwrite=True).success
    assert output.read_bytes() == GLB


# --- no duplicate submissions ---------------------------------------------------


def test_rejected_create_is_reported_once_and_may_be_resubmitted(monkeypatch, tmp_path, image):
    rejection = _Response({"error": {"code": "InvalidParameter", "message": f"bad image for key {KEY}"}}, 400)
    ark = _Ark(monkeypatch, create=lambda: rejection)
    result = _run(tmp_path, image)
    assert not result.success and result.cost_usd == 0.0
    assert "HTTP 400 InvalidParameter" in result.error and "no task was created" in result.error
    assert KEY not in result.error
    assert len(ark.posts) == 1 and not ark.task_reads
    assert json.loads(_job(tmp_path).read_text())["status"] == "rejected"
    _run(tmp_path, image)
    assert len(ark.posts) == 2


@pytest.mark.parametrize(
    "create",
    [
        lambda: (_ for _ in ()).throw(requests.ReadTimeout(f"timed out for {KEY}")),
        lambda: (_ for _ in ()).throw(requests.ConnectionError("reset by peer")),
        lambda: _Response({"error": {"code": "InternalServiceError", "message": "oops"}}, 500),
        lambda: _Response({}, 408),
        lambda: _Response({"unexpected": True}),
    ],
)
def test_unconfirmed_create_is_never_resubmitted_automatically(monkeypatch, tmp_path, image, create):
    ark = _Ark(monkeypatch, create=create)
    first = _run(tmp_path, image)
    assert not first.success and first.data["create_unconfirmed"] is True
    assert "check the Ark console task list" in first.error and KEY not in first.error
    assert len(ark.posts) == 1

    second = _run(tmp_path, image)
    assert not second.success and second.data["resubmit_blocked"] is True
    assert "not submitting a second paid task" in second.error
    assert len(ark.posts) == 1
    assert Seed3DArk().dry_run(
        {"image_path": str(image), "output_path": str(tmp_path / "out" / "hero")}
    )["blocked_by_open_job"] is True

    _run(tmp_path, image, allow_resubmit=True)
    assert len(ark.posts) == 2


def test_task_id_survives_a_job_record_that_cannot_be_saved(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch)
    real_write = jobs.write_job

    def full_disk(path, record):
        if record.get("task_id"):
            raise OSError(28, "No space left on device")
        real_write(path, record)

    monkeypatch.setattr(jobs, "write_job", full_disk)
    result = _run(tmp_path, image)
    assert not result.success and result.data["task_id"] == TASK_ID
    assert f"task {TASK_ID} was created" in result.error and "Do not submit it again" in result.error
    assert len(ark.posts) == 1 and not ark.task_reads
    monkeypatch.setattr(jobs, "write_job", real_write)
    assert _run(tmp_path, image).data["resubmit_blocked"] is True
    assert len(ark.posts) == 1


def test_concurrent_run_that_claimed_the_output_first_wins(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch)
    other = {"status": "queued", "task_id": "cgt-other-run"}
    real_read = jobs.read_job
    reads = []

    def racing_read(path):
        # The first look finds nothing; the other run's record lands right after it.
        reads.append(path)
        if len(reads) == 1:
            jobs.write_job(path, other)
            return None
        return real_read(path)

    monkeypatch.setattr(jobs, "read_job", racing_read)
    result = _run(tmp_path, image)
    assert not result.success and result.data["resubmit_blocked"] is True
    assert result.data["task_id"] == "cgt-other-run"
    assert not ark.posts
    assert json.loads(_job(tmp_path).read_text()) == other


def test_deliberate_resubmit_remembers_the_earlier_task(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch, tasks=[_task("running")])
    _run(tmp_path, image, wait=False)
    _run(tmp_path, image, wait=False, allow_resubmit=True)
    assert len(ark.posts) == 2
    assert json.loads(_job(tmp_path).read_text())["previous_task_ids"] == [TASK_ID]


def test_connect_timeout_means_nothing_was_sent(monkeypatch, tmp_path, image):
    def create():
        raise requests.ConnectTimeout("no route")

    ark = _Ark(monkeypatch, create=create)
    result = _run(tmp_path, image)
    assert "no task was created" in result.error
    _run(tmp_path, image)
    assert len(ark.posts) == 2


def test_poll_timeout_keeps_the_task_and_blocks_a_second_submission(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch, tasks=[_task("running")])
    timed_out = _run(tmp_path, image, timeout_seconds=30, poll_interval_seconds=10)
    assert not timed_out.success and timed_out.cost_usd == 0.0
    assert timed_out.data["task_id"] == TASK_ID
    assert "still in progress after 30 seconds" in timed_out.error and "do not submit it again" in timed_out.error
    assert ark.clock.sleeps == [10, 10, 10]

    again = _run(tmp_path, image)
    assert again.data["resubmit_blocked"] is True and again.data["task_id"] == TASK_ID
    assert len(ark.posts) == 1

    ark._tasks = [_task()]
    collected = Seed3DArk().execute({"task_action": "query", "output_path": str(tmp_path / "out" / "hero")})
    assert collected.success, collected.error
    assert (tmp_path / "out" / "hero.glb").read_bytes() == GLB
    assert collected.data["cost_cny"] == 2.40
    assert len(ark.posts) == 1 and not _job(tmp_path).exists()


def test_transient_read_failures_are_retried_without_a_new_task(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch, tasks=[
        requests.ConnectionError("blip"), _Response({}, 429), _Response({}, 503), _task("running"), _task(),
    ])
    result = _run(tmp_path, image)
    assert result.success, result.error
    assert len(ark.posts) == 1 and len(ark.task_reads) == 5


def test_unreadable_task_stops_polling_and_keeps_the_task_id(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch, tasks=[_Response({"error": {"code": "AccessDenied", "message": "no"}}, 403)])
    result = _run(tmp_path, image)
    assert not result.success and "HTTP 403 AccessDenied" in result.error
    assert result.data["task_id"] == TASK_ID and len(ark.task_reads) == 1
    assert _run(tmp_path, image).data["resubmit_blocked"] is True
    assert len(ark.posts) == 1


def test_unknown_status_is_an_error_not_a_resubmission(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch, tasks=[_task("paused")])
    result = _run(tmp_path, image)
    assert "unknown status: paused" in result.error and len(ark.posts) == 1


@pytest.mark.parametrize("status", ["failed", "cancelled", "expired"])
def test_unsuccessful_task_is_not_billed_and_may_be_resubmitted(monkeypatch, tmp_path, image, status):
    error = {"code": "InputImageSensitiveContentDetected", "message": "image rejected"}
    ark = _Ark(monkeypatch, tasks=[_task(status, error=error)])
    result = _run(tmp_path, image)
    assert not result.success and result.cost_usd == 0.0 and result.data["cost_cny"] == 0.0
    assert f"task {TASK_ID} {status}: InputImageSensitiveContentDetected: image rejected" in result.error
    assert not ark.downloads
    _run(tmp_path, image)
    assert len(ark.posts) == 2


# --- safe download --------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://ark-content.tos-cn-beijing.volces.com/r.zip?sig=abc",
        "https://127.0.0.1/r.zip?sig=abc",
        "https://10.0.0.8/r.zip?sig=abc",
        "https://169.254.169.254/latest/meta-data?sig=abc",
        "https://user:pw@files.example.com/r.zip?sig=abc",
        "file:///etc/passwd",
        "",
    ],
)
def test_unsafe_result_urls_are_never_fetched(monkeypatch, tmp_path, image, url):
    ark = _Ark(monkeypatch, tasks=[_task(url=url)])
    result = _run(tmp_path, image)
    assert not result.success and not ark.downloads
    assert "succeeded and was billed" in result.error and "Do not submit it again" in result.error
    assert result.data["cost_cny"] == 2.40 and result.cost_usd == round(2.40 / 7.2, 4)
    assert "sig=abc" not in _everything(result) and "user:pw" not in _everything(result)
    assert _run(tmp_path, image).data["resubmit_blocked"] is True
    assert len(ark.posts) == 1


@pytest.mark.parametrize("address", ["127.0.0.1", "10.1.2.3", "169.254.169.254", "::1"])
def test_result_host_that_resolves_to_a_private_address_is_not_fetched(monkeypatch, tmp_path, image, address):
    ark = _Ark(monkeypatch)
    ark.dns["ark-content.tos-cn-beijing.volces.com"] = address
    result = _run(tmp_path, image)
    assert not result.success and "does not point at a public host" in result.error
    assert not ark.downloads


def test_numeric_host_forms_of_loopback_are_not_fetched(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch, tasks=[_task(url="https://2130706433/r.zip?sig=abc")])
    ark.dns["2130706433"] = "127.0.0.1"
    result = _run(tmp_path, image)
    assert not result.success and not ark.downloads


def test_https_redirects_are_followed_one_checked_hop_at_a_time(monkeypatch, tmp_path, image):
    final = "https://cdn.volces.com/final.zip?sig=second"
    ark = _Ark(monkeypatch, downloads={
        FILE_URL: _Response(status_code=302, headers={"Location": final}),
        final: _Response(content=_zip({"model.glb": GLB})),
    })
    result = _run(tmp_path, image)
    assert result.success, result.error
    assert [url for url, _ in ark.downloads] == [FILE_URL, final]
    assert all(options["allow_redirects"] is False for _, options in ark.downloads)


@pytest.mark.parametrize("location", ["http://cdn.volces.com/final.zip", "https://192.168.0.1/final.zip"])
def test_redirects_to_unsafe_targets_are_refused(monkeypatch, tmp_path, image, location):
    ark = _Ark(monkeypatch, downloads={FILE_URL: _Response(status_code=302, headers={"Location": location})})
    result = _run(tmp_path, image)
    assert not result.success and "refusing to fetch it" in result.error
    assert [url for url, _ in ark.downloads] == [FILE_URL]


def test_redirect_loops_stop(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch, downloads={FILE_URL: _Response(status_code=302, headers={"Location": FILE_URL})})
    result = _run(tmp_path, image)
    assert "redirected too many times" in result.error and len(ark.downloads) == archive.MAX_REDIRECTS + 1


def test_failed_download_does_not_leak_the_signed_url_and_is_collected_later_for_free(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch, downloads={FILE_URL: requests.ConnectionError(f"Max retries exceeded with url: {FILE_URL}")})
    failed = _run(tmp_path, image)
    assert not failed.success and "did not complete (ConnectionError)" in failed.error
    assert SIGNATURE not in _everything(failed)
    assert failed.data["cost_cny"] == 2.40
    assert not (tmp_path / "out" / "hero.glb").exists()
    assert not list((tmp_path / "out").glob("*.part"))

    ark._downloads = {FILE_URL: _Response(content=_zip({"model.glb": GLB}))}
    collected = Seed3DArk().execute({"task_action": "query", "output_path": str(tmp_path / "out" / "hero.glb")})
    assert collected.success, collected.error
    # The generation was already reported as billed by the first call.
    assert collected.data["cost_cny"] == 0.0 and collected.cost_usd == 0.0
    assert len(ark.posts) == 1


def test_download_http_error_and_empty_body(monkeypatch, tmp_path, image):
    _Ark(monkeypatch, downloads={FILE_URL: _Response(status_code=403)})
    assert "download failed (HTTP 403)" in _run(tmp_path, image).error
    _Ark(monkeypatch, downloads={FILE_URL: _Response(content=b"")})
    assert "download was empty" in _run(tmp_path, image, allow_resubmit=True).error


def test_oversized_download_is_abandoned(monkeypatch, tmp_path, image):
    _Ark(monkeypatch)
    monkeypatch.setattr(archive, "MAX_DOWNLOAD_BYTES", 8)
    result = _run(tmp_path, image)
    assert "larger than 2 GB" in result.error
    assert not list((tmp_path / "out").glob("*.part")) and not (tmp_path / "out" / "hero.glb").exists()


def _symlink_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        link = zipfile.ZipInfo("model.glb")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        bundle.writestr(link, "/etc/passwd")
    return buffer.getvalue()


@pytest.mark.parametrize(
    "bundle,message",
    [
        (_zip({"../../escaped.glb": GLB, "model.glb": GLB}), "unsafe file path"),
        (_zip({"/abs/model.glb": GLB}), "unsafe file path"),
        (_zip({"C:\\temp\\model.glb": GLB}), "unsafe file path"),
        (_symlink_zip(), "symbolic link"),
        (_zip({"readme.txt": b"no model here"}), "has no .glb file"),
        (_zip({"model.glb": b"not a glb"}), "not a binary glTF file"),
        (b"<html>error page</html>", "neither a zip archive nor a GLB file"),
    ],
)
def test_hostile_or_wrong_archives_are_contained_and_kept(monkeypatch, tmp_path, image, bundle, message):
    ark = _Ark(monkeypatch, downloads={FILE_URL: _Response(content=bundle)})
    result = _run(tmp_path, image)
    kept = tmp_path / "out" / "hero.seed3d.zip"
    assert not result.success and message in result.error
    assert f"kept at {kept}" in result.error and kept.read_bytes() == bundle
    assert result.data["cost_cny"] == 2.40
    assert not (tmp_path / "escaped.glb").exists() and not (tmp_path.parent / "escaped.glb").exists()
    assert not (tmp_path / "out" / "hero.glb").exists()
    assert not (tmp_path / "out" / "hero_files").exists() and not (tmp_path / "out" / "hero_files.part").exists()
    assert len(ark.posts) == 1


@pytest.mark.parametrize("failure", [NotImplementedError("compression type 99"), RuntimeError("password required")])
def test_any_unpack_failure_keeps_the_paid_archive_and_reports_the_charge(monkeypatch, tmp_path, image, failure):
    bundle = _zip({"model.glb": GLB})
    ark = _Ark(monkeypatch, downloads={FILE_URL: _Response(content=bundle)})

    def broken(*_args):
        raise failure

    monkeypatch.setattr(archive, "_extract", broken)
    result = _run(tmp_path, image)
    assert not result.success and type(failure).__name__ in result.error
    assert (tmp_path / "out" / "hero.seed3d.zip").read_bytes() == bundle
    assert result.data["task_id"] == TASK_ID and result.data["cost_cny"] == 2.40
    assert json.loads(_job(tmp_path).read_text())["status"] == "succeeded"
    assert len(ark.posts) == 1


def test_dot_member_is_refused_not_crashed_on(monkeypatch, tmp_path, image):
    _Ark(monkeypatch, downloads={FILE_URL: _Response(content=_zip({".": b"x", "model.glb": GLB}))})
    result = _run(tmp_path, image)
    assert not result.success and "unsafe file path" in result.error and "kept at" in result.error


def test_provenance_failure_still_reports_the_charge_and_task(monkeypatch, tmp_path, image):
    _Ark(monkeypatch)

    def no_manifest(*_args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Seed3DArk, "_write_provenance", staticmethod(no_manifest))
    result = _run(tmp_path, image)
    assert not result.success and "succeeded and was billed" in result.error
    assert result.data["task_id"] == TASK_ID and result.data["cost_cny"] == 2.40


def test_unexpected_exception_becomes_a_failed_result(monkeypatch, tmp_path, image):
    _Ark(monkeypatch)

    def boom(*_args, **_kwargs):
        raise KeyError(f"surprise {KEY}")

    monkeypatch.setattr(client, "create_task", boom)
    result = _run(tmp_path, image)
    assert not result.success and "unexpected KeyError" in result.error and KEY not in result.error


def test_archive_that_unpacks_too_large_is_stopped(monkeypatch, tmp_path, image):
    _Ark(monkeypatch, downloads={FILE_URL: _Response(content=_zip({"model.glb": GLB + b"\0" * 4096}))})
    monkeypatch.setattr(archive, "MAX_EXTRACTED_BYTES", 1024)
    assert "unpacks to more than 4 GB" in _run(tmp_path, image).error
    monkeypatch.setattr(archive, "MAX_MEMBERS", 0)
    assert "more than 0 files" in _run(tmp_path, image, allow_resubmit=True, overwrite=True).error


# --- query and cancel -----------------------------------------------------------


def test_query_reports_status_without_the_signed_url(monkeypatch):
    ark = _Ark(monkeypatch)
    result = Seed3DArk().execute({"task_action": "query", "task_id": TASK_ID})
    assert result.success and result.cost_usd == 0.0
    assert result.data["status"] == "succeeded" and result.data["result_available"] is True
    assert result.data["usage"] == {"completion_tokens": 30000, "total_tokens": 30000}
    assert SIGNATURE not in _everything(result) and "file_url" not in _everything(result)
    assert not ark.posts and not ark.downloads


def test_query_by_task_id_collects_in_the_format_ark_reports(monkeypatch, tmp_path):
    bundle = _zip({"scene.usd": b"usd"})
    ark = _Ark(monkeypatch, tasks=[_task(file_format="usd")], downloads={FILE_URL: _Response(content=bundle)})
    result = Seed3DArk().execute({"task_action": "query", "task_id": TASK_ID, "output_path": str(tmp_path / "prop")})
    assert result.success, result.error
    assert (tmp_path / "prop.usd").read_bytes() == b"usd"
    # No job record ties this task to the call, so the charge is described, not counted again.
    assert result.data["cost_cny"] == 0.0 and result.cost_usd == 0.0
    assert "Ark billed CNY 2.40 when this task succeeded" in result.data["billing_note"]
    assert not ark.posts


def test_query_passes_on_only_redacted_provider_text(monkeypatch):
    error = {"code": "DownloadFailed", "message": f"could not fetch {FILE_URL} with {KEY}"}
    _Ark(monkeypatch, tasks=[{**_task("failed", error=error), "model": f"m {FILE_URL}", "usage": {"note": KEY}}])
    result = Seed3DArk().execute({"task_action": "query", "task_id": TASK_ID})
    assert result.success and result.data["status"] == "failed"
    assert "DownloadFailed" in result.data["error"]
    assert result.data["model"] is None and result.data["usage"] == {}
    assert SIGNATURE not in _everything(result) and KEY not in _everything(result)


def test_collecting_an_already_collected_task_reports_no_second_charge(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch)
    assert _run(tmp_path, image).cost_usd == round(2.40 / 7.2, 4)
    again = Seed3DArk().execute(
        {"task_action": "query", "task_id": TASK_ID, "output_path": str(tmp_path / "out" / "hero.glb")}
    )
    assert not again.success and "already exists" in again.error
    assert again.cost_usd == 0.0 and again.data["cost_cny"] == 0.0
    assert len(ark.posts) == 1


def test_query_retries_transient_reads_then_gives_up(monkeypatch):
    ark = _Ark(monkeypatch, tasks=[_Response({}, 502)])
    result = Seed3DArk().execute({"task_action": "query", "task_id": TASK_ID})
    assert not result.success and "could not be read after 3 attempts (HTTP 502)" in result.error
    assert len(ark.task_reads) == 3


@pytest.mark.parametrize("inputs", [{}, {"task_id": "../etc"}, {"task_id": "a b"}])
def test_query_and_cancel_need_a_valid_task_id(monkeypatch, inputs):
    ark = _Ark(monkeypatch)
    for action in ("query", "cancel"):
        result = Seed3DArk().execute({"task_action": action, **inputs})
        assert not result.success and "task_id is" in result.error
    assert not ark.task_reads and not ark.deletes


def test_cancel_only_deletes_queued_tasks(monkeypatch, tmp_path, image):
    ark = _Ark(monkeypatch, tasks=[_task("queued")])
    _run(tmp_path, image, wait=False)
    cancelled = Seed3DArk().execute({"task_action": "cancel", "output_path": str(tmp_path / "out" / "hero")})
    assert cancelled.success and ark.deletes == [f"{BASE}/{TASK_ID}"]
    assert json.loads(_job(tmp_path).read_text())["status"] == "cancelled"

    for status in ("running", "succeeded", "failed"):
        ark._tasks = [_task(status)]
        refused = Seed3DArk().execute({"task_action": "cancel", "task_id": TASK_ID})
        assert not refused.success and "can cancel only queued tasks" in refused.error
    assert len(ark.deletes) == 1


# --- redaction ------------------------------------------------------------------


def test_safe_text_redacts_keys_signed_urls_and_data_uris(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", KEY)
    text = client.safe_text(
        f"GET {FILE_URL} failed; Authorization: Bearer other-token; key={KEY}; "
        "image data:image/png;base64,QUJDRA== sent"
    )
    assert SIGNATURE not in text and KEY not in text and "other-token" not in text and "QUJDRA" not in text
    assert "https://ark-content.tos-cn-beijing.volces.com/seed3d/result.zip?[redacted]" in text


# --- registration and documentation ---------------------------------------------


def test_asset_stages_and_docs_list_the_tool():
    import yaml

    for name in ("animation", "cinematic"):
        manifest = yaml.safe_load(Path(f"pipeline_defs/{name}.yaml").read_text(encoding="utf-8"))
        listed = [stage for stage in manifest["stages"] if "seed3d_ark" in stage.get("tools_available", [])]
        assert [stage["name"] for stage in listed] == ["assets"]
    providers = Path("docs/PROVIDERS.md").read_text(encoding="utf-8")
    assert "### Volcengine Ark — Seed3D Image-to-3D" in providers
    assert "doubao-seed3d-2-0-260328" in providers and '"task_action": "query"' in providers
    skill = Path(".agents/skills/3d-asset-generation/SKILL.md").read_text(encoding="utf-8")
    assert "`seed3d_ark`" in skill and "allow_resubmit" in skill
    assert "ARK_SEED3D_MODEL" in Path(".env.example").read_text(encoding="utf-8")
    assert "3d-asset-generation" in Seed3DArk.agent_skills
