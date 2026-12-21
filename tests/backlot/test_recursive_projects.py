"""Server tests for nested projects: one root, any depth, path-based ids.

Covers the whole surface a deep project touches — library list, board state,
media, thumbnails, UI links, SSE/watcher cache invalidation, old links — and
the boundaries that must hold: no traversal, no symlink escape, no writes.
"""

from __future__ import annotations

import io
import json
import os
import re
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from backlot import __main__ as cli_mod
from backlot import server as server_mod
from backlot import state as state_mod

UI_DIR = Path(server_mod.__file__).resolve().parent / "ui"

TWO = "冷笑话/日记"
THREE_SERIES = "现代诗/日记系列/日记"
THREE_WORKSPACE = "宣传片/intro-30s/OpenMontage工程"
DEEPER = "动画短片/2026/十二月/墩墩/第 1 集"
FLAT = "flat-film"
LIGHT = "模型测试/demos"
ALL_STANDARD = [TWO, THREE_SERIES, THREE_WORKSPACE, DEEPER, FLAT]


@pytest.fixture
def projects_root(tmp_path, monkeypatch):
    root = tmp_path / "videos"
    root.mkdir()
    monkeypatch.setattr(state_mod, "PROJECTS_DIR", root)
    monkeypatch.setattr(server_mod, "PROJECTS_DIR", root)
    monkeypatch.setattr(server_mod, "_summary_cache", {})
    monkeypatch.setattr(server_mod, "project_index", server_mod.ProjectIndex())
    monkeypatch.setattr(server_mod, "_PROJECTS_ROOT_STR", os.path.normcase(str(root.resolve())))
    monkeypatch.setattr(server_mod, "THUMB_CACHE_DIR", tmp_path / "thumbs")
    monkeypatch.delenv("OPENMONTAGE_PROJECTS_EXCLUDE", raising=False)
    return root


@pytest.fixture
def client(projects_root, monkeypatch):
    async def no_watch():
        return None

    monkeypatch.setattr(server_mod, "_watch_projects", no_watch)
    with TestClient(server_mod.create_app(), base_url="http://127.0.0.1:4750") as c:
        yield c


def _png_bytes(color: tuple[int, int, int] = (200, 40, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (24, 16), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_project(root: Path, rel: str, title: str | None = None) -> Path:
    project = root / rel
    for sub in ("artifacts", "assets/images", "renders"):
        (project / sub).mkdir(parents=True, exist_ok=True)
    (project / "project.json").write_text(
        json.dumps({"title": title or project.name, "pipeline_type": "cinematic"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (project / "checkpoint_script.json").write_text(
        json.dumps({"stage": "script", "status": "awaiting_human", "artifacts": {}}),
        encoding="utf-8",
    )
    (project / "assets" / "images" / "海报 1.png").write_bytes(_png_bytes())
    (project / "renders" / "final.mp4").write_bytes(b"0123456789")
    return project


def _make_library(root: Path) -> dict[str, Path]:
    projects = {rel: _make_project(root, rel, title="日记" if rel.endswith("日记") else None)
                for rel in ALL_STANDARD}
    light = root / LIGHT
    (light / "renders").mkdir(parents=True)
    (light / "renders" / "code-to-screen.mp4").write_bytes(b"lightweight")
    projects[LIGHT] = light
    # Things that must never show up as projects.
    (root / "宣传片" / "intro-30s" / "renders").mkdir()
    (root / "宣传片" / "intro-30s" / "素材" / "b-roll" / "renders").mkdir(parents=True)
    (root / "制作素材" / "clip-pack" / "renders").mkdir(parents=True)
    (root / "制作素材" / "clip-pack" / "renders" / "part-1.mp4").write_bytes(b"x")
    (root / "参考片" / "dataset").mkdir(parents=True)
    (root / "tmp" / "scratch").mkdir(parents=True)
    (root / "tmp" / "scratch" / "project.json").write_text("{}", encoding="utf-8")
    (root / "library-index.csv").write_text("a,b\n", encoding="utf-8")
    return projects


def _url(prefix: str, project_id: str, rest: str = "") -> str:
    tail = f"/{quote(rest, safe='/')}" if rest else ""
    return f"{prefix}/{quote(project_id, safe='/')}{tail}"


class TestLibraryList:
    def test_lists_every_depth_and_nothing_else(self, client, projects_root):
        _make_library(projects_root)
        body = client.get("/api/projects").json()
        assert sorted(p["project_id"] for p in body) == sorted(ALL_STANDARD + [LIGHT])

    def test_same_named_projects_are_distinct_with_relative_paths(self, client, projects_root):
        _make_library(projects_root)
        by_id = {p["project_id"]: p for p in client.get("/api/projects").json()}
        twins = [by_id[TWO], by_id[THREE_SERIES]]
        assert [p["title"] for p in twins] == ["日记", "日记"]
        assert [p["name"] for p in twins] == ["日记", "日记"]
        assert [p["relative_path"] for p in twins] == [TWO, THREE_SERIES]
        assert [p["parent_path"] for p in twins] == ["冷笑话", "现代诗/日记系列"]
        assert by_id[FLAT]["parent_path"] is None
        assert by_id[FLAT]["relative_path"] == FLAT

    def test_listing_is_stable_between_calls(self, client, projects_root):
        _make_library(projects_root)
        first = sorted(p["project_id"] for p in client.get("/api/projects").json())
        second = sorted(p["project_id"] for p in client.get("/api/projects").json())
        assert first == second

    def test_poster_of_a_deep_project_is_servable(self, client, projects_root):
        _make_library(projects_root)
        by_id = {p["project_id"]: p for p in client.get("/api/projects").json()}
        for pid in (DEEPER, LIGHT):
            poster = by_id[pid]["poster"]
            assert poster, pid
            assert client.get(_url("/media", pid, poster)).status_code == 200

    def test_removed_project_drops_out_of_list_and_cache(self, client, projects_root):
        projects = _make_library(projects_root)
        assert len(client.get("/api/projects").json()) == 6
        (projects[TWO] / "project.json").unlink()
        (projects[TWO] / "checkpoint_script.json").unlink()
        (projects[TWO] / "renders" / "final.mp4").unlink()
        (projects[TWO] / "renders").rmdir()
        ids = [p["project_id"] for p in client.get("/api/projects").json()]
        assert TWO not in ids and len(ids) == 5
        assert TWO not in server_mod._summary_cache


class TestBoardState:
    @pytest.mark.parametrize("project_id", ALL_STANDARD + [LIGHT])
    def test_state_for_every_depth(self, client, projects_root, project_id):
        _make_library(projects_root)
        response = client.get(_url("/api/project", project_id) + "/state")
        assert response.status_code == 200
        body = response.json()
        assert body["project_id"] == project_id
        assert body["relative_path"] == project_id
        assert body["name"] == project_id.rsplit("/", 1)[-1]
        assert body["media"]["renders"]

    def test_state_accepts_fully_percent_encoded_id(self, client, projects_root):
        # The board fetches with encodeURIComponent(id): slashes arrive as %2F.
        _make_library(projects_root)
        response = client.get(f"/api/project/{quote(THREE_WORKSPACE, safe='')}/state")
        assert response.status_code == 200
        assert response.json()["project_id"] == THREE_WORKSPACE

    def test_same_named_projects_return_their_own_state(self, client, projects_root):
        projects = _make_library(projects_root)
        (projects[TWO] / "renders" / "only-in-jokes.mp4").write_bytes(b"x")
        jokes = client.get(_url("/api/project", TWO) + "/state").json()
        poems = client.get(_url("/api/project", THREE_SERIES) + "/state").json()
        assert jokes["parent_path"] == "冷笑话" and poems["parent_path"] == "现代诗/日记系列"
        assert len(jokes["media"]["renders"]) == 2
        assert len(poems["media"]["renders"]) == 1

    @pytest.mark.parametrize("not_a_project", [
        "冷笑话", "现代诗/日记系列", "宣传片/intro-30s", "模型测试", "制作素材",
        "制作素材/clip-pack", "宣传片/intro-30s/素材/b-roll", "参考片", "tmp/scratch",
        "flat-film/renders", "冷笑话/日记/assets", "冷笑话/nope", "nope",
    ])
    def test_non_projects_are_unknown(self, client, projects_root, not_a_project):
        _make_library(projects_root)
        assert client.get(_url("/api/project", not_a_project) + "/state").status_code == 404
        assert client.get(_url("/api/project", not_a_project) + "/events").status_code == 404

    def test_project_named_like_a_route_suffix(self, client, projects_root):
        _make_project(projects_root, "类型/state")
        _make_project(projects_root, "类型/events")
        assert client.get(_url("/api/project", "类型/state") + "/state").json()["project_id"] == "类型/state"
        assert client.get(_url("/api/project", "类型/events") + "/state").json()["project_id"] == "类型/events"


class TestFilesAndThumbnails:
    @pytest.mark.parametrize("project_id", ALL_STANDARD)
    def test_media_and_thumb_for_every_depth(self, client, projects_root, project_id):
        _make_library(projects_root)
        media = client.get(_url("/media", project_id, "renders/final.mp4"), headers={"Range": "bytes=2-5"})
        assert media.status_code == 206
        assert media.content == b"2345"
        thumb = client.get(_url("/thumb", project_id, "assets/images/海报 1.png") + "?w=320")
        assert thumb.status_code == 200
        assert thumb.headers["content-type"] == "image/jpeg"
        assert thumb.content.startswith(b"\xff\xd8")

    def test_lightweight_project_serves_its_render(self, client, projects_root):
        _make_library(projects_root)
        response = client.get(_url("/media", LIGHT, "renders/code-to-screen.mp4"))
        assert response.status_code == 200
        assert response.content == b"lightweight"

    def test_same_named_projects_serve_their_own_files(self, client, projects_root):
        projects = _make_library(projects_root)
        (projects[TWO] / "renders" / "final.mp4").write_bytes(b"jokes")
        (projects[THREE_SERIES] / "renders" / "final.mp4").write_bytes(b"poems")
        assert client.get(_url("/media", TWO, "renders/final.mp4")).content == b"jokes"
        assert client.get(_url("/media", THREE_SERIES, "renders/final.mp4")).content == b"poems"

    def test_same_named_projects_get_distinct_thumbnails(self, client, projects_root):
        projects = _make_library(projects_root)
        (projects[TWO] / "assets" / "images" / "海报 1.png").write_bytes(_png_bytes((250, 10, 10)))
        (projects[THREE_SERIES] / "assets" / "images" / "海报 1.png").write_bytes(_png_bytes((10, 10, 250)))
        red = client.get(_url("/thumb", TWO, "assets/images/海报 1.png")).content
        blue = client.get(_url("/thumb", THREE_SERIES, "assets/images/海报 1.png")).content
        assert red != blue
        assert len(list(server_mod.THUMB_CACHE_DIR.glob("*.jpg"))) == 2

    def test_thumbnails_are_cached_outside_the_library(self, client, projects_root):
        _make_library(projects_root)
        before = sorted(str(p) for p in projects_root.rglob("*"))
        assert client.get(_url("/thumb", DEEPER, "assets/images/海报 1.png")).status_code == 200
        assert sorted(str(p) for p in projects_root.rglob("*")) == before
        assert list(server_mod.THUMB_CACHE_DIR.glob("*.jpg"))

    @pytest.mark.parametrize("path", [
        "冷笑话/library-note.txt",          # file in a category folder
        "制作素材/clip-pack/renders/part-1.mp4",  # material folder
        "宣传片/intro-30s/renders/x.mp4",    # delivery wrapper, not the workspace
        "tmp/scratch/project.json",
        "library-index.csv",
        "nope/renders/final.mp4",
        "冷笑话/日记",                        # a project id with no file part
    ])
    def test_files_outside_projects_are_not_served(self, client, projects_root, path):
        _make_library(projects_root)
        (projects_root / "冷笑话" / "library-note.txt").write_text("private", encoding="utf-8")
        for prefix in ("/media", "/thumb"):
            assert client.get(f"{prefix}/{quote(path, safe='/')}").status_code == 404


class TestSafetyBoundaries:
    @pytest.mark.parametrize("file_part", [
        "%2E%2E/project.json",
        "%2E%2E/%2E%2E/library-index.csv",
        "renders/%2E%2E/%2E%2E/%2E%2E/library-index.csv",
        "%2E%2E/%2E%2E/现代诗/日记系列/日记/project.json",
    ])
    def test_traversal_out_of_a_deep_project_is_forbidden(self, client, projects_root, file_part):
        _make_library(projects_root)
        for prefix in ("/media", "/thumb"):
            response = client.get(f"{prefix}/{quote(TWO, safe='/')}/{file_part}")
            assert response.status_code == 403, (prefix, file_part)

    def test_traversal_cannot_reach_a_sibling_project_through_the_id(self, client, projects_root):
        _make_library(projects_root)
        response = client.get("/media/%E5%86%B7%E7%AC%91%E8%AF%9D/%2E%2E/flat-film/project.json")
        assert response.status_code == 404

    @pytest.mark.parametrize(("project_id", "status"), [
        ("冷笑话/../flat-film", 400),
        ("../videos/flat-film", 400),
        ("冷笑话\\日记", 400),
        ("C:", 400),
        ("冷笑话/C:/x", 400),
        ("冷笑话//日记", 400),
        ("./flat-film", 400),
    ])
    def test_malformed_ids_are_rejected(self, projects_root, project_id, status):
        _make_library(projects_root)
        with pytest.raises(HTTPException) as excinfo:
            server_mod._safe_project_dir(project_id)
        assert excinfo.value.status_code == status

    def test_encoded_traversal_in_api_id_is_rejected(self, client, projects_root):
        _make_library(projects_root)
        response = client.get("/api/project/%E5%86%B7%E7%AC%91%E8%AF%9D%2F..%2Fflat-film/state")
        assert response.status_code == 400

    def test_absolute_path_is_not_an_id(self, client, projects_root, tmp_path):
        _make_library(projects_root)
        outside = _make_project(tmp_path / "elsewhere", "secret")
        response = client.get(f"/api/project/{quote(str(outside), safe='')}/state")
        assert response.status_code in (400, 404)
        assert client.get(f"/media/{quote(str(outside), safe='')}/project.json").status_code == 404

    def test_symlinked_project_outside_root_is_invisible(self, client, projects_root, tmp_path):
        _make_library(projects_root)
        outside = _make_project(tmp_path / "elsewhere", "secret", title="Secret")
        (projects_root / "冷笑话" / "link-out").symlink_to(outside, target_is_directory=True)
        (projects_root / "top-link").symlink_to(outside, target_is_directory=True)
        (projects_root / "linked-category").symlink_to(tmp_path / "elsewhere", target_is_directory=True)

        ids = [p["project_id"] for p in client.get("/api/projects").json()]
        assert sorted(ids) == sorted(ALL_STANDARD + [LIGHT])
        for pid in ("冷笑话/link-out", "top-link", "linked-category/secret"):
            assert client.get(_url("/api/project", pid) + "/state").status_code == 404
            assert client.get(_url("/media", pid, "project.json")).status_code == 404
            assert client.get(_url("/thumb", pid, "assets/images/海报 1.png")).status_code == 404

    def test_symlink_inside_a_project_cannot_escape_it(self, client, projects_root, tmp_path):
        projects = _make_library(projects_root)
        secret = tmp_path / "secret.txt"
        secret.write_text("top secret", encoding="utf-8")
        deep = projects[DEEPER]
        (deep / "assets" / "leak.txt").symlink_to(secret)
        (deep / "assets" / "leak-dir").symlink_to(tmp_path, target_is_directory=True)
        # ...including into a sibling project under the same root.
        (deep / "assets" / "sibling").symlink_to(projects[TWO], target_is_directory=True)

        for rest in ("assets/leak.txt", "assets/leak-dir/secret.txt", "assets/sibling/project.json"):
            for prefix in ("/media", "/thumb"):
                assert client.get(_url(prefix, DEEPER, rest)).status_code == 403, (prefix, rest)

    def test_symlinked_snapshot_is_never_served(self, client, projects_root, tmp_path):
        outside = tmp_path / "outside.png"
        outside.write_bytes(_png_bytes())
        project = projects_root / "类型" / "项目"
        (project / "renders").mkdir(parents=True)
        (project / "project.json").write_text("{}", encoding="utf-8")
        (project / "snapshots").mkdir()
        (project / "snapshots" / "leak.png").symlink_to(outside)
        state = client.get(_url("/api/project", "类型/项目") + "/state").json()
        listed = [snap["path"] for snap in state["media"]["snapshots"]]
        for rest in listed + ["snapshots/leak.png"]:
            for prefix in ("/media", "/thumb"):
                response = client.get(_url(prefix, "类型/项目", rest))
                assert response.status_code in (403, 404), (prefix, rest)

    def test_serving_requests_never_writes_into_the_library(self, client, projects_root):
        _make_library(projects_root)

        def snapshot() -> list[tuple[str, int, int]]:
            return sorted((str(p), p.stat().st_mtime_ns, p.stat().st_size)
                          for p in projects_root.rglob("*"))

        before = snapshot()
        client.get("/api/projects")
        for pid in ALL_STANDARD + [LIGHT]:
            client.get(_url("/api/project", pid) + "/state")
            client.get(_url("/p", pid))
        client.get(_url("/media", DEEPER, "renders/final.mp4"))
        client.get(_url("/thumb", DEEPER, "assets/images/海报 1.png"))
        client.get("/p/日记")
        assert snapshot() == before


class TestUiLinks:
    @pytest.mark.parametrize("project_id", ALL_STANDARD + [LIGHT])
    def test_board_page_is_served_for_every_depth(self, client, projects_root, project_id):
        _make_library(projects_root)
        response = client.get(_url("/p", project_id), follow_redirects=False)
        assert response.status_code == 200
        assert "/ui/board.js" in response.text
        assert response.headers["cache-control"] == "no-cache"

    def test_board_page_keeps_query_for_static_mode(self, client, projects_root):
        _make_library(projects_root)
        response = client.get(_url("/p", DEEPER) + "?static=1", follow_redirects=False)
        assert response.status_code == 200

    def test_library_links_encode_each_segment(self):
        lib_js = (UI_DIR / "lib.js").read_text(encoding="utf-8")
        library_js = (UI_DIR / "library.js").read_text(encoding="utf-8")
        assert 'String(path).split("/").map(encodeURIComponent).join("/")' in lib_js
        assert "`/p/${encodePath(projectId)}`" in lib_js
        assert "`/media/${encodePath(projectId)}/${encodePath(relPath)}`" in lib_js
        assert "`/thumb/${encodePath(projectId)}/${encodePath(relPath)}?w=${w}`" in lib_js
        assert "boardURL(p.project_id)" in library_js
        assert "/p/${p.project_id}" not in library_js

    def test_ui_shows_relative_path_for_nested_projects(self):
        library_js = (UI_DIR / "library.js").read_text(encoding="utf-8")
        board_js = (UI_DIR / "board.js").read_text(encoding="utf-8")
        assert re.search(r"p\.parent_path \? el\(.*p\.relative_path\)", library_js)
        assert re.search(r"s\.parent_path \? el\(.*s\.relative_path\)", board_js)

    def test_board_reads_the_whole_path_as_the_project_id(self):
        board_js = (UI_DIR / "board.js").read_text(encoding="utf-8")
        assert 'location.pathname.replace(/^\\/p\\//, "")' in board_js
        assert 'split("/p/")' not in board_js
        assert "/api/project/${encodeURIComponent(projectId)}/state" in board_js
        assert "/api/project/${encodeURIComponent(projectId)}/events" in board_js

    def test_cli_open_builds_an_escaped_nested_url(self, monkeypatch, capsys):
        opened: list[str] = []
        monkeypatch.setattr(cli_mod, "_server_alive", lambda port: True)
        monkeypatch.setattr(cli_mod.webbrowser, "open", opened.append)
        monkeypatch.setenv("BACKLOT_PORT", "4750")

        assert cli_mod.cmd_open(DEEPER) == 0
        assert cli_mod.cmd_open("flat-film") == 0
        assert cli_mod.cmd_open(None) == 0

        assert opened == [
            "http://127.0.0.1:4750/p/" + quote(DEEPER, safe="/"),
            "http://127.0.0.1:4750/p/flat-film",
            "http://127.0.0.1:4750/",
        ]
        assert " " not in opened[0] and "%20" in opened[0]

    def test_cli_url_resolves_on_the_server(self, client, projects_root, monkeypatch):
        _make_library(projects_root)
        opened: list[str] = []
        monkeypatch.setattr(cli_mod, "_server_alive", lambda port: True)
        monkeypatch.setattr(cli_mod.webbrowser, "open", opened.append)
        cli_mod.cmd_open(THREE_WORKSPACE)
        path = opened[0].split("://", 1)[1].split("/", 1)[1]
        assert client.get("/" + path, follow_redirects=False).status_code == 200


class TestOldLinks:
    def test_top_level_link_still_opens_directly(self, client, projects_root):
        _make_library(projects_root)
        response = client.get("/p/flat-film", follow_redirects=False)
        assert response.status_code == 200
        assert client.get("/api/project/flat-film/state").json()["project_id"] == "flat-film"
        assert client.get("/media/flat-film/renders/final.mp4").status_code == 200
        assert client.get("/thumb/flat-film/assets/images/%E6%B5%B7%E6%8A%A5%201.png").status_code == 200

    def test_old_link_to_a_moved_project_redirects_when_unambiguous(self, client, projects_root):
        _make_library(projects_root)
        response = client.get("/p/OpenMontage%E5%B7%A5%E7%A8%8B?static=1", follow_redirects=False)
        assert response.status_code == 307
        assert response.headers["location"] == "/p/" + quote(THREE_WORKSPACE, safe="/") + "?static=1"
        assert client.get(response.headers["location"], follow_redirects=False).status_code == 200

    def test_old_link_with_spaces_redirects_to_an_escaped_url(self, client, projects_root):
        _make_library(projects_root)
        response = client.get("/p/" + quote("第 1 集"), follow_redirects=False)
        assert response.status_code == 307
        assert response.headers["location"] == "/p/" + quote(DEEPER, safe="/")

    def test_ambiguous_old_link_is_not_guessed(self, client, projects_root):
        _make_library(projects_root)
        response = client.get("/p/" + quote("日记"), follow_redirects=False)
        assert response.status_code == 200  # board page; its state fetch reports not found
        assert client.get("/api/project/" + quote("日记") + "/state").status_code == 404

    def test_top_level_project_wins_over_same_named_nested_one(self, client, projects_root):
        _make_library(projects_root)
        _make_project(projects_root, "类型/flat-film")
        assert client.get("/p/flat-film", follow_redirects=False).status_code == 200

    def test_unknown_or_malformed_old_links_do_not_redirect(self, client, projects_root):
        _make_library(projects_root)
        for path in ("/p/nope", "/p/..%2FAGENT_GUIDE.md", "/p/%E5%86%B7%E7%AC%91%E8%AF%9D"):
            assert client.get(path, follow_redirects=False).status_code == 200


class TestWatcherAndCache:
    def test_change_paths_map_to_the_owning_deep_project(self, projects_root):
        projects = _make_library(projects_root)
        root = projects_root.resolve()
        owner = server_mod._project_of_change
        assert owner(str(root / DEEPER / "assets" / "images" / "x.png")) == DEEPER
        assert owner(str(root / THREE_WORKSPACE / "checkpoint_script.json")) == THREE_WORKSPACE
        assert owner(str(root / TWO / "events.jsonl")) == TWO
        assert owner(str(root / THREE_SERIES)) == THREE_SERIES
        assert owner(str(root / FLAT / "renders" / "final.mp4")) == FLAT
        assert owner(str(root / LIGHT / "renders" / "new.mp4")) == LIGHT
        assert projects[TWO].name == projects[THREE_SERIES].name  # same name, distinct ids

    def test_change_paths_outside_projects_are_irrelevant(self, projects_root, tmp_path):
        _make_library(projects_root)
        root = projects_root.resolve()
        owner = server_mod._project_of_change
        assert owner(str(root)) is None
        assert owner(str(root / "冷笑话")) is None
        assert owner(str(root / "冷笑话" / "note.txt")) is None
        assert owner(str(root / "制作素材" / "clip-pack" / "renders" / "part-2.mp4")) is None
        assert owner(str(root / "宣传片" / "intro-30s" / "renders" / "x.mp4")) is None
        assert owner(str(root / TWO / "node_modules" / "x" / "index.js")) is None
        assert owner(str(root / TWO / ".git" / "HEAD")) is None
        assert owner(str(tmp_path / "elsewhere" / "x.png")) is None
        assert owner(str(root) + "-sibling/冷笑话/日记/x.png") is None

    def test_change_in_one_twin_does_not_touch_the_other(self, projects_root):
        _make_library(projects_root)
        root = projects_root.resolve()
        touched = server_mod._apply_changes([(False, str(root / TWO / "assets" / "images" / "new.png"))])
        assert touched == {TWO}

    def test_content_change_invalidates_only_that_summary(self, client, projects_root):
        projects = _make_library(projects_root)
        client.get("/api/projects")
        assert set(server_mod._summary_cache) == set(ALL_STANDARD + [LIGHT])

        new_render = projects[DEEPER] / "renders" / "v2.mp4"
        new_render.write_bytes(b"v2")
        touched = server_mod._apply_changes([(True, str(new_render.resolve()))])
        assert touched == {DEEPER}
        for pid in touched:
            server_mod._invalidate_summary(pid)
        assert set(server_mod._summary_cache) == set(ALL_STANDARD + [LIGHT]) - {DEEPER}

        by_id = {p["project_id"]: p for p in client.get("/api/projects").json()}
        assert by_id[DEEPER]["render_count"] == 2
        assert by_id[TWO]["render_count"] == 1

    def test_new_deep_project_is_discovered_from_a_change(self, client, projects_root):
        _make_library(projects_root)
        server_mod.project_index.watching = True  # index is now kept between reads
        assert len(client.get("/api/projects").json()) == 6

        new_id = "现代诗/新系列/第二首"
        new_project = _make_project(projects_root, new_id)
        marker = str((new_project / "project.json").resolve())
        touched = server_mod._apply_changes([(True, marker)])

        assert touched == {new_id}
        assert new_id in [p["project_id"] for p in client.get("/api/projects").json()]
        assert server_mod._project_of_change(marker) == new_id

    def test_project_created_before_the_watcher_notices_still_opens(self, client, projects_root):
        _make_library(projects_root)
        server_mod.project_index.watching = True
        client.get("/api/projects")  # index built and kept

        new_id = "现代诗/新系列/第三首"
        _make_project(projects_root, new_id)
        assert client.get(_url("/api/project", new_id) + "/state").status_code == 200
        assert client.get(_url("/media", new_id, "renders/final.mp4")).status_code == 200

    def test_removed_project_is_published_and_forgotten(self, client, projects_root):
        projects = _make_library(projects_root)
        server_mod.project_index.watching = True
        client.get("/api/projects")

        import shutil
        shutil.rmtree(projects[TWO])
        touched = server_mod._apply_changes([(True, str(projects_root.resolve() / TWO))])

        assert TWO in touched
        ids = [p["project_id"] for p in client.get("/api/projects").json()]
        assert TWO not in ids and THREE_SERIES in ids
        assert client.get(_url("/api/project", TWO) + "/state").status_code == 404

    def test_cached_project_whose_folder_vanished_is_unknown(self, client, projects_root):
        projects = _make_library(projects_root)
        server_mod.project_index.watching = True
        client.get("/api/projects")  # index kept; the watcher has not fired yet

        import shutil
        shutil.rmtree(projects[DEEPER])
        assert client.get(_url("/api/project", DEEPER) + "/state").status_code == 404
        assert client.get(_url("/media", DEEPER, "renders/final.mp4")).status_code == 404

    def test_workspace_appearing_inside_a_lightweight_folder_takes_over(self, client, projects_root):
        wrapper = projects_root / "类型" / "项目"
        (wrapper / "renders").mkdir(parents=True)
        server_mod.project_index.watching = True
        assert [p["project_id"] for p in client.get("/api/projects").json()] == ["类型/项目"]

        inner = _make_project(projects_root, "类型/项目/OpenMontage工程")
        touched = server_mod._apply_changes([(True, str(inner.resolve()))])

        assert touched == {"类型/项目", "类型/项目/OpenMontage工程"}
        assert [p["project_id"] for p in client.get("/api/projects").json()] == ["类型/项目/OpenMontage工程"]

    def test_plain_edits_do_not_rediscover(self, projects_root, monkeypatch):
        _make_library(projects_root)
        server_mod.project_index.watching = True
        server_mod.project_index.refs()
        calls: list[Path] = []
        real = server_mod.discover_projects

        def counting(root):
            calls.append(root)
            return real(root)

        monkeypatch.setattr(server_mod, "discover_projects", counting)
        root = projects_root.resolve()
        batch = [(False, str(root / DEEPER / "events.jsonl"))]
        batch += [(True, str(root / DEEPER / "assets" / "images" / f"f{i}.png")) for i in range(500)]
        assert server_mod._apply_changes(batch) == {DEEPER}
        assert calls == []

    def test_index_is_reused_only_while_watching(self, projects_root, monkeypatch):
        _make_library(projects_root)
        calls: list[Path] = []
        real = server_mod.discover_projects

        def counting(root):
            calls.append(root)
            return real(root)

        monkeypatch.setattr(server_mod, "discover_projects", counting)
        index = server_mod.project_index
        index.refs()
        index.refs()
        assert len(calls) == 2  # no watcher: always rediscover, never stale

        index.watching = True
        index.invalidate()  # what the watcher does when it starts
        index.refs()
        index.refs()
        index.refs()
        assert len(calls) == 3

        index.invalidate()
        index.refs()
        assert len(calls) == 4

        monkeypatch.setattr(server_mod, "INDEX_MAX_AGE_SECONDS", 0.0)
        index.refs()
        assert len(calls) == 5  # safety net for a missed notification

    def test_index_follows_a_changed_root(self, projects_root, tmp_path, monkeypatch):
        _make_library(projects_root)
        index = server_mod.project_index
        index.watching = True
        assert set(index.refs()) == set(ALL_STANDARD + [LIGHT])

        other = tmp_path / "other-root"
        _make_project(other, "只有/这一个")
        monkeypatch.setattr(server_mod, "PROJECTS_DIR", other)
        assert set(index.refs()) == {"只有/这一个"}

    def test_hub_delivers_deep_project_changes_to_the_right_subscribers(self):
        hub = server_mod.ChangeHub()
        jokes = hub.subscribe(TWO)
        poems = hub.subscribe(THREE_SERIES)
        library = hub.subscribe()
        hub.publish(TWO)
        assert jokes.get_nowait() == TWO
        assert poems.empty()
        assert library.get_nowait() == TWO
