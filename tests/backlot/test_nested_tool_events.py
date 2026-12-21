"""Real instrumented tool calls against nested projects, read back by the board.

``BaseTool.execute`` -> ``events.jsonl`` in the owning project -> board state
(direct and over HTTP), for projects at any depth under the one root.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from backlot import server as server_mod
from backlot import state as state_mod
from backlot.discovery import discover_projects
from backlot.state import load_board_state
from lib import events
from lib.checkpoint import init_project
from tools.base_tool import BaseTool, ToolResult

TWO = "冷笑话/日记"
THREE_SERIES = "现代诗/日记系列/日记"
WRAPPER = "宣传片/intro-30s"
WORKSPACE = "宣传片/intro-30s/OpenMontage工程"
LIGHT = "模型测试/demos"
FLAT = "flat-film"
EVERY_PROJECT = sorted([TWO, THREE_SERIES, WORKSPACE, LIGHT, FLAT])


class RenderShot(BaseTool):
    """A local stand-in for a generation tool: writes its output, or fails."""

    name = "render-shot"

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        during: Optional[Callable[[], None]] = inputs.get("during")
        if during is not None:
            during()
        if inputs.get("fail"):
            raise RuntimeError("provider exploded")
        output = inputs.get("output_path")
        if output:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Path(output).write_bytes(b"frame")
        return ToolResult(success=True, cost_usd=0.25)


def _standard(root: Path, rel: str, scene_id: str = "scene-1") -> Path:
    project = root / rel
    for sub in ("artifacts", "assets/images", "renders"):
        (project / sub).mkdir(parents=True, exist_ok=True)
    (project / "project.json").write_text(
        json.dumps({"title": project.name, "pipeline_type": "cinematic"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (project / "artifacts" / "scene_plan.json").write_text(
        json.dumps({"version": "1.0", "scenes": [{"id": scene_id}]}), encoding="utf-8"
    )
    return project


def _library(root: Path) -> None:
    for rel in (TWO, THREE_SERIES, WORKSPACE, FLAT):
        _standard(root, rel)
    (root / LIGHT / "renders").mkdir(parents=True)
    (root / WRAPPER / "renders").mkdir()
    (root / "制作素材" / "clip-pack" / "renders").mkdir(parents=True)
    (root / "空分类").mkdir()


def _ids(root: Path) -> list[str]:
    return [ref.project_id for ref in discover_projects(root)]


def _event_logs(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("events.jsonl"))


def _scene(root: Path, project_id: str) -> dict[str, Any]:
    return load_board_state(root / project_id, project_id)["storyboard"]["scenes"][0]


def _state_url(project_id: str) -> str:
    return f"/api/project/{quote(project_id, safe='/')}/state"


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    projects_root = tmp_path / "videos"
    projects_root.mkdir()
    monkeypatch.setattr(events, "PROJECTS_DIR", projects_root)
    monkeypatch.setattr(state_mod, "PROJECTS_DIR", projects_root)
    monkeypatch.setattr(server_mod, "PROJECTS_DIR", projects_root)
    monkeypatch.setattr(server_mod, "_summary_cache", {})
    monkeypatch.setattr(server_mod, "project_index", server_mod.ProjectIndex())
    monkeypatch.setattr(server_mod, "_PROJECTS_ROOT_STR", os.path.normcase(str(projects_root.resolve())))
    monkeypatch.delenv("OPENMONTAGE_PROJECTS_EXCLUDE", raising=False)
    _library(projects_root)
    return projects_root


@pytest.fixture
def client(root: Path, monkeypatch: pytest.MonkeyPatch):
    async def no_watch() -> None:
        return None

    monkeypatch.setattr(server_mod, "_watch_projects", no_watch)
    with TestClient(server_mod.create_app(), base_url="http://127.0.0.1:4750") as c:
        yield c


class TestNestedProjectBoard:
    @pytest.mark.parametrize("project_id", [TWO, THREE_SERIES, WORKSPACE, FLAT])
    def test_start_and_finish_reach_the_owning_board(self, root, project_id):
        seen_while_running: list[dict[str, Any]] = []
        output = root / project_id / "assets" / "images" / "scene-1.png"

        result = RenderShot().execute({
            "output_path": str(output),
            "scene_id": "scene-1",
            "during": lambda: seen_while_running.append(_scene(root, project_id)),
        })

        assert result.success is True
        assert seen_while_running[0]["generating"] is True
        assert seen_while_running[0]["generating_tool"] == "render-shot"
        assert _event_logs(root) == [f"{project_id}/events.jsonl"]

        board = load_board_state(root / project_id, project_id)
        assert board["project_id"] == project_id
        assert [e["event"] for e in board["events"]] == ["start", "finish"]
        assert {e["tool"] for e in board["events"]} == {"render-shot"}
        assert board["events"][1]["success"] is True
        assert board["events"][1]["cost_usd"] == 0.25
        assert board["storyboard"]["scenes"][0]["generating"] is False

    def test_error_reaches_the_owning_board_and_reraises(self, root):
        with pytest.raises(RuntimeError, match="provider exploded"):
            RenderShot().execute({"project_dir": str(root / TWO), "scene_id": "scene-1", "fail": True})

        board = load_board_state(root / TWO, TWO)
        assert [e["event"] for e in board["events"]] == ["start", "error"]
        assert "provider exploded" in board["events"][1]["error"]
        assert board["storyboard"]["scenes"][0]["generating"] is False
        assert _event_logs(root) == [f"{TWO}/events.jsonl"]

    def test_same_named_projects_keep_separate_streams(self, root):
        RenderShot().execute({"project_path": str(root / TWO), "scene_id": "scene-1"})
        with pytest.raises(RuntimeError):
            RenderShot().execute({
                "output_path": str(root / THREE_SERIES / "renders" / "final.mp4"),
                "scene_id": "scene-1", "fail": True,
            })

        first = load_board_state(root / TWO, TWO)["events"]
        second = load_board_state(root / THREE_SERIES, THREE_SERIES)["events"]
        assert [e["event"] for e in first] == ["start", "finish"]
        assert [e["event"] for e in second] == ["start", "error"]
        assert {e["call_id"] for e in first}.isdisjoint({e["call_id"] for e in second})
        assert _event_logs(root) == sorted([f"{TWO}/events.jsonl", f"{THREE_SERIES}/events.jsonl"])

    def test_board_api_serves_the_nested_stream(self, client, root):
        RenderShot().execute({
            "output_path": str(root / TWO / "assets" / "images" / "scene-1.png"),
            "scene_id": "scene-1",
        })
        with pytest.raises(RuntimeError):
            RenderShot().execute({"project_dir": str(root / WORKSPACE), "fail": True})

        nested = client.get(_state_url(TWO)).json()
        assert nested["project_id"] == TWO
        assert [(e["tool"], e["event"]) for e in nested["events"]] == [
            ("render-shot", "start"), ("render-shot", "finish"),
        ]
        workspace = client.get(_state_url(WORKSPACE)).json()
        assert [e["event"] for e in workspace["events"]] == ["start", "error"]
        assert client.get(_state_url(THREE_SERIES)).json()["events"] == []
        assert client.get(_state_url("冷笑话")).status_code == 404
        assert client.get(_state_url(WRAPPER)).status_code == 404

    def test_lightweight_nested_project_gets_its_own_stream(self, client, root):
        RenderShot().execute({"output_path": str(root / LIGHT / "renders" / "take-2.mp4")})

        assert _event_logs(root) == [f"{LIGHT}/events.jsonl"]
        state = client.get(_state_url(LIGHT)).json()
        assert [e["event"] for e in state["events"]] == ["start", "finish"]
        assert _ids(root) == EVERY_PROJECT


class TestNothingOutsideProjects:
    @pytest.mark.parametrize("rel", [
        "冷笑话/loose.mp4",
        "冷笑话/unknown/assets/images/x.png",
        "冷笑话/unknown/x.png",
        "现代诗/日记系列/unknown/clips/x.mp4",
        f"{WRAPPER}/renders/final.mp4",
        f"{WRAPPER}/素材/b-roll/x.mp4",
        "制作素材/clip-pack/renders/part-2.mp4",
        "空分类/unknown/assets/x.png",
        "新分类/unknown/assets/x.png",
        "新分类/unknown/x.png",
        "tmp/scratch/x.png",
    ])
    def test_unattributable_calls_leave_no_log_and_no_new_project(self, root, rel):
        # The tool really writes its output, so every folder exists by "finish".
        result = RenderShot().execute({"output_path": str(root / rel), "scene_id": "scene-1"})
        assert result.success is True
        assert (root / rel).is_file()
        with pytest.raises(RuntimeError):
            RenderShot().execute({"output_path": str(root / rel), "fail": True})

        assert _event_logs(root) == []
        assert _ids(root) == EVERY_PROJECT

    def test_category_holding_a_stray_log_is_left_alone(self, root):
        stray = root / "冷笑话" / "events.jsonl"
        stray.write_text('{"tool": "old", "event": "start"}\n', encoding="utf-8")

        RenderShot().execute({"output_path": str(root / "冷笑话" / "unknown" / "assets" / "x.png")})
        RenderShot().execute({"project_dir": str(root / "冷笑话")})
        RenderShot().execute({"output_dir": str(root / "冷笑话" / "新项目")})
        # A category passed as the project does not hide the real one.
        RenderShot().execute({
            "project_dir": str(root / "冷笑话"),
            "output_path": str(root / TWO / "renders" / "x.mp4"),
        })

        assert stray.read_text(encoding="utf-8") == '{"tool": "old", "event": "start"}\n'
        assert [e["event"] for e in events.read_events(root / TWO)] == ["start", "finish"]
        assert _event_logs(root) == sorted(["冷笑话/events.jsonl", f"{TWO}/events.jsonl"])
        assert _ids(root) == EVERY_PROJECT

    @pytest.mark.parametrize("key", ["project_dir", "project_path", "output_dir"])
    def test_new_folder_in_an_empty_category_does_not_make_the_category_a_project(self, root, key):
        target = root / "空分类" / "新项目"
        RenderShot().execute({key: str(target)})
        target.mkdir()
        RenderShot().execute({key: str(target)})

        assert _event_logs(root) == []
        assert _ids(root) == EVERY_PROJECT

    def test_path_escaping_the_root_is_not_attributed(self, root, tmp_path):
        outside = tmp_path / "outside"
        (outside / "renders").mkdir(parents=True)
        RenderShot().execute({"project_dir": str(root / TWO / ".." / ".." / ".." / "outside")})
        RenderShot().execute({"output_path": str(root / "冷笑话" / ".." / ".." / "outside" / "renders" / "x.mp4")})
        assert _event_logs(root) == []
        assert not (outside / "events.jsonl").exists()


class TestWorkspaceLifecycle:
    def test_workspace_initialised_during_the_call_gets_the_finish(self, root):
        project_id = "新分类/新片"

        def initialise() -> None:
            init_project(project_id, title="新片", pipeline_type="cinematic", pipeline_dir=root)

        RenderShot().execute({
            "output_path": str(root / project_id / "renders" / "final.mp4"),
            "during": initialise,
        })

        assert _event_logs(root) == [f"{project_id}/events.jsonl"]
        board = load_board_state(root / project_id, project_id)
        assert [e["event"] for e in board["events"]] == ["finish"]
        assert _ids(root) == sorted(EVERY_PROJECT + [project_id])

    def test_nested_folder_that_gains_renders_becomes_a_lightweight_project(self, root):
        # Discovery's own rule: a renders/ folder marks a lightweight project.
        # Nothing is logged before the marker exists, and never to the category.
        project_id = "现代诗/日记系列/草稿"
        RenderShot().execute({"output_path": str(root / project_id / "renders" / "x.mp4")})

        assert _event_logs(root) == [f"{project_id}/events.jsonl"]
        assert [e["event"] for e in events.read_events(root / project_id)] == ["finish"]
        assert _ids(root) == sorted(EVERY_PROJECT + [project_id])

    def test_new_flat_workspace_still_starts_from_its_first_tool_call(self, client, root):
        RenderShot().execute({"output_path": str(root / "brand-new" / "assets" / "images" / "x.png")})

        # The folder did not exist at "start"; the log begins with "finish".
        assert _event_logs(root) == ["brand-new/events.jsonl"]
        state = client.get(_state_url("brand-new")).json()
        assert [e["event"] for e in state["events"]] == ["finish"]
        assert _ids(root) == sorted(EVERY_PROJECT + ["brand-new"])
