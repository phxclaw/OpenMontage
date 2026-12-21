"""Recursive project discovery under one projects root (backlot/discovery.py)."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from backlot import state as state_mod
from backlot.discovery import (
    KIND_LEGACY,
    KIND_LIGHTWEIGHT,
    KIND_STANDARD,
    InvalidProjectId,
    discover_projects,
    is_excluded_dir_name,
    resolve_project,
    split_project_id,
)
from backlot.state import list_projects, load_board_state


def _standard(root: Path, rel: str, title: str | None = None) -> Path:
    """A workspace as ``init_project`` leaves it: marker + working folders."""
    project = root / rel
    for sub in ("artifacts", "assets/images", "renders"):
        (project / sub).mkdir(parents=True, exist_ok=True)
    marker = {"title": title or project.name, "pipeline_type": "cinematic"}
    (project / "project.json").write_text(json.dumps(marker, ensure_ascii=False), encoding="utf-8")
    return project


def _checkpoint_only(root: Path, rel: str) -> Path:
    project = root / rel
    project.mkdir(parents=True, exist_ok=True)
    (project / "checkpoint_script.json").write_text(
        json.dumps({"stage": "script", "status": "completed"}), encoding="utf-8"
    )
    return project


def _renders_only(root: Path, rel: str) -> Path:
    project = root / rel
    (project / "renders").mkdir(parents=True, exist_ok=True)
    (project / "renders" / "final.mp4").write_bytes(b"\x00")
    return project


def _ids(root: Path) -> list[str]:
    return [ref.project_id for ref in discover_projects(root, exclude_patterns=())]


def _kinds(root: Path) -> dict[str, str]:
    return {ref.project_id: ref.kind for ref in discover_projects(root, exclude_patterns=())}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    library = tmp_path / "videos"
    library.mkdir()
    return library


class TestDepth:
    def test_top_level_project_keeps_bare_id(self, root):
        _standard(root, "film")
        assert _ids(root) == ["film"]

    def test_two_levels_type_project(self, root):
        _standard(root, "冷笑话/penguin-joke")
        assert _ids(root) == ["冷笑话/penguin-joke"]

    def test_three_levels_type_series_project(self, root):
        _standard(root, "动画短片/墩墩系列/第一集")
        assert _ids(root) == ["动画短片/墩墩系列/第一集"]

    def test_three_levels_type_project_workspace(self, root):
        _standard(root, "宣传片/intro-30s/OpenMontage工程")
        assert _ids(root) == ["宣传片/intro-30s/OpenMontage工程"]

    def test_depth_is_unbounded(self, root):
        deep = "/".join(f"层{i}" for i in range(1, 9)) + "/工程"
        _standard(root, deep)
        assert _ids(root) == [deep]

    def test_mixed_depths_in_one_root(self, root):
        _standard(root, "flat")
        _standard(root, "类型/two")
        _standard(root, "类型/系列/three")
        _standard(root, "类型/项目/OpenMontage工程")
        assert _ids(root) == sorted(
            ["flat", "类型/two", "类型/系列/three", "类型/项目/OpenMontage工程"]
        )

    def test_missing_root_is_empty(self, tmp_path):
        assert discover_projects(tmp_path / "nope") == []


class TestMarkers:
    def test_checkpoint_alone_marks_a_project(self, root):
        _checkpoint_only(root, "类型/legacy-run")
        assert _kinds(root) == {"类型/legacy-run": KIND_STANDARD}

    def test_events_log_alone_marks_a_project(self, root):
        project = root / "现代诗" / "poem"
        (project / "artifacts").mkdir(parents=True)
        (project / "events.jsonl").write_text("{}\n", encoding="utf-8")
        assert _kinds(root) == {"现代诗/poem": KIND_LIGHTWEIGHT}

    def test_renders_only_is_a_lightweight_project(self, root):
        _renders_only(root, "模型测试/demos")
        assert _kinds(root) == {"模型测试/demos": KIND_LIGHTWEIGHT}

    def test_artifacts_plus_renders_is_a_lightweight_project(self, root):
        project = _renders_only(root, "现代诗/riji")
        (project / "artifacts").mkdir()
        (project / "artifacts" / "request-1.json").write_text("{}", encoding="utf-8")
        assert _kinds(root) == {"现代诗/riji": KIND_LIGHTWEIGHT}

    def test_malformed_marker_still_counts(self, root):
        project = root / "类型" / "broken"
        project.mkdir(parents=True)
        (project / "project.json").write_text("{not json", encoding="utf-8")
        assert _ids(root) == ["类型/broken"]

    def test_checkpoint_prefix_needs_a_stage_name(self, root):
        folder = root / "类型" / "notes"
        folder.mkdir(parents=True)
        (folder / "checkpoint_.json").write_text("{}", encoding="utf-8")
        (folder / "checkpoint_notes.txt").write_text("x", encoding="utf-8")
        assert _ids(root) == []

    def test_a_directory_named_like_a_marker_is_not_a_marker(self, root):
        (root / "类型" / "odd" / "project.json").mkdir(parents=True)
        assert _ids(root) == []


class TestNotProjects:
    def test_category_and_series_folders_are_not_listed(self, root):
        _standard(root, "类型/系列/项目")
        (root / "空分类").mkdir()
        assert _ids(root) == ["类型/系列/项目"]

    def test_working_folders_of_a_project_are_not_listed(self, root):
        project = _standard(root, "类型/项目")
        for sub in ("renders/build/renders", "tmp/scratch/renders", "assets/video/renders",
                    "artifacts/old/renders", "history/renders", "snapshots/renders"):
            (project / sub).mkdir(parents=True)
        (project / "tmp" / "project.json").write_text("{}", encoding="utf-8")
        assert _ids(root) == ["类型/项目"]

    @pytest.mark.parametrize("noise", ["renders", "tmp", "temp", "assets", "artifacts",
                                       "node_modules", "history", "snapshots", "cache",
                                       "Renders", "TMP", ".git", "_analysis"])
    def test_noise_folders_are_never_projects_even_with_markers(self, root, noise):
        folder = root / "类型" / noise
        (folder / "renders").mkdir(parents=True)
        (folder / "project.json").write_text("{}", encoding="utf-8")
        _standard(root, "类型/real")
        assert _ids(root) == ["类型/real"]

    @pytest.mark.parametrize("library", ["素材", "制作素材", "素材库"])
    def test_material_library_subfolders_are_not_listed(self, root, library):
        _renders_only(root, f"{library}/clip-pack")
        _renders_only(root, f"{library}/某项目/renders-only")
        _standard(root, f"类型/项目/{library}/reference-project")
        _standard(root, "类型/real")
        assert _ids(root) == ["类型/real"]

    def test_material_folder_beside_nested_workspace_is_not_listed(self, root):
        _standard(root, "类型/项目/OpenMontage工程")
        (root / "类型" / "项目" / "素材" / "shot-a" / "renders").mkdir(parents=True)
        (root / "类型" / "项目" / "参考" / "clips").mkdir(parents=True)
        assert _ids(root) == ["类型/项目/OpenMontage工程"]

    def test_loose_media_folder_below_top_level_is_not_a_project(self, root):
        lessons = root / "课程视频" / "Lean"
        lessons.mkdir(parents=True)
        (lessons / "第01课.mp4").write_bytes(b"\x00")
        assert _ids(root) == []

    def test_env_patterns_exclude_extra_folders(self, root, monkeypatch):
        _standard(root, "类型/keep")
        _standard(root, "归档-2025/old")
        _standard(root, "类型/Scratch")
        monkeypatch.setenv("OPENMONTAGE_PROJECTS_EXCLUDE", " 归档-* , scratch ")
        assert [ref.project_id for ref in discover_projects(root)] == ["类型/keep"]
        assert resolve_project(root, "归档-2025/old") is None
        assert resolve_project(root, "类型/keep") is not None


class TestDeepestWins:
    def test_delivery_folder_wrapping_a_workspace_is_not_a_project(self, root):
        # <type>/<project>/{renders, OpenMontage工程}: only the workspace counts.
        _standard(root, "动画短片/starship/OpenMontage工程")
        (root / "动画短片" / "starship" / "renders").mkdir()
        assert _ids(root) == ["动画短片/starship/OpenMontage工程"]

    def test_wrapper_yields_to_a_weakly_marked_workspace(self, root):
        workspace = root / "现代诗" / "poem" / "OpenMontage工程"
        (workspace / "artifacts").mkdir(parents=True)
        (workspace / "events.jsonl").write_text("{}\n", encoding="utf-8")
        (root / "现代诗" / "poem" / "renders").mkdir()
        assert _ids(root) == ["现代诗/poem/OpenMontage工程"]

    def test_category_with_stray_events_log_stays_a_category(self, root):
        # Tool events are attributed to the first folder under the root, so a
        # category can pick up an events.jsonl. It must not swallow its projects.
        _standard(root, "冷笑话/a")
        _standard(root, "冷笑话/b")
        (root / "冷笑话" / "events.jsonl").write_text("{}\n", encoding="utf-8")
        assert _ids(root) == ["冷笑话/a", "冷笑话/b"]

    def test_strong_marker_stops_the_search(self, root):
        outer = _standard(root, "类型/项目")
        _standard(outer, "variants/v2")
        assert _ids(root) == ["类型/项目"]


class TestLegacyTopLevel:
    def test_marker_less_top_level_folder_with_board_content_is_kept(self, root):
        loose = root / "old-atelier"
        (loose / "assets" / "images").mkdir(parents=True)
        root_video = root / "root-render"
        root_video.mkdir()
        (root_video / "final.mp4").write_bytes(b"\x00")
        assert _kinds(root) == {"old-atelier": KIND_LEGACY, "root-render": KIND_LEGACY}

    def test_top_level_category_with_loose_video_stays_a_category(self, root):
        _standard(root, "宣传片/intro")
        (root / "宣传片" / "demo_final.mp4").write_bytes(b"\x00")
        assert _ids(root) == ["宣传片/intro"]

    def test_empty_top_level_folder_is_not_listed(self, root):
        (root / "参考片" / "dataset").mkdir(parents=True)
        (root / "参考片" / "dataset" / "clip.mp4").write_bytes(b"\x00")
        assert _ids(root) == []


class TestSameNames:
    def test_same_folder_name_in_different_categories(self, root):
        _standard(root, "冷笑话/日记", title="日记")
        _standard(root, "现代诗/日记", title="日记")
        _standard(root, "现代诗/系列/日记", title="日记")
        assert _ids(root) == ["冷笑话/日记", "现代诗/日记", "现代诗/系列/日记"]

    def test_library_summaries_tell_same_names_apart(self, root, monkeypatch):
        monkeypatch.setattr(state_mod, "PROJECTS_DIR", root)
        _standard(root, "冷笑话/日记", title="日记")
        _standard(root, "现代诗/日记", title="日记")
        _standard(root, "日记", title="日记")
        by_id = {p["project_id"]: p for p in list_projects(root)}
        assert set(by_id) == {"冷笑话/日记", "现代诗/日记", "日记"}
        assert {p["name"] for p in by_id.values()} == {"日记"}
        assert by_id["冷笑话/日记"]["relative_path"] == "冷笑话/日记"
        assert by_id["冷笑话/日记"]["parent_path"] == "冷笑话"
        assert by_id["现代诗/日记"]["parent_path"] == "现代诗"
        assert by_id["日记"]["parent_path"] is None

    def test_ids_are_stable_across_runs_and_unrelated_changes(self, root):
        _standard(root, "现代诗/日记")
        first = _ids(root)
        _standard(root, "冷笑话/日记")
        _standard(root, "aaa-first")
        assert "现代诗/日记" in _ids(root)
        assert _ids(root) == sorted(_ids(root))
        assert first == ["现代诗/日记"]

    def test_board_state_uses_the_relative_id_and_folder_name(self, root):
        project = _standard(root, "类型/系列/my-film")
        (project / "project.json").write_text("{}", encoding="utf-8")
        state = load_board_state(project, "类型/系列/my-film")
        assert state["project_id"] == "类型/系列/my-film"
        assert state["relative_path"] == "类型/系列/my-film"
        assert state["parent_path"] == "类型/系列"
        assert state["name"] == "my-film"
        assert state["title"] == "My Film"  # default title from the folder, not the path

    def test_board_state_without_id_is_unchanged_for_flat_projects(self, root):
        project = _standard(root, "film")
        state = load_board_state(project)
        assert state["project_id"] == "film"
        assert state["parent_path"] is None


class TestSymlinks:
    def test_symlinked_directories_are_never_followed(self, root, tmp_path):
        outside = tmp_path / "outside"
        _standard(outside, "secret-project")
        inside = _standard(root, "类型/real")
        (root / "类型" / "link-out").symlink_to(outside / "secret-project", target_is_directory=True)
        (root / "linked-category").symlink_to(outside, target_is_directory=True)
        (root / "类型" / "link-in").symlink_to(inside, target_is_directory=True)
        assert _ids(root) == ["类型/real"]

    def test_symlink_loop_terminates(self, root):
        _standard(root, "类型/real")
        (root / "类型" / "loop").symlink_to(root, target_is_directory=True)
        assert _ids(root) == ["类型/real"]

    def test_symlinked_marker_file_does_not_make_a_project(self, root, tmp_path):
        target = tmp_path / "elsewhere.json"
        target.write_text("{}", encoding="utf-8")
        folder = root / "类型" / "fake"
        folder.mkdir(parents=True)
        (folder / "project.json").symlink_to(target)
        assert _ids(root) == []

    def test_symlinked_renders_dir_does_not_make_a_project(self, root, tmp_path):
        outside = tmp_path / "renders-elsewhere"
        outside.mkdir()
        folder = root / "类型" / "fake"
        folder.mkdir(parents=True)
        (folder / "renders").symlink_to(outside, target_is_directory=True)
        assert _ids(root) == []

    def test_resolve_rejects_symlinked_components(self, root, tmp_path):
        outside = tmp_path / "outside"
        _standard(outside, "cat/secret")
        (root / "link").symlink_to(outside, target_is_directory=True)
        (root / "direct").symlink_to(outside / "cat" / "secret", target_is_directory=True)
        assert resolve_project(root, "link/cat/secret") is None
        assert resolve_project(root, "direct") is None

    def test_symlinked_root_itself_is_supported(self, root, tmp_path):
        _standard(root, "类型/real")
        alias = tmp_path / "alias-root"
        alias.symlink_to(root, target_is_directory=True)
        assert _ids(alias) == ["类型/real"]


class TestResolve:
    def test_resolve_agrees_with_discovery(self, root):
        _standard(root, "flat")
        _standard(root, "类型/项目/OpenMontage工程")
        (root / "类型" / "项目" / "renders").mkdir()
        _renders_only(root, "模型测试/demos")
        _standard(root, "类型/系列/项目")
        discovered = set(_ids(root))
        candidates = discovered | {
            "类型", "类型/项目", "类型/系列", "模型测试", "flat/renders", "flat/artifacts",
            "类型/项目/OpenMontage工程/assets", "类型/系列/项目/renders", "nope", "类型/nope",
        }
        resolved = {c for c in candidates if resolve_project(root, c, exclude_patterns=()) is not None}
        assert resolved == discovered

    def test_resolve_returns_the_directory_and_kind(self, root):
        project = _renders_only(root, "模型测试/demos")
        ref = resolve_project(root, "模型测试/demos")
        assert ref is not None
        assert (ref.project_id, ref.path, ref.kind, ref.name) == (
            "模型测试/demos", project, KIND_LIGHTWEIGHT, "demos"
        )

    def test_folder_inside_a_project_is_not_a_project(self, root):
        project = _standard(root, "类型/项目")
        _standard(project, "variants/v2")
        assert resolve_project(root, "类型/项目/variants/v2") is None

    def test_a_file_is_not_a_project(self, root):
        _standard(root, "film")
        assert resolve_project(root, "film/project.json") is None

    @pytest.mark.parametrize("bad", [
        "", "..", ".", "../x", "a/../b", "a/./b", "/abs", "a//b", "a/", "C:", "C:/x",
        "a\\b", "..\\x", "a/b\x00",
    ])
    def test_malformed_ids_are_rejected(self, root, bad):
        with pytest.raises(InvalidProjectId):
            split_project_id(bad)
        with pytest.raises(InvalidProjectId):
            resolve_project(root, bad)

    def test_valid_ids_split_into_segments(self):
        assert split_project_id("类型/系列/项目") == ("类型", "系列", "项目")
        assert split_project_id("film") == ("film",)


class TestNames:
    @pytest.mark.parametrize("name", ["renders", "TMP", "node_modules", ".git", "_analysis",
                                      "素材", "制作素材", "素材库", ""])
    def test_excluded(self, name):
        assert is_excluded_dir_name(name)

    @pytest.mark.parametrize("name", ["冷笑话", "OpenMontage工程", "final", "render-test",
                                      "my-assets-film", "讲素材的片子"])
    def test_not_excluded(self, name):
        assert not is_excluded_dir_name(name)

    def test_decomposed_unicode_names_match(self):
        assert is_excluded_dir_name(unicodedata.normalize("NFD", "素材"))
        assert is_excluded_dir_name("Café", ["café"])
        assert is_excluded_dir_name(unicodedata.normalize("NFD", "Café"), ["café"])


def test_discovery_never_writes(root):
    _standard(root, "类型/项目")
    _renders_only(root, "模型测试/demos")
    before = sorted((str(p), p.stat().st_mtime_ns) for p in root.rglob("*"))
    discover_projects(root)
    resolve_project(root, "模型测试/demos")
    list_projects(root)
    after = sorted((str(p), p.stat().st_mtime_ns) for p in root.rglob("*"))
    assert before == after
