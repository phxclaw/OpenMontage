"""Tool-event attribution under one recursively discovered projects root.

``lib.events.infer_project_dir`` has to name the project the Backlot board
shows for a path — at any depth — and nothing else: never a category, a
delivery wrapper, a material library or a place outside the root.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from backlot import discovery
from backlot.discovery import contains_project, discover_projects, find_owner
from lib import events
from lib.events import emit_event, infer_project_dir, read_events

TWO = "冷笑话/日记"
THREE_SERIES = "现代诗/日记系列/日记"
WRAPPER = "宣传片/intro-30s"
WORKSPACE = "宣传片/intro-30s/OpenMontage工程"
LIGHT = "模型测试/demos"
LOG_ONLY = "模型测试/log-only"
FLAT = "flat-film"
LEGACY = "old-atelier"
EVERY_PROJECT = sorted([TWO, THREE_SERIES, WORKSPACE, LIGHT, LOG_ONLY, FLAT, LEGACY])

DIR_KEYS = ("project_dir", "project_path", "output_dir")
FILE_KEYS = ("output_path", "output_file", "input_path", "video_path", "audio_path",
             "image_path", "file_path")


def _standard(root: Path, rel: str) -> Path:
    project = root / rel
    for sub in ("artifacts", "assets/images", "renders"):
        (project / sub).mkdir(parents=True, exist_ok=True)
    (project / "project.json").write_text(
        json.dumps({"title": project.name, "pipeline_type": "cinematic"}, ensure_ascii=False),
        encoding="utf-8",
    )
    return project


def _library(root: Path) -> Path:
    for rel in (TWO, THREE_SERIES, WORKSPACE, FLAT):
        _standard(root, rel)
    (root / LIGHT / "renders").mkdir(parents=True)
    (root / LOG_ONLY).mkdir(parents=True)
    (root / LOG_ONLY / "events.jsonl").write_text("{}\n", encoding="utf-8")
    (root / LEGACY / "assets" / "images").mkdir(parents=True)
    # Folders that organise or feed projects and must never own an event.
    (root / WRAPPER / "renders").mkdir()
    (root / WRAPPER / "素材" / "b-roll" / "renders").mkdir(parents=True)
    (root / "制作素材" / "clip-pack" / "renders").mkdir(parents=True)
    (root / "参考片" / "dataset" / "assets").mkdir(parents=True)
    (root / "空分类").mkdir()
    _standard(root, "tmp/scratch")
    (root / "library-index.csv").write_text("a,b\n", encoding="utf-8")
    return root


def _symlink(link: Path, target: Path, *, directory: bool) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")


def _event_logs(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("events.jsonl"))


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    projects_root = tmp_path / "videos"
    projects_root.mkdir()
    monkeypatch.setattr(events, "PROJECTS_DIR", projects_root)
    monkeypatch.delenv(discovery.EXCLUDE_ENV_VAR, raising=False)
    return _library(projects_root)


def _owner_id(root: Path, rel: str) -> str | None:
    ref = find_owner(root, tuple(rel.split("/")), exclude_patterns=())
    return ref.project_id if ref else None


class TestOwnerLookupMatchesDiscovery:
    def test_library_is_what_the_other_tests_assume(self, root):
        assert [ref.project_id for ref in discover_projects(root, exclude_patterns=())] == EVERY_PROJECT

    @pytest.mark.parametrize("tail", [
        "", "assets/images/x.png", "renders/build/out.mp4", "events.jsonl",
        "notes/deep/x.txt", "artifacts",
    ])
    def test_every_discovered_project_owns_the_paths_inside_it(self, root, tail):
        for ref in discover_projects(root, exclude_patterns=()):
            rel = f"{ref.project_id}/{tail}" if tail else ref.project_id
            owner = find_owner(root, tuple(rel.split("/")), exclude_patterns=())
            assert owner == ref, rel

    @pytest.mark.parametrize("rel", [
        "冷笑话", "冷笑话/loose.mp4", "冷笑话/unknown/assets/x.png", "现代诗/日记系列",
        "现代诗/日记系列/assets/x.png", WRAPPER, f"{WRAPPER}/renders/final.mp4",
        f"{WRAPPER}/素材/b-roll/renders/x.mp4", "制作素材/clip-pack/renders/part-1.mp4",
        "tmp/scratch/assets/x.png", "参考片/dataset/assets/x.png", "空分类/x.png",
        "library-index.csv", "nope/assets/x.png", "模型测试", "模型测试/x.png",
    ])
    def test_folders_that_only_organise_own_nothing(self, root, rel):
        assert _owner_id(root, rel) is None

    def test_every_path_on_disk_has_the_owner_discovery_gives_it(self, root):
        # Exhaustive: the lookup and the full scan agree on every file and
        # folder of the library, including the ones no project owns.
        _standard(root / TWO, "variants/v2")
        (root / "冷笑话" / "events.jsonl").write_text("{}\n", encoding="utf-8")
        ids = [tuple(ref.project_id.split("/")) for ref in discover_projects(root, exclude_patterns=())]

        def expected(parts: tuple[str, ...]) -> str | None:
            return next(("/".join(pid) for pid in ids if parts[:len(pid)] == pid), None)

        checked = 0
        for current, dirnames, filenames in os.walk(root):
            for name in dirnames + filenames:
                parts = (Path(current) / name).relative_to(root).parts
                owner = find_owner(root, parts, exclude_patterns=())
                assert (owner.project_id if owner else None) == expected(parts), parts
                checked += 1
        assert checked > len(EVERY_PROJECT) * 3

    def test_strong_marker_ends_the_lookup(self, root):
        _standard(root / TWO, "variants/v2")
        assert _owner_id(root, f"{TWO}/variants/v2/assets/x.png") == TWO

    def test_deepest_weak_marker_wins_over_its_wrapper(self, root):
        workspace = root / "现代诗" / "poem" / "OpenMontage工程"
        (workspace / "artifacts").mkdir(parents=True)
        (workspace / "events.jsonl").write_text("{}\n", encoding="utf-8")
        (root / "现代诗" / "poem" / "renders").mkdir()
        assert _owner_id(root, "现代诗/poem/OpenMontage工程/assets/x.png") == "现代诗/poem/OpenMontage工程"
        assert _owner_id(root, "现代诗/poem/renders/x.mp4") is None

    def test_exclusion_patterns_apply(self, root):
        _standard(root, "归档-2025/old-film")
        parts = ("归档-2025", "old-film", "assets", "x.png")
        assert find_owner(root, parts, exclude_patterns=()).project_id == "归档-2025/old-film"
        assert find_owner(root, parts, exclude_patterns=("归档-*",)) is None

    def test_contains_project(self, root):
        assert contains_project(root / "冷笑话", exclude_patterns=()) is True
        assert contains_project(root / WRAPPER, exclude_patterns=()) is True
        assert contains_project(root / "模型测试", exclude_patterns=()) is True
        assert contains_project(root / "现代诗", exclude_patterns=()) is True
        assert contains_project(root / LIGHT, exclude_patterns=()) is False
        assert contains_project(root / FLAT, exclude_patterns=()) is False
        assert contains_project(root / "参考片", exclude_patterns=()) is False
        assert contains_project(root / "空分类", exclude_patterns=()) is False
        assert contains_project(root / "missing", exclude_patterns=()) is False

    def test_lookup_reads_the_path_not_the_library(self, root, monkeypatch):
        for index in range(25):
            _standard(root, f"大分类/项目-{index:02d}")
            _standard(root, f"别的分类-{index:02d}/片子")
        inspected: list[str] = []
        real_inspect = discovery._inspect

        def recording_inspect(directory: Path):
            inspected.append(Path(directory).relative_to(root).as_posix())
            return real_inspect(directory)

        monkeypatch.setattr(discovery, "_inspect", recording_inspect)

        assert _owner_id(root, f"{TWO}/assets/images/x.png") == TWO
        assert inspected == ["冷笑话", TWO]

        inspected.clear()
        assert _owner_id(root, f"{LIGHT}/renders/x.mp4") == LIGHT
        assert inspected == ["模型测试", LIGHT]

        # A category is recognised by the first project found beneath it.
        (root / "大分类" / "events.jsonl").write_text("{}\n", encoding="utf-8")
        inspected.clear()
        assert _owner_id(root, "大分类/unknown/x.png") is None
        assert len(inspected) <= 3
        assert all(path.startswith("大分类") for path in inspected)


class TestInferProjectDir:
    @pytest.mark.parametrize("key", DIR_KEYS)
    @pytest.mark.parametrize("project", EVERY_PROJECT)
    def test_directory_keys_name_the_project(self, root, key, project):
        assert infer_project_dir({key: str(root / project)}) == root / project
        assert infer_project_dir({key: root / project / "renders" / "build"}) == root / project

    @pytest.mark.parametrize("key", FILE_KEYS)
    @pytest.mark.parametrize("project", EVERY_PROJECT)
    def test_path_hints_name_the_project(self, root, key, project):
        target = root / project / "assets" / "video" / "clip.mp4"
        assert infer_project_dir({key: str(target)}) == root / project

    def test_same_named_projects_stay_apart(self, root):
        assert (root / TWO).name == (root / THREE_SERIES).name
        assert infer_project_dir({"output_path": str(root / TWO / "renders" / "a.mp4")}) == root / TWO
        assert infer_project_dir(
            {"output_path": str(root / THREE_SERIES / "renders" / "a.mp4")}
        ) == root / THREE_SERIES

    def test_strong_marker_wins_over_a_project_nested_inside_it(self, root):
        _standard(root / TWO, "variants/v2")
        nested = root / TWO / "variants" / "v2"
        assert infer_project_dir({"project_dir": str(nested)}) == root / TWO
        assert infer_project_dir({"output_path": str(nested / "renders" / "x.mp4")}) == root / TWO

    def test_delivery_wrapper_is_not_a_project(self, root):
        assert infer_project_dir({"project_dir": str(root / WRAPPER)}) is None
        assert infer_project_dir({"output_path": str(root / WRAPPER / "renders" / "final.mp4")}) is None
        assert infer_project_dir(
            {"input_path": str(root / WRAPPER / "素材" / "b-roll" / "renders" / "a.mp4")}
        ) is None
        assert infer_project_dir(
            {"output_path": str(root / WORKSPACE / "renders" / "final.mp4")}
        ) == root / WORKSPACE

    def test_category_with_a_stray_log_gets_no_more_events(self, root):
        (root / "冷笑话" / "events.jsonl").write_text("{}\n", encoding="utf-8")
        assert infer_project_dir({"project_dir": str(root / "冷笑话")}) is None
        assert infer_project_dir({"output_path": str(root / "冷笑话" / "loose.mp4")}) is None
        assert infer_project_dir({"output_path": str(root / "冷笑话" / "assets" / "x.png")}) is None
        assert infer_project_dir({"output_path": str(root / TWO / "assets" / "x.png")}) == root / TWO

    @pytest.mark.parametrize("rel", [
        "冷笑话/unknown/assets/x.png", "冷笑话/unknown/x.png", "冷笑话/unknown",
        "冷笑话/assets/x.png", "冷笑话/x.png", "现代诗/日记系列/unknown/renders/x.mp4",
        "空分类/unknown/assets/x.png", "空分类/unknown/x.png",
        "不存在/unknown/assets/x.png", "不存在/unknown/x.png",
        "参考片/dataset/assets/x.png", "参考片/dataset",
    ])
    @pytest.mark.parametrize("key", ["project_dir", "output_path", "input_path"])
    def test_unknown_nested_paths_never_fall_back_to_the_category(self, root, rel, key):
        assert infer_project_dir({key: str(root / rel)}) is None

    def test_unknown_nested_folder_stays_unattributed_once_it_exists(self, root):
        (root / "空分类" / "unknown" / "assets").mkdir(parents=True)
        (root / "新分类" / "unknown").mkdir(parents=True)
        for rel in ("空分类/unknown/assets/x.png", "空分类/unknown", "新分类/unknown",
                    "新分类/unknown/x.png"):
            assert infer_project_dir({"output_path": str(root / rel)}) is None, rel

    @pytest.mark.parametrize("rel", [
        "tmp/scratch/assets/x.png", "tmp/scratch", "制作素材/clip-pack/renders/part-1.mp4",
        ".cache/x.png", "_drafts/film/assets/x.png", "renders/x.mp4",
    ])
    def test_excluded_folders_are_never_attributed(self, root, rel):
        assert infer_project_dir({"output_path": str(root / rel)}) is None
        assert infer_project_dir({"project_dir": str(root / rel)}) is None

    @pytest.mark.parametrize("folder", ["制作素材", "materials", "tmp", ".hidden", "archive-2025"])
    def test_excluded_subtree_cannot_bootstrap_a_flat_project(self, root, monkeypatch, folder):
        monkeypatch.setenv(discovery.EXCLUDE_ENV_VAR, "archive-*")
        project = _standard(root, f"category/{folder}/film")
        assert infer_project_dir({"output_path": project / "renders" / "out.mp4"}) is None
        assert infer_project_dir({"project_dir": project}) is None

    def test_extra_exclude_patterns_are_honoured(self, root, monkeypatch):
        _standard(root, "归档-2025/old-film")
        target = {"output_path": str(root / "归档-2025" / "old-film" / "assets" / "x.png")}
        assert infer_project_dir(target) == root / "归档-2025" / "old-film"
        monkeypatch.setenv(discovery.EXCLUDE_ENV_VAR, "归档-*")
        assert infer_project_dir(target) is None

    def test_first_key_that_names_a_project_decides(self, root, tmp_path):
        in_project = str(root / TWO / "assets" / "x.png")
        # An explicit project wins over a hint pointing at another one.
        assert infer_project_dir(
            {"project_dir": str(root / THREE_SERIES), "output_path": in_project}
        ) == root / THREE_SERIES
        # An explicit value that names no project (outside the root, a
        # category, a wrapper) says nothing; the hints still apply.
        for explicit in (tmp_path / "hyperframes-ws", root / "冷笑话", root / WRAPPER, root):
            assert infer_project_dir(
                {"project_dir": str(explicit), "output_path": in_project}
            ) == root / TWO, explicit
        assert infer_project_dir(
            {"output_path": str(root / "冷笑话" / "loose.mp4"), "input_path": in_project}
        ) == root / TWO
        # Nothing names a project: nothing is attributed, never the category.
        assert infer_project_dir({
            "project_dir": str(root / "冷笑话"),
            "output_path": str(root / "冷笑话" / "unknown" / "x.png"),
            "input_path": str(root / WRAPPER / "renders" / "final.mp4"),
        }) is None


class TestFlatLayoutCompatibility:
    def test_top_level_workspace_that_does_not_exist_yet(self, root):
        assert infer_project_dir({"output_path": str(root / "new-film" / "assets" / "images" / "x.png")}) == root / "new-film"
        assert infer_project_dir({"output_path": str(root / "new-film" / "x.png")}) == root / "new-film"
        assert infer_project_dir({"project_dir": str(root / "new-film")}) == root / "new-film"

    def test_empty_top_level_folder_is_a_workspace(self, root):
        (root / "bare").mkdir()
        assert infer_project_dir({"project_dir": str(root / "bare")}) == root / "bare"
        assert infer_project_dir({"output_path": str(root / "bare" / "a.png")}) == root / "bare"
        assert infer_project_dir({"output_path": str(root / "bare" / "renders" / "a.mp4")}) == root / "bare"
        assert infer_project_dir({"output_path": str(root / "bare" / ".hyperframes" / "a.html")}) == root / "bare"

    def test_listed_top_level_projects_own_everything_inside(self, root):
        for project in (FLAT, LEGACY):
            target = root / project / "compositions" / "scene-1" / "index.html"
            assert infer_project_dir({"output_path": str(target)}) == root / project

    @pytest.mark.parametrize("key", DIR_KEYS)
    @pytest.mark.parametrize("top", ["空分类", "不存在"])
    def test_new_folder_inside_an_unmarked_top_level_folder_is_not_charged_to_it(self, root, key, top):
        # The value is a directory, so its last part is an unknown nested folder.
        assert infer_project_dir({key: str(root / top / "新项目")}) is None
        assert infer_project_dir({key: str(root / top / "新项目" / "renders")}) is None
        assert infer_project_dir({key: str(root / top / "renders")}) == root / top
        assert infer_project_dir({key: str(root / top)}) == root / top

    def test_unmarked_top_level_folder_holding_a_project_is_a_category(self, root):
        (root / "新分类").mkdir()
        assert infer_project_dir({"output_path": str(root / "新分类" / "x.png")}) == root / "新分类"
        _standard(root, "新分类/片子")
        assert infer_project_dir({"output_path": str(root / "新分类" / "x.png")}) is None
        assert infer_project_dir({"project_dir": str(root / "新分类")}) is None


class TestBoundaries:
    def test_traversal_out_of_the_root_is_rejected(self, root, tmp_path):
        _standard(tmp_path, "outside")  # a real workspace, just not under the root
        for value in (
            root / "冷笑话" / ".." / ".." / "outside" / "assets" / "x.png",
            root / TWO / ".." / ".." / ".." / "outside",
            root / ".." / "outside" / "renders" / "x.mp4",
            f"{root}/../outside",
        ):
            assert infer_project_dir({"project_dir": str(value)}) is None
            assert infer_project_dir({"output_path": str(value)}) is None

    def test_dot_dot_inside_the_root_names_the_real_owner(self, root):
        value = root / "冷笑话" / ".." / FLAT / "assets" / "x.png"
        assert infer_project_dir({"output_path": str(value)}) == root / FLAT
        assert infer_project_dir({"output_path": str(root / TWO / ".." / "x.png")}) is None

    def test_symlinked_folder_leaving_the_root_is_rejected(self, root, tmp_path):
        outside = _standard(tmp_path, "outside-film")
        _symlink(root / "linked-film", outside, directory=True)
        _symlink(root / "冷笑话" / "linked", outside, directory=True)
        for rel in ("linked-film", "linked-film/assets/x.png", "冷笑话/linked/assets/x.png"):
            assert infer_project_dir({"project_dir": str(root / rel)}) is None, rel
            assert infer_project_dir({"output_path": str(root / rel)}) is None, rel

    def test_symlinked_output_file_leaving_the_root_is_rejected(self, root, tmp_path):
        target = tmp_path / "elsewhere.png"
        target.write_bytes(b"x")
        link = root / TWO / "assets" / "images" / "out.png"
        _symlink(link, target, directory=False)
        assert infer_project_dir({"output_path": str(link)}) is None

    def test_symlink_inside_the_root_names_the_real_project(self, root):
        _symlink(root / "冷笑话" / "alias", root / FLAT, directory=True)
        value = root / "冷笑话" / "alias" / "assets" / "x.png"
        assert infer_project_dir({"output_path": str(value)}) == root / FLAT
        ids = [ref.project_id for ref in discover_projects(root, exclude_patterns=())]
        assert ids == EVERY_PROJECT  # the link itself is still not a project

    def test_symlinked_root_still_attributes(self, root, tmp_path, monkeypatch):
        alias = tmp_path / "videos-alias"
        _symlink(alias, root, directory=True)
        monkeypatch.setattr(events, "PROJECTS_DIR", alias)
        target = {"output_path": str(alias / TWO / "assets" / "x.png")}
        assert infer_project_dir(target) == alias / TWO
        assert infer_project_dir({"output_path": str(root / TWO / "assets" / "x.png")}) == alias / TWO

    @pytest.mark.parametrize("inputs", [
        None, "not-a-dict", [], {}, {"output_path": ""}, {"output_path": 7},
        {"project_dir": None}, {"output_path": "bad\x00path"}, {"project_dir": "relative/elsewhere"},
    ])
    def test_unusable_inputs_are_simply_unattributed(self, root, inputs):
        assert infer_project_dir(inputs) is None

    def test_lookup_failure_never_raises(self, root, monkeypatch):
        def boom(*_args, **_kwargs):
            raise RuntimeError("discovery broke")

        monkeypatch.setattr(events, "find_owner", boom)
        assert infer_project_dir({"output_path": str(root / TWO / "x.png")}) is None


class TestEventFileBoundaries:
    def test_symlinked_events_file_is_never_written_through(self, root, tmp_path):
        outside = tmp_path / "outside.jsonl"
        outside.write_text("", encoding="utf-8")
        _symlink(root / TWO / "events.jsonl", outside, directory=False)
        emit_event(root / TWO, {"tool": "t", "event": "start"})
        assert outside.read_text(encoding="utf-8") == ""
        assert (root / TWO / "events.jsonl").is_symlink()

    def test_dangling_events_symlink_does_not_create_its_target(self, root, tmp_path):
        target = tmp_path / "not-there.jsonl"
        _symlink(root / TWO / "events.jsonl", target, directory=False)
        emit_event(root / TWO, {"tool": "t", "event": "start"})
        assert not target.exists()

    def test_events_symlink_into_another_project_is_not_shared(self, root):
        emit_event(root / FLAT, {"tool": "flat-tool", "event": "start"})
        _symlink(root / TWO / "events.jsonl", root / FLAT / "events.jsonl", directory=False)
        emit_event(root / TWO, {"tool": "nested-tool", "event": "start"})
        assert [e["tool"] for e in read_events(root / FLAT)] == ["flat-tool"]
        assert read_events(root / TWO) == []

    def test_symlinked_events_file_is_not_read(self, root, tmp_path):
        outside = tmp_path / "private.jsonl"
        outside.write_text('{"secret": 1}\n', encoding="utf-8")
        _symlink(root / TWO / "events.jsonl", outside, directory=False)
        assert read_events(root / TWO) == []

    def test_symlinked_project_directory_is_never_written_into(self, root, tmp_path):
        outside = _standard(tmp_path, "outside-film")
        _symlink(root / "linked-film", outside, directory=True)
        emit_event(root / "linked-film", {"tool": "t", "event": "start"})
        assert _event_logs(outside) == []

    def test_regular_log_keeps_appending(self, root):
        emit_event(root / TWO, {"tool": "t", "event": "start"})
        emit_event(str(root / TWO), {"tool": "t", "event": "finish", "cost_usd": 0.0})
        stream = read_events(root / TWO)
        assert [e["event"] for e in stream] == ["start", "finish"]
        assert stream[1]["cost_usd"] == 0.0
        assert os.path.isfile(root / TWO / "events.jsonl")
