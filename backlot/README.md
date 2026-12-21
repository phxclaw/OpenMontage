# Backlot — the living storyboard

A read-only local board that shows a production happening: pipeline stages
lighting up, the script as a screenplay page, the scene plan as a filmstrip
that fills in as assets generate, decisions, spend, and activity — all
derived from what the pipeline already writes to `projects/<id>/`.

```bash
python -m backlot open <project-id>   # start server if needed + open browser
python -m backlot open 类型/项目        # a nested project, by its path under the root
python -m backlot open                # library view (all projects)
python -m backlot serve --port 4750   # run the server in the foreground
```

Backlot binds to `127.0.0.1` and accepts HTTP requests only for `127.0.0.1`
or `localhost`, on the selected port. Other `Host` headers receive HTTP 400
to protect local project data from DNS rebinding.

## How it stays live

No agent involvement. A `watchfiles` watcher on the projects root publishes change
notifications over SSE; the browser refetches board state. State sources:

| Board element | Disk source |
|---|---|
| identity / rail order | `project.json` + `pipeline_defs/<type>.yaml` |
| stage states, gates, versions | `checkpoint_<stage>.json` + `history/` |
| script card / modal | `artifacts/script.json` |
| filmstrip cards | `scene_plan × script × asset_manifest` join |
| generating shimmer, activity | `events.jsonl` (written by `BaseTool` instrumentation) |
| cost meter | checkpoint `cost_snapshot` |
| renders | `renders/*.mp4` (+ root-level mp4 heuristic) |

Projects without checkpoints degrade gracefully to a "what the watcher
found" view — media, snapshots, renders.

**Replay**: a completed run can be scrubbed end-to-end (▶ REPLAY RUN on the
board) — reconstructed from checkpoint history and event timestamps.

Try it without a real production:

```bash
python scripts/backlot_simulate_run.py          # live demo run (~1 min)
python -m backlot open backlot-demo-run
```

## Nested project folders

Backlot reads one projects root — `projects/` in the repo, or whatever
`OPENMONTAGE_PROJECTS_DIR` points at — and finds the projects inside it at
**any depth**. Point it at a library organised your own way and every real
workspace shows up; the folders that only organise them do not.

```bash
OPENMONTAGE_PROJECTS_DIR=~/videos python -m backlot serve
```

```
~/videos/
├── flat-film/                          # project   → id  flat-film
├── 冷笑话/                              # category  (not listed)
│   ├── 日记/                            # project   → id  冷笑话/日记
│   └── polar-bear/                     # delivery folder (not listed)
│       ├── renders/
│       └── OpenMontage工程/             # project   → id  冷笑话/polar-bear/OpenMontage工程
├── 现代诗/
│   └── 日记系列/                         # series    (not listed)
│       └── 日记/                        # project   → id  现代诗/日记系列/日记
├── 模型测试/
│   └── demos/                          # project (lightweight: only renders/)
│       └── renders/
└── 制作素材/                             # material library (not listed, not searched)
    └── clip-pack/renders/
```

There is one root. To cover several folders, point the root at their common
parent.

**What counts as a project.** Discovery goes by what is on disk, not by depth
or folder name:

| A folder is a project when it has | Notes |
|---|---|
| `project.json` or `checkpoint_<stage>.json` | A standard workspace. Nothing below it is searched. |
| `events.jsonl` or a `renders/` folder | A lightweight workspace — unless a project is found further down, in which case the deeper one wins and this folder is just its container. |
| *(directly under the root only)* `artifacts/`, `assets/`, `snapshots/` or a video file | The flat layout's "whatever is on disk" board, kept for old top-level folders. |

Never a project, and never searched: a project's own working folders
(`renders`, `assets`, `artifacts`, `tmp`, `temp`, `cache`, `history`,
`snapshots`, `exports`, `revisions`, `node_modules`), folders starting with `.`
or `_`, and material libraries — `materials`, or any folder whose name starts
or ends with `素材` (`素材`, `制作素材`, `素材库`). To leave out more, list folder-name
patterns in `OPENMONTAGE_PROJECTS_EXCLUDE` (comma separated, `*` wildcards,
case-insensitive): `OPENMONTAGE_PROJECTS_EXCLUDE="归档-*,scratch"`.

**Ids and links.** A project's id is its path relative to the root, so two
projects called `日记` in different folders are different projects with
different links, and cards and board headers show that path to tell them
apart. The id is used the same way everywhere:

```
/p/冷笑话/日记                                   board
/api/project/冷笑话/日记/state                   board state   (…/events for the live feed)
/media/冷笑话/日记/renders/final.mp4             file
/thumb/冷笑话/日记/assets/images/sc1.png?w=640   thumbnail
python -m backlot open 冷笑话/日记
```

Projects directly under the root keep their bare-name id, so existing links
and `python -m backlot open <project-id>` work unchanged. An old `/p/<name>`
link to a project that has since been moved into a sub-folder redirects to its
new address when exactly one project has that folder name; if several do, the
link is not guessed.

**Boundaries.** Backlot stays read-only. Symlinked folders are not followed,
so a link cannot bring a folder from outside the root into the library, and a
file is only served from inside its own project (a symlink that leaves the
project is refused). Moving or renaming a project folder changes its id.

**Unchanged.** Where the pipeline writes is not affected: `init_project`,
checkpoints and tool events still use `OPENMONTAGE_PROJECTS_DIR/<project-id>`.
Tool events are still attributed to the first folder under the root: a tool
writing into a nested project logs to `<root>/<first-folder>/events.jsonl`,
not to the nested project's own, so that project's live "generating" shimmer
and activity feed stay empty. (A category folder that picks up such a log is
still treated as a category.)

## Series

Several projects can be episodes of one show. Add an optional `series` label
to each episode's `project.json` (or pass `series=` to
`lib.checkpoint.init_project`). It is a label, independent of where the folders
live; nothing moves.

```json
{ "title": "Episode 3: The Heist", "pipeline_type": "animation", "series": "my-show" }
```

- The library shows one card per series next to the loose projects.
- `/?series=my-show` opens the series: the usual project grid, filtered, with
  links back to the library and to the series list (`/?view=series`).
- An episode's board links back to its series.

Projects without `series` (including older projects with no `project.json`)
show as loose cards, exactly as before.

Design doc: `internal/design/LIVING_STORYBOARD.md`.
