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

**Tool events.** Every tool call is logged to the `events.jsonl` of the
project it works in, wherever that project sits — this is what drives the
"generating" shimmer and the activity feed. Nothing has to be passed for it:
`BaseTool` looks at the call's explicit `project_dir` / `project_path`, then
at its path arguments (`output_path`, `output_dir`, `input_path`, …), and
logs to the first one that lies in a project — the project that owns that path
by the rules above.

| The tool is given | Its events go to |
|---|---|
| `冷笑话/日记/assets/images/sc1.png` | `冷笑话/日记/events.jsonl` |
| `现代诗/日记系列/日记/renders/final.mp4` | `现代诗/日记系列/日记/events.jsonl` (the other `日记` is untouched) |
| `冷笑话/polar-bear/OpenMontage工程/renders/build` | `冷笑话/polar-bear/OpenMontage工程/events.jsonl` |
| `模型测试/demos/renders/take-2.mp4` | `模型测试/demos/events.jsonl` (lightweight projects too) |
| `flat-film/assets/images/sc1.png` | `flat-film/events.jsonl`, as before |
| `冷笑话/polar-bear/renders/final.mp4` (the delivery folder) | nowhere |
| `冷笑话/cover.png`, `冷笑话/new-folder/clip.mp4` (a category, an unknown folder in it) | nowhere |
| `制作素材/clip-pack/renders/a.mp4`, `tmp/…`, anything outside the root | nowhere |

- A path owned by no project attributes nothing; if no argument of the call
  lies in a project, the call is not logged. It is never charged to the
  folder above, so a category does not pick up an `events.jsonl`. (One left
  there by an older version is ignored: the folder stays a category.)
- A nested folder becomes a project by its markers — run `init_project`, or
  let it gain a `renders/` folder — not by a tool writing somewhere inside it.
  Events start once the marker exists.
- Directly under the root the flat behaviour is kept: a new or still-unmarked
  folder is treated as a workspace as soon as a tool is pointed at it, writes
  a file straight into it (`<name>/cover.png`) or into one of its working
  folders (`<name>/assets/…`, `<name>/renders/…`) — unless a project already
  lives further down, then it is a category. A path through any other
  sub-folder (`<name>/<new-folder>/…`) is not logged, so a brand-new category
  is not mistaken for a workspace by a tool working in a folder inside it. An
  empty top-level folder that a tool writes a file directly into cannot be
  told apart from a new flat workspace and is treated as one.
- The lookup reads the folders along the path, never the whole library. For
  a folder without a `project.json` or checkpoint it also looks through that
  folder's own sub-folders (working folders excluded) for a deeper project,
  stopping at the first.
- Paths are resolved first: `..` segments and symlinks count for where they
  really lead, so a path that ends up outside the root is not logged, and one
  that lands in another project is logged there. A symlinked `events.jsonl`
  is never written through or read, and nothing is written into a symlinked
  project folder.

**Unchanged.** Where the pipeline writes is not affected: `init_project` and
checkpoints still use `OPENMONTAGE_PROJECTS_DIR/<project-id>`. Existing
`events.jsonl` files are left where they are; nothing is moved or rewritten.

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
