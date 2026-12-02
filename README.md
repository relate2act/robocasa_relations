# robocasa_relations

Code of RoboCasa-Relations, a benchmark of multi-step pick-and-place tasks whose commands are
`move <object> <relation> <target>` (`in, on, left_of, right_of, behind, in_front_of`): scripted-oracle
collection, dataset writing (LeRobot v3), replay and evaluation.

The package imports public `robocasa` (upstream commit `4f8a298`, v1.0) and public `robosuite` (commit `5ce6643f`,
v1.5.2 plus 13 upstream commits) only, and refuses to import anything else (`environment_guard.py`).

## Install

robocasa_relations needs robosuite and RoboCasa as git checkouts at pinned commits (robosuite
`5ce6643f` is v1.5.2 plus 13 upstream commits, RoboCasa `4f8a298` is v1.0); the package refuses to
import with any other version (`environment_guard.py`). MuJoCo must be exactly 3.3.1 (asserted by
RoboCasa). RoboCasa pins `lerobot==0.3.3`, which conflicts with the `lerobot==0.4.4` this package
needs, so both checkouts are installed without dependencies:

```zsh
git clone https://github.com/ARISE-Initiative/robosuite && git -C robosuite checkout 5ce6643f
git clone https://github.com/robocasa/robocasa && git -C robocasa checkout 4f8a298
pip install --no-deps -e ./robosuite -e ./robocasa
pip install "robocasa_relations[motion-planning] @ git+https://github.com/relate2act/robocasa_relations"
python -m robocasa.scripts.download_kitchen_assets   # one-off, ~23 GB of kitchen assets
```

`motion-planning` installs ompl 2.0.1, which the scripted oracle needs; replay and evaluation do
not. For development, clone this repository and install it editable with
`pip install -e ".[dev,motion-planning]"` instead of the `git+` line. RoboCasa writes a temporary
object xml next to each asset on every scene build, so its checkout must be writable and have free
space.

## Data

The [Hugging Face dataset card](https://huggingface.co/datasets/daniekpo/Robocasa-Relations) explains how to download individual dataset groups
(CC BY 4.0, LeRobot v3). The [benchmark documentation](https://relate2act.github.io/robocasa_relations/) covers tasks, splits, data format,
replay, collection, and evaluation. See the [Relate2Act paper](https://arxiv.org/abs/2612.02433) and [project page](https://relate2act.github.io/)
for the method and results.

## Tests and lint

```zsh
python -m pytest -q   # ROBOCASA_RELATIONS_ROOT=<dataset root> also runs the replay test
python -m ruff check . && python -m ruff format --check .
```

## Layout

- `src/robocasa_relations/`: scene/task config schema (`scene_config`, `task_config`, `task_suite`), placement
  sampler, `ConfiguredKitchen`, oracles (`oracles/`), recorder and replay (`data_collection/`), scripts
  (`scripts/`), and the bundled configs (`scene_configs/`, `task_configs/`, `task_suites/`, `controllers/`).
- `tests/`: unit tests.

## First commands

Collect one demo of a base task (needs a GPU with EGL):

```zsh
python -m robocasa_relations.scripts.collect_task_demos --task 1step_apple_in_basket_easy \
    --output <output dir>/smoke/demo --num-demos 1 --seed 2000000 \
    --max-attempts 3 --motion-executor planned --no-store-depth --review-video-fps 60
```

## Replay and evaluation

Replay an episode against its published video (plain MuJoCo, see `docs/replay.md`):
`python scripts/replay_episode.py <root>/<family>/<split> <episode_index> --verify --asset-root auto`.

Run a policy on the published trials (per-trial results and `summary.json`; the replay policy is the
check that the evaluator reproduces the demonstrations):

```zsh
python -m robocasa_relations.trial_evaluation --root <dataset root> \
    --split test_id --policy robocasa_relations.trial_evaluation:ReplayPolicy --output output/eval_replay \
    --asset-root auto --trials 1step_apple_in_basket_easy__d060
```

## Trying a camera by hand

`render_camera_probe` renders the front camera and your own camera for one layout (about 30 s on a GPU node, EGL),
with the placement box outlined in green, and prints how the box sits in the image:

```zsh
python -m robocasa_relations.scripts.render_camera_probe --layout 12 \
    --pos 0.0 0.59 1.79 --lookat 0.0 0.09 0.92 --fovy 43.4 --out /tmp/probe.png
```

Coordinates are in the island frame: x along the island's long axis, y across it (the robot stands at the -y edge
facing +y), z up, counter top at z = 0.92. The first printed line is the workspace centre in that frame (it already
includes the layout's robot base offset). The output has the box width as a fraction of the image width (1.00 fills
it), where the box's robot-side edge falls from the top of the image (0.00 is the top edge), the smallest fovy that
shows the whole box, and the fraction of the image the robot occupies. `render_layout_views --cameras ...` renders the
built-in candidates on several layouts at once.
