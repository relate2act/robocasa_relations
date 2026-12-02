---
# Hugging Face dataset card. Upload as README.md at the root of the dataset repository.
license: cc-by-4.0
task_categories:
  - robotics
tags:
  - LeRobot
  - robocasa
  - robosuite
  - mujoco
  - manipulation
  - mobile-manipulation
  - spatial-relations
  - language-conditioned
  - simulation
pretty_name: RoboCasa-Relations
size_categories:
  - 1M<n<10M
configs:
  - config_name: base_train
    default: true
    data_files: base/train/data/*/*.parquet
  - config_name: base_val
    data_files: base/val/data/*/*.parquet
  - config_name: base_test_id
    data_files: base/test_id/data/*/*.parquet
  - config_name: base_test_style
    data_files: base/test_style/data/*/*.parquet
  - config_name: base_test_layout
    data_files: base/test_layout/data/*/*.parquet
  - config_name: base_test_both
    data_files: base/test_both/data/*/*.parquet
  - config_name: order_train
    data_files: order/train/data/*/*.parquet
  - config_name: order_val
    data_files: order/val/data/*/*.parquet
  - config_name: train_added_train
    data_files: train_added/train/data/*/*.parquet
  - config_name: train_added_val
    data_files: train_added/val/data/*/*.parquet
  - config_name: composition
    data_files: composition/composition/data/*/*.parquet
---

# RoboCasa-Relations

RoboCasa-Relations is a simulated benchmark of language-specified spatial relations for a mobile
manipulator. A command such as `move apple on plate` or `move boxed_drink left_of plate` is executed
by a Franka Panda on an Omron mobile base in a RoboCasa kitchen with an island counter. The six
relations are `in`, `on`, `left_of`, `right_of`, `behind` and `in_front_of`; the four directional
ones are defined in the robot's own frame, so they mean the same thing in every kitchen. Tasks chain
one to four commands.

Every demonstration is produced by a scripted planner, accepted only when the benchmark's own relation
predicate holds after every command, and recorded with robot state, actions and the full MuJoCo state
of every frame, so any camera, with metric depth, can be re-rendered afterwards.

- [Benchmark documentation](https://relate2act.github.io/robocasa_relations/) covers tasks, splits, data format, replay, collection, and evaluation.
- [Benchmark code](https://github.com/relate2act/robocasa_relations) includes collection, replay, and evaluation.
- [Relate2Act project page](https://relate2act.github.io/) and [paper](https://arxiv.org/abs/2612.02433).

| | |
|---|---|
| Episodes | 6,358 in 11 LeRobot v3 datasets, 4.59 M frames at 20 Hz, 35 GB |
| Tasks | 84: 55 base, 11 order, 2 train_added, 16 composition |
| Robot | Franka Panda on an Omron mobile base (`PandaOmron`), joint-position control |
| Kitchens | RoboCasa layouts with an island: 7 training and 3 test layouts; 50 training and 10 test styles |
| Video | front camera `robot_and_counter`, 320x240 RGB, h264 |
| Per-episode extras | MuJoCo states, scene model, camera calibration, object poses, surface point tracks, relation labels |

## Repository layout

The repository holds 11 LeRobot v3 datasets, one per subfolder `<family>/<split>`. Each subfolder is a
complete dataset with its own `meta/info.json`. Next to them, `trials/` holds the evaluation trial
tables and `provenance.json` the code commits the data were built with.

```text
trials/<split>.jsonl                   one row per evaluation trial (test_id, test_style, test_layout,
                                       test_both, order, composition)
provenance.json                        robosuite, RoboCasa and dataset code commits
<family>/<split>/
  meta/info.json, meta/stats.json, meta/tasks.parquet, meta/episodes/   LeRobot v3 metadata
  meta/manifest.jsonl                  one row per episode: task, split, layout, style, seed, stem
  data/chunk-000/file-NNN.parquet      frame table
  videos/observation.images.robot_and_counter/chunk-000/file-NNN.mp4
  extras/episode_NNNNNN/               per-episode files (states.npz, model.xml.gz, scene.json, ...)
```

| Dataset | Episodes | Frames | Size |
|---|---|---|---|
| `base/train` | 2,723 | 1,812,306 | 14 GB |
| `base/val` | 547 | 362,284 | 2.8 GB |
| `base/test_id` | 549 | 363,496 | 2.8 GB |
| `base/test_style` | 544 | 356,221 | 2.6 GB |
| `base/test_layout` | 543 | 359,488 | 2.8 GB |
| `base/test_both` | 541 | 351,452 | 2.7 GB |
| `order/train` | 544 | 617,299 | 5.0 GB |
| `order/val` | 109 | 121,614 | 1.0 GB |
| `train_added/train` | 83 | 78,091 | 0.5 GB |
| `train_added/val` | 15 | 14,049 | 0.1 GB |
| `composition/composition` | 160 | 155,713 | 1.0 GB |
| **Total** | **6,358** | **4,592,013** | **35 GB** |

Most of the size is in `extras/` (the surface point tracks and the MuJoCo states). The metadata, frame
tables and videos alone are about 12 GB.

### Frame table

| Column | Shape | Meaning |
|---|---|---|
| `observation.state` | 39 | robot proprioception (joints, end effector, gripper, base) |
| `observation.eef_pose_world` | 7 | gripper site pose, world frame, `x y z qx qy qz qw` |
| `observation.robot0_eef_quat_site` | 4 | gripper site orientation, xyzw |
| `observation.images.robot_and_counter` | 240x320x3 | front camera video |
| `action` | 8 | next gripper site pose (world frame) and gripper command |
| `action_relative` | 8 | next site pose relative to the current one, and gripper command |
| `action_joint` | 13 | the joint-position controller action that was executed |
| `annotation.command_index`, `annotation.active_command` | | the command being executed, e.g. `move(apple, on, plate)` |
| `next.reward`, `next.done` | | 1.0 when a command completes; true on the last frame |

The LeRobot `task` of an episode is its scene stem (for example
`1step_apple_in_basket_easy__d050`), not a language instruction; the commands are in
`annotation.active_command` and in `extras/episode_*/task.json`. Depth and the other cameras are not
stored; they are regenerated by replaying `extras/episode_*/states.npz`. The full column definitions,
units and frame conventions are on the data format page of the documentation.

## Splits and what they test

Every scene is a RoboCasa kitchen layout with a texture and object style set. Base tasks have 100
planned scenes each, split as below; layouts and styles are drawn from fixed pools.

| Dataset | Layouts | Styles | Tests |
|---|---|---|---|
| `base/train`, `base/val` | train pool (12, 15, 24, 25, 29, 48, 56) | 11 to 60 | training and validation |
| `base/test_id` | train pool | 11 to 60 | new object placements in seen kitchens and styles |
| `base/test_style` | train pool | 1 to 10 | unseen textures and object styles |
| `base/test_layout` | test pool (2, 4, 7) | 11 to 60 | unseen kitchens |
| `base/test_both` | test pool | 1 to 10 | unseen kitchens and unseen styles |
| `order/train`, `order/val` | train pool | 11 to 60 | trained second command orders of 11 multi-step tasks; the remaining orders are held out (41 orders over 15 tasks, evaluated on the `base/test_id` scenes without demonstrations) |
| `train_added/train`, `train_added/val` | train pool | 11 to 60 | two tasks added so that each element of a composition test is seen in training |
| `composition/composition` | train pool | 11 to 60 | evaluation only: 16 (object, relation, destination) triples that never occur in training while each element does |

The test datasets provide verified initial states for evaluation: a trial starts from the stored
scene of an episode. Trials per split: `test_id` 549, `test_style` 544, `test_layout` 543,
`test_both` 541, held-out orders 406, composition 160.

### Trial tables

`trials/<split>.jsonl` lists the trials of an evaluation split in their fixed order, one JSON row per
trial: `trial` (its name), `group` and `episode_index` (the episode whose stored scene it starts
from), `task`, `stem`, `order` (the held-out command order, `order` split only), `demo`, `layout`,
`style`, `commands` (the commands in the order they are judged), `seed` and `scene_sha256` (of the
episode's `scene.json`). `seed` is the trial's seed: an evaluator seeds the policy's sampling with
`seed` plus its own inference seed and takes the seed from the table, never from the trial name.

## Loading

Each subfolder loads with LeRobot (`lerobot>=0.4`, codebase version v3.0). Download the group you
need and point `root` at its subfolder:

```python
from huggingface_hub import snapshot_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset

REPO_ID = "daniekpo/Robocasa-Relations"
GROUP = "base/val"

local_dir = snapshot_download(
    REPO_ID,
    repo_type="dataset",
    allow_patterns=[f"{GROUP}/meta/*", f"{GROUP}/data/*", f"{GROUP}/videos/*"],  # add f"{GROUP}/extras/*" for replay
)
dataset = LeRobotDataset(REPO_ID, root=f"{local_dir}/{GROUP}", video_backend="pyav")
frame = dataset[0]
print(len(dataset), frame["annotation.active_command"], frame["observation.images.robot_and_counter"].shape)
```

`video_backend="pyav"` avoids the ffmpeg libraries that the torchcodec backend needs. The frame
tables can also be read directly with `datasets` through the configs of this repository, for example
`load_dataset(REPO_ID, "base_val")` (no video).

To find an episode by task or scene, read `meta/manifest.jsonl` of the group; episodes are stored
in publish order, not task order.

## Replay and evaluation

- **Replay and depth.** `scripts/replay_episode.py` in the code repository re-renders any of the five
  cameras of an episode at any resolution, with metric depth, from `extras/episode_*/states.npz` and
  `model.xml.gz`, in plain MuJoCo 3.3.1. The scene model refers to the robosuite and RoboCasa assets,
  which are not part of this dataset; the replay page of the documentation lists what to install.
- **Evaluation.** A trial runs a policy from the stored scene of a test episode for at most 3,200
  control steps; it succeeds when every command has been completed in order (grasp, release, then the
  relation holds). `python -m robocasa_relations.trial_evaluation --root <dataset root> --split
  test_id --policy my_module:MyPolicy --output results/ --asset-root auto` runs a policy (a class with
  `reset(trial, seed)` and `act(observation) -> (13,) action`) on every trial of a split and writes
  per-trial results and a summary (success rate overall and per command count). The protocol, the
  success checker (`policy_evaluation.CommandChecker`) and the tables a complete report contains are
  on the evaluation page of the documentation.

The per-episode `extras/` folders (`states.npz`, `model.xml.gz`, `scene.json`, `task.json`,
`camera_calibration.npz`) are what replay and evaluation read; download them for those uses.

## Citation

```bibtex
@misc{ekpo2026relate2act,
  title={Relate2Act: A Relationship-Conditioned Policy for Long-Horizon Manipulation},
  author={Daniel Ekpo and Pranav Puranik and Prateksha Udhayanan and Anubhav Gupta and Pulkit Kumar and Abhinav Shrivastava},
  year={2026},
  eprint={2612.02433},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2612.02433},
}
```

Please also cite RoboCasa and RoboSuite, on which the scenes and the robot are built.

## License

The dataset is released under the [Creative Commons Attribution 4.0 International
license](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0).

The scenes are built and rendered with [RoboCasa](https://github.com/robocasa/robocasa) (code MIT;
assets and datasets CC BY 4.0) and [robosuite](https://github.com/ARISE-Initiative/robosuite)
(MIT); attribute both when you use or redistribute this dataset. RoboCasa's object assets come from
Objaverse, Lightwheel and AI-generated sources; Objaverse objects carry their own per-object Creative
Commons licenses, which apply to their renders. The asset files themselves are not part of this
dataset: replay and evaluation use a RoboCasa and robosuite installation.
