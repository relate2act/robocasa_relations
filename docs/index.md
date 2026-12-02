# RoboCasa-Relations

RoboCasa-Relations is a benchmark of language-specified spatial relations for a mobile manipulator.
A command such as `move apple on plate` or `move boxed_drink left_of plate` is executed by a Franka
Panda on an Omron mobile base in a RoboCasa kitchen with an island counter. The six relations are
`in`, `on`, `left_of`, `right_of`, `behind` and `in_front_of`; the four directional ones are
defined in the **robot's own frame**, so they mean the same thing in every kitchen. Tasks chain
one to four commands. Every demonstration is produced by a scripted planner, checked by the same
relation predicate that the benchmark uses for scoring, and recorded with robot state, actions
and the full simulator state, so any camera can be re-rendered afterwards (see
[Replay and depth](replay.md)).

[Hugging Face dataset](https://huggingface.co/datasets/daniekpo/Robocasa-Relations) · [Benchmark code](https://github.com/relate2act/robocasa_relations) · [Relate2Act project page](https://relate2act.github.io/) · [Paper](https://arxiv.org/abs/2612.02433)

## Headline numbers

| | |
|---|---|
| Published episodes | 6,358 in 11 datasets (LeRobot v3), 4.59 M frames at 20 Hz, 35 GB |
| Tasks | 84: 55 base, 11 order, 2 train_added, 16 composition |
| Relations | `in`, `on`, `left_of`, `right_of`, `behind`, `in_front_of` |
| Kitchens | 7 training layouts and 3 test layouts, 50 training styles and 10 test styles |
| Splits | train, val, test_id, test_style, test_layout, test_both |
| Published video | front camera, 320x240, h264 (all other cameras can be replayed, with depth) |
| Collection | 98.7 % of the planned scenes accepted (6,358 of 6,440), see [Collection](collection.md) |

## Camera views

The same moment of one episode (`base/val`, episode 3, frame 200) from three of the five cameras.
The front camera is the published video; the others are re-rendered with the replay script.

| Front (`robot_and_counter`) | Camera A (`side_low`) | Wrist (`robot0_eye_in_hand`) |
|---|---|---|
| ![front camera](assets/front.png) | ![camera A](assets/camera_a.png) | ![wrist camera](assets/wrist.png) |

## Where to go next

- What is asked of the robot: [Tasks](tasks.md) and [Splits](splits.md).
- Using the data: [Data format](data_format.md) and [Replay and depth](replay.md).
- How it was produced and what is missing: [Collection](collection.md).
- How to score a policy: [Evaluation](evaluation.md).
