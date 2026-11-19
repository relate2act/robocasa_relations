# Tasks

A task is a scene (objects on the island counter of one kitchen) plus a list of one to four
commands, executed in order. A command is `move <object> <relation> <target>`.

The task names below are the identifiers used in the data (`meta/manifest.jsonl`,
[Per-task counts](task_counts.md)); the scenes of a task are `<task>__dNNN`.

## Relations

`in` and `on` are receptacle checks (the object rests in or on the target). The four directional
relations are evaluated in the **robot base frame at the first tick of the episode**:
`x_r` is the robot's forward axis, `y_r` its left axis, `z` up. The robot always stands at the
island edge facing the island, so `left_of` and `right_of` run along the island's long axis and
`behind` and `in_front_of` across its short axis.

```text
                far edge of the placement box (x_r = 0.79 m)
    +--------------------------------------------------------+
    |      behind(T): source farther from the robot (+x_r)    |
    |                          ^                              |
    |  right_of(T)      +------+------+        left_of(T)      |
    |  source  <------  |  target T   |  ------>  source      |
    |                   +------+------+                       |
    |                          v                              |
    |      in_front_of(T): source nearer the robot (-x_r)     |
    +--------------------------------------------------------+
                near edge (x_r = 0.38 m)
                robot base at x_r = 0, facing +x_r; left is +y_r
```

With `S` and `T` the robot-frame extents of the two objects (`[[min_x, min_y], [max_x, max_y]]`,
the world-aligned boxes rotated into the robot frame and re-bounded) and a tolerance of 0.025 m:

| Relation | Holds when |
|---|---|
| `left_of(T)` | `S.min_y >= T.max_y - tol` and the x extents overlap |
| `right_of(T)` | `S.max_y <= T.min_y + tol` and the x extents overlap |
| `in_front_of(T)` | source nearer the robot: `S.max_x <= T.min_x + tol` and the y extents overlap |
| `behind(T)` | `S.min_x >= T.max_x - tol` and the y extents overlap |
| `in`, `on` | the receptacle check of the oracle (`in` and `on` share one function) |

The oracle that plans the motion, the success checker and the label generator share the same checks
(`relations.relation_holds` for directional relations, the receptacle check for `in` and `on`), so a demonstration is accepted exactly when the benchmark's own
predicate says the commands hold. The per-frame truth of every pairwise relation is stored in each
episode (see [Data format](data_format.md)).

The placement box on the counter is the same on every layout: 0.38 to 0.7874 m ahead of the base
and 0.5 m to either side. Depth relations (`behind`, `in_front_of`) need room for the source and the
target along the 0.41 m forward axis; see [Collection](collection.md) for how that shaped the tasks.

## Base tasks (55)

Most base tasks come in an easy, medium and hard variant (names ending in `_easy`, `_medium` or
`_hard`: 0, 2 or 4 distractor objects). Counted over the 55 tasks, the commands are 30 `in`,
28 `on`, 12 `right_of`, 9 `left_of`, 9 `in_front_of` and 9 `behind`.

| Task | Steps | Commands |
|---|---|---|
| `1step_apple_in_basket_easy` | 1 | apple in basket |
| `1step_apple_in_basket_hard` | 1 | apple in basket |
| `1step_apple_in_basket_medium` | 1 | apple in basket |
| `1step_boxed_drink_in_front_of_cup_easy` | 1 | boxed_drink in_front_of cup |
| `1step_boxed_drink_in_front_of_cup_medium` | 1 | boxed_drink in_front_of cup |
| `1step_boxed_drink_on_scale_easy` | 1 | boxed_drink on digital_scale |
| `1step_boxed_drink_on_scale_hard` | 1 | boxed_drink on digital_scale |
| `1step_boxed_drink_on_scale_medium` | 1 | boxed_drink on digital_scale |
| `1step_can_behind_cup_easy` | 1 | can behind cup |
| `1step_can_behind_cup_medium` | 1 | can behind cup |
| `1step_can_in_front_of_mug_easy` | 1 | can in_front_of mug |
| `1step_can_in_front_of_mug_medium` | 1 | can in_front_of mug |
| `1step_ketchup_behind_mug_easy` | 1 | ketchup behind mug |
| `1step_ketchup_behind_mug_medium` | 1 | ketchup behind mug |
| `1step_mango_on_plate_easy` | 1 | mango on plate |
| `1step_mango_on_plate_hard` | 1 | mango on plate |
| `1step_mango_on_plate_medium` | 1 | mango on plate |
| `1step_milk_behind_glass_cup_easy` | 1 | milk behind glass_cup |
| `1step_milk_behind_glass_cup_medium` | 1 | milk behind glass_cup |
| `1step_mustard_behind_teapot_easy` | 1 | mustard behind teapot |
| `1step_mustard_behind_teapot_hard` | 1 | mustard behind teapot |
| `1step_mustard_behind_teapot_medium` | 1 | mustard behind teapot |
| `1step_mustard_in_front_of_teapot_easy` | 1 | mustard in_front_of teapot |
| `1step_mustard_in_front_of_teapot_medium` | 1 | mustard in_front_of teapot |
| `1step_potato_in_pot_easy` | 1 | potato in pot |
| `1step_potato_in_pot_hard` | 1 | potato in pot |
| `1step_potato_in_pot_medium` | 1 | potato in pot |
| `2step_can_weigh_and_move_right_easy` | 2 | can on digital_scale; can right_of digital_scale |
| `2step_can_weigh_and_move_right_hard` | 2 | can on digital_scale; can right_of digital_scale |
| `2step_can_weigh_and_move_right_medium` | 2 | can on digital_scale; can right_of digital_scale |
| `2step_drink_front_can_right_jug_easy` | 2 | boxed_drink in_front_of jug; can right_of jug |
| `2step_drink_front_can_right_jug_hard` | 2 | boxed_drink in_front_of jug; can right_of jug |
| `2step_drink_front_can_right_jug_medium` | 2 | boxed_drink in_front_of jug; can right_of jug |
| `2step_ketchup_scale_onion_pot_easy` | 2 | ketchup on digital_scale; onion in pot |
| `2step_ketchup_scale_onion_pot_hard` | 2 | ketchup on digital_scale; onion in pot |
| `2step_ketchup_scale_onion_pot_medium` | 2 | ketchup on digital_scale; onion in pot |
| `2step_lemon_corn_in_pot_easy` | 2 | lemon in pot; corn in pot |
| `2step_lemon_corn_in_pot_hard` | 2 | lemon in pot; corn in pot |
| `2step_lemon_corn_in_pot_medium` | 2 | lemon in pot; corn in pot |
| `2step_potatoes_on_cutting_board_easy` | 2 | potato on cutting_board; sweet_potato on cutting_board |
| `2step_potatoes_on_cutting_board_hard` | 2 | potato on cutting_board; sweet_potato on cutting_board |
| `2step_potatoes_on_cutting_board_medium` | 2 | potato on cutting_board; sweet_potato on cutting_board |
| `3step_apple_place_setting` | 3 | apple on plate; boxed_drink left_of plate; can right_of plate |
| `3step_cooking_prep` | 3 | potato in pot; corn left_of pot; lemon right_of pot |
| `3step_fruit_in_bowl_easy` | 3 | avocado in bowl; peach in bowl; pear in bowl |
| `3step_fruit_in_bowl_hard` | 3 | avocado in bowl; peach in bowl; pear in bowl |
| `3step_fruit_in_bowl_medium` | 3 | avocado in bowl; peach in bowl; pear in bowl |
| `3step_milk_weigh_then_condiment_easy` | 3 | milk on digital_scale; milk left_of digital_scale; condiment_bottle on digital_scale |
| `3step_milk_weigh_then_condiment_hard` | 3 | milk on digital_scale; milk left_of digital_scale; condiment_bottle on digital_scale |
| `3step_milk_weigh_then_condiment_medium` | 3 | milk on digital_scale; milk left_of digital_scale; condiment_bottle on digital_scale |
| `3step_pantry_around_tupperware_easy` | 3 | canned_food in tupperware; jam left_of tupperware; jar right_of tupperware |
| `3step_pantry_around_tupperware_hard` | 3 | canned_food in tupperware; jam left_of tupperware; jar right_of tupperware |
| `3step_pantry_around_tupperware_medium` | 3 | canned_food in tupperware; jam left_of tupperware; jar right_of tupperware |
| `3step_unpack_groceries` | 3 | can on tray; mustard left_of tray; ketchup right_of tray |
| `4step_weigh_and_store_citrus` | 4 | lemon on digital_scale; lemon in bowl; orange on digital_scale; orange in bowl |

The depth tasks (`can_in_front_of_mug`, `boxed_drink_in_front_of_cup`, `mustard_in_front_of_teapot`,
`ketchup_behind_mug`, `can_behind_cup`, `milk_behind_glass_cup`, easy and medium) use small targets so
that the source and the target both fit along the depth axis of the placement box.

## Task families

| Family | Tasks | Published datasets | Purpose |
|---|---|---|---|
| base | 55 | `base/*` | the main benchmark: 100 scenes per task |
| order | 11 | `order/train`, `order/val` | extra command orders of multi-step tasks, trained (50 train and 10 val scenes); the other orders are held out and evaluated without demonstrations |
| train_added | 2 | `train_added/train`, `train_added/val` | tasks added for the composition tests |
| composition | 16 | `composition/composition` | evaluation only: (object, relation, destination) triples that never appear in training while each element does; 10 scenes each |

### order (trained second orders)

| Task | Source task | Commands |
|---|---|---|
| `2step_lemon_corn_in_pot_easy__order_10` | `2step_lemon_corn_in_pot_easy` | corn in pot; lemon in pot |
| `2step_lemon_corn_in_pot_medium__order_10` | `2step_lemon_corn_in_pot_medium` | corn in pot; lemon in pot |
| `2step_lemon_corn_in_pot_hard__order_10` | `2step_lemon_corn_in_pot_hard` | corn in pot; lemon in pot |
| `3step_apple_place_setting__order_120` | `3step_apple_place_setting` | boxed_drink left_of plate; can right_of plate; apple on plate |
| `3step_fruit_in_bowl_easy__order_201` | `3step_fruit_in_bowl_easy` | pear in bowl; avocado in bowl; peach in bowl |
| `3step_fruit_in_bowl_medium__order_201` | `3step_fruit_in_bowl_medium` | pear in bowl; avocado in bowl; peach in bowl |
| `3step_fruit_in_bowl_hard__order_201` | `3step_fruit_in_bowl_hard` | pear in bowl; avocado in bowl; peach in bowl |
| `3step_pantry_around_tupperware_easy__order_102` | `3step_pantry_around_tupperware_easy` | jam left_of tupperware; canned_food in tupperware; jar right_of tupperware |
| `3step_pantry_around_tupperware_medium__order_102` | `3step_pantry_around_tupperware_medium` | jam left_of tupperware; canned_food in tupperware; jar right_of tupperware |
| `3step_pantry_around_tupperware_hard__order_102` | `3step_pantry_around_tupperware_hard` | jam left_of tupperware; canned_food in tupperware; jar right_of tupperware |
| `3step_unpack_groceries__order_102` | `3step_unpack_groceries` | mustard left_of tray; can on tray; ketchup right_of tray |

### train_added

| Task | Source task | Commands |
|---|---|---|
| `2step_potatoes_left_of_cutting_board_easy` | `2step_potatoes_on_cutting_board_easy` | potato left_of cutting_board; sweet_potato left_of cutting_board |
| `2step_potatoes_left_of_cutting_board_medium` | `2step_potatoes_on_cutting_board_medium` | potato left_of cutting_board; sweet_potato left_of cutting_board |

### composition tests

| Test | Source task | Commands |
|---|---|---|
| `comp_boxed_drink_behind_plate` | `3step_apple_place_setting` | apple on plate; boxed_drink behind plate; can right_of plate |
| `comp_can_in_front_of_plate` | `3step_apple_place_setting` | apple on plate; boxed_drink left_of plate; can in_front_of plate |
| `comp_lemon_left_of_pot` | `3step_cooking_prep` | potato in pot; corn left_of pot; lemon left_of pot |
| `comp_can_left_of_digital_scale` | `2step_can_weigh_and_move_right_easy` | can on digital_scale; can left_of digital_scale |
| `comp_apple_left_of_plate` | `3step_apple_place_setting` | apple left_of plate; boxed_drink left_of plate; can right_of plate |
| `comp_corn_right_of_pot` | `3step_cooking_prep` | potato in pot; corn right_of pot; lemon right_of pot |
| `comp_boxed_drink_right_of_plate` | `3step_apple_place_setting` | apple on plate; boxed_drink right_of plate; can right_of plate |
| `comp_boxed_drink_right_of_jug` | `2step_drink_front_can_right_jug_easy` | boxed_drink in_front_of jug; boxed_drink right_of jug |
| `comp_potato_right_of_cutting_board` | `2step_potatoes_on_cutting_board_easy` | potato right_of cutting_board; sweet_potato on cutting_board |
| `comp_boxed_drink_on_plate` | `3step_apple_place_setting` | apple on plate; boxed_drink on plate; can right_of plate |
| `comp_can_on_plate` | `3step_apple_place_setting` | apple on plate; boxed_drink left_of plate; can on plate |
| `comp_potato_on_plate` | `1step_mango_on_plate_easy` | potato on plate |
| `comp_can_on_cutting_board` | `2step_potatoes_on_cutting_board_easy` | potato on cutting_board; can on cutting_board |
| `comp_can_in_pot` | `2step_lemon_corn_in_pot_easy` | can in pot; corn in pot |
| `comp_apple_in_bowl` | `3step_fruit_in_bowl_easy` | apple in bowl; peach in bowl; pear in bowl |
| `comp_corn_in_bowl` | `3step_fruit_in_bowl_easy` | avocado in bowl; corn in bowl; pear in bowl |
