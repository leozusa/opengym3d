# titere_motion — declarative exercise motion

`titere_motion` describes each exercise as a small, versioned JSON spec
(`titere.motion/1`) instead of per-exercise code. The package holds the schema,
the template resolver, the correction overlay, the canonical skeleton
vocabulary and the anatomical tables (F0), the physical model of the canonical
skeleton with the QA gates every compiled motion must pass (F1a), and the
priority IK solver that compiles a spec into a motion (F1b). The exporters
build on it.

Python 3.12, managed with [uv](https://docs.astral.sh/uv/). Dependencies, all
pinned: `jsonschema` (MIT), `mujoco` 3.9.0 (Apache-2.0), `numpy` and `scipy`
(BSD).

```sh
cd engine
uv sync
uv run pytest                                              # engine tests
uv run python -m titere_motion validate examples/specs/*.json titere_motion/templates/*.json
uv run python -m titere_motion resolve example_deadlift   # resolved spec + provenance + motion keys
uv run python -m titere_motion model --profile female --info    # model identity, mass, CoM height
uv run python -m titere_motion check examples/motions/squat_male.json   # QA gates (exit 2: not qa_green)
uv run python -m titere_motion golden save examples/motions/squat_male.json /tmp/squat.golden.json
uv run python -m titere_motion compile example_pushup --profile female --out /tmp/out     # exit 0: qa_green
uv run python -m titere_motion compile examples/infeasible/specs/fail_lean.json --profile male --out /tmp/out   # exit 4
uv run python -m titere_motion sheet /tmp/out/example_pushup.female.compiled.json --out /tmp/pushup.png   # contact sheet
```

Numeric work is light (one 3 s rep at 30 fps checks in about 0.2 s and
compiles in about 7 s); set `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2` on a
shared machine.

## Layers

```
template (extends chain, pinned name@N)  <  spec  <  overlay (video  <  human edit)
```

| Layer | Where | What it holds |
|---|---|---|
| Template | `titere_motion/templates/<name>@<N>.json` (plus `templates/` of a spec root) | An archetype: contacts, keyposes, phases, default params. May `extends` another template, always pinned (`stance.standing@1`). A published version never changes; a change is a new `@N+1`. |
| Spec | `<root>/specs/<slug>.json` | One exercise. `extends` a template and overrides only what differs. Carries `rev`, `review` and `provenance`. |
| Overlay | `<root>/corrections/<slug>.jsonl` | Corrections as ops: `{op: set\|constraint\|residual, path, value, base_rev, source, author, ts, evidence_sha}`. |
| Resolved | output of `resolve` | The merged spec; every value knows the layer it came from. |

Merge rules: objects merge member by member; arrays (`contacts`, `phases`,
muscle lists) and quantity/target objects (anything with `v`, `min` or `max`)
are replaced whole; identity, `review`, `provenance` and `x_*` blocks come from
the spec only.

Overlay rules:

* Sources rank `template` < `spec` < `video` < human edit (`web_editor`,
  `json`, `agent`, `physio`). Ops apply in (rank, timestamp, line) order, so a
  video fit never overrides a human edit however late it arrives; within a
  rank the latest wins. A physiotherapist's note has human-edit priority.
* `base_rev` must equal the spec's `rev` (optimistic concurrency); anything
  else is an error, so a correction is never silently applied to a spec it was
  not made against.
* `/contacts` and `/balance` change only through `constraint`.
* `residual` writes `/residuals/<dof>` as sparse `[[t, delta_deg], ...]`,
  bounded to ±10° with strictly increasing times: a last resort, visible in
  review. The bound is checked again on the resolved spec, so a residual
  written directly in a spec obeys it too.
* Video ops must carry the sha256 of the capture they came from.
* `validate <slug>.jsonl` applies that file to its spec and runs every check
  a spec gets (resolved schema, ROM, loop closure, residuals, extension
  blocks, review freshness), so a pre-commit or CI hook that validates only
  the changed overlay still catches a correction that breaks them.

## Postures and contacts of bodyweight work

`params.posture` says what the body does; a posture with a `start` in the `postures` table (version 4)
is solved by one general rule (`solver/poses.py`): the table's start with the keypose's joint targets,
put down on the keypose's contacts, then fitted to every solver row at once, then the strict solve.
No spec needs a seed of its own.

| `posture` | For |
|---|---|
| `stance` | one foot or two, anywhere: split stance, lunges, single leg, step-ups, heels raised, a squat to a box; with or without a barbell or dumbbells |
| `kneeling` | both knees, or one knee and the other foot |
| `quadruped` | hands (or forearms) and knees |
| `plank` | straight body on palms or forearms and feet or knees, either end raised |
| `side_plank` | one forearm or palm and the side of the foot or the knee; the side is the one whose arm has the contact |
| `prone` | face down on the floor, a bench or a raised backrest |
| `supine_free` | on the back with trunk and legs free: crunch, sit-up, leg raise, alternating limbs |
| `supine_hang` | face up, hung by the hands from a low bar or from straps with the feet down: inverted rows |
| `side_lying`, `floor_seated`, `rear_support` | on the side; sitting on the floor; hands behind the body (dips, reverse planks) |
| `machine_seated`, `machine_standing` | on a machine (section Machines): the seat, the back pad or the carriage holds the body |

`standing`, `seated`, `supine`, `supine_bench` and `prone_plank` keep their own seeds, unchanged.

A name the table does not know is refused, and so is a posture without the contacts that make it one
(`postures@4` `defining_contacts`: `kneeling` needs a `knee`, `side_plank` an arm and a foot or a knee).

In the postures above a keypose's own target wins over the posture's band for that joint (a stretch that
rounds the back says so): a hard target or a bound lifts the band, a weighted one widens it just to its
value, because the solver may miss it. The bands hold the joints the keypose does not name.
The pelvis stays level and facing forward within `square` (5 deg) as a preference; where it does not, the QA
report lists `posture:<posture>.square.turned` or `.tipped` without blocking.

A contact may say where it goes, and a site may have several contacts as long as they are never active in
the same keypose. A foot that steps is two contacts:

```json
"contacts": [
  {"site": "sole.L", "on": "floor", "lock": "full", "phase": "all", "at": {"lateral": {"v": 0.25, "unit": "hip_width"}}},
  {"site": "sole.R", "on": "floor", "lock": "full", "phase": ["stand"], "at": {"lateral": {"v": 0.55, "unit": "hip_width"}}},
  {"site": "forefoot.R", "on": "floor", "lock": "full", "phase": ["reach", "bottom"],
   "at": {"forward": {"v": -0.36, "unit": "H"}, "lateral": {"v": 0.6, "unit": "hip_width"}}}]
```

`at.forward` is ahead of the world origin, `at.lateral` from the midline toward the site's own side,
`at.turn_out` in deg, from -90 to 90. The placement params (`stance_width`, `toe_out`, `foot_half_width`,
`hand_half_width`, `hands_forward_of_origin`) place whatever contact the limb has, soles or forefeet, palms or
forearms, and `at` wins over them. One that places nothing is reported as not used, which blocks `qa_green`;
one that would place one foot and leave the other to the solver is refused. A place is for a limb on the floor
or a support pad: a hand on a held prop or a fixed bar is where that prop and `params.grip` put it, so `at` there
is refused and a param for hands counts as not used.

A contact has to touch: one listed only for keyposes no phase holds or reaches is an error, and one with no
active frame fails the contact gate (`never_active.<site>`). Between two keyposes that both put a limb down, but by different contacts, the limb
swings: along an arch (`params.step_height`, default 0.04 H), up before over when it climbs. On those
frames the other contacts carry the body, so the keyposes either side of the step are balanced over them:
a step is quasi-static, and the body shifts its weight before the foot leaves (`balance.com_support`).
Where that would cost the keypose its targets (one missed by 15 deg more than with all its contacts), the
contact is not let go at once: it goes on carrying into the phase that leaves it, and before the one that
puts it down, until the centre of mass is over the contacts that stay. A back that curls off the floor rolls
on its round: with the small of the back bent 20 deg or more between the patches of `sacrum` and
`lower_back`, the place between them that touches the floor bears too (`model_geometry` `rolls`).
A foot, a hand or a knee without an active contact keeps clear: the contact gate (`free.<limb>.<side>`) fails
it under the floor or a pad, and within 1 cm of one while it moves along it, 3 frames around its release and
touch-down excepted. A limb that rests on a surface or slides over it on purpose is a contact with lock `none`.
On a narrow support (one foot, the balls of the feet) the solver keeps the centre of mass near its middle
and leans against the centre of pressure of the full inverse dynamics.

Two keyposes that would put an arm on either side of a leg are kept on one side: the second is found by
walking from the first (`solver/sides.py`), for no way between them keeps out of the leg.

A spec whose sides differ (contacts, times, places, targets, or a turned or side-bent spine) is
asymmetric; nothing has to be declared. Give unequal legs `.L`/`.R` targets.

**A barbell over uneven feet** stays level and across the way the body faces, on the back or hanging from the
hands: the two arms move as mirror images unless a target names one of them, and the bar's middle stays on the
middle of the back. `bar_tilt.<bar>` and `bar_turn.<bar>` (balance gate) FAIL it past 3 deg; a target that asks for
a turned trunk (`lumbar_axial_rot`, `thoracic_axial_rot` other than zero) turns the bar with it and `bar_turn` does not
judge it. A
mixed grip works there too: the ordinary lift with one arm turned.

**An arm from in front of the body to behind it** (a row, `shoulder_flex` from 50 to -10) stays in the sagittal
plane, its elevation negative behind the body down to -45 deg (`model_geometry` `sagittal_extension`); how far it
extends is judged by `shoulder_ext`. `arm_path.<side>` (geometry gate) warns when an upper arm goes 8 % farther
than the direct arc between two keyposes. Shoulder flexion does not see how far out to the side the arm is: an arm
given a flexion alone is kept within 42 deg of the sagittal plane and `arm_out.<side>` warns past 45 and fails past
55; `shoulder_abd` or `shoulder_plane` says where it goes instead. A keypose that names `elbow_flex` and nothing of the
shoulder leaves the arm where the keypose before had it: with a free load in the hand, `arm_unasked.<side>` measures how far
the load is from the vertical through the shoulder there, by the same two limits. Name the shoulder in both keyposes of a press.

Every contact site is also an opt-in measure in H: `<site>_height`, `<site>_forward`, `<site>_lateral`
(`"knee_height.R": {"min": 0.025}`), and so are the spine's side bends and rotations
(`lumbar_`, `thoracic_`, `cervical_` with `lat_bend`, `axial_rot`).

**Heels raised.** `forefoot.L`/`.R` is the ball of the foot and the toes, on the toes segment: it stays
flat while the rest of the foot turns about the toe joints. A calf raise keeps `forefoot` in every phase
and lists `sole` only in the keypose with the heels down; on the edge of a step the contact is
`{"site": ["forefoot.L", "forefoot.R"], "on": "prop.step.top", "lock": "full", "phase": "all"}` alone.

**A box and placed benches.** `box` is a solid support with one pad, `top`: `height`, `width`, `length` in m
(0.45, 0.60 and 0.50 by default). Any static prop (box, bench, adjustable bench, mat) may stand off the
origin: `forward` and `lateral` in m, `turn` in deg about the vertical (a bench across the body: 90; a
raised backrest the body leans its chest on: 180). A spec may have several, one mat at most. A field a
prop does not have is refused. In the older lying and sitting postures the lifter goes with a bench moved
`forward`; `lateral` and `turn` are refused there, because those postures lie along the midline.

```json
"props": {"box": {"kind": "box", "height": {"v": 0.3, "unit": "m"}, "length": {"v": 0.4, "unit": "m"}, "forward": {"v": 0.4, "unit": "m"}}},
"contacts": [{"site": "sole.L", "on": "prop.box.top", "lock": "full", "phase": "all", "at": {"forward": {"v": 0.36, "unit": "m"}}}]
```

A seat is `ischia` on `prop.box.top`, a back foot raised `instep` or `forefoot` on it, hands `palm_center`.

**Contact sites** besides the palms, soles, sacrum, upper back, occiput and sitting bones
(`model_geometry@4` `contact_sites`, each with a patch on or just outside its collision proxy):

| Site | Where | For |
|---|---|---|
| `knee` | front of the knee (tibial tuberosity) | kneeling, hands and knees |
| `forearm`, `elbow` | underside of the forearm; point of the elbow | forearm and side planks |
| `chest`, `abdomen`, `pelvis_front`, `thigh_front`, `forehead` | front of the body | prone, chest on a bench |
| `hip_side`, `thigh_side`, `knee_side`, `foot_side`, `upper_arm` | outer side | side plank, side lying |
| `forefoot`, `instep`, `heel_back` | ball and toes; top of the foot; back of the heel | heels raised; feet pointed; lying with straight legs |
| `lower_back`, `thigh_back`, `calf` | back of the body | crunch, floor sitting, legs on a box |
| `head_back` | back of the head, on the skull | lying with a neck that lifts (`occiput` lies lower and lets the skull sink in) |
| `tailbone` | lower edge of the sacrum | the edge the pelvis rolls over between lying and sitting |

Lock `full` holds a patch flat and in place (a forearm, a pelvis on the floor), `position` lets it pivot
on its site (a knee, the edge of a foot) while the site's own side of the body faces the surface within 60
deg, `none` only touches and may slide (thighs and toes of a prone
body). On knees with the toes tucked under use `forefoot`, with the feet pointed `instep` (the top of the foot: the
allow-list lets the foot and the toes 1.5 cm in, so they bend flat with it). Toes tucked under a shin on the
floor are at their 70 deg end; a low pad under the knee (a `box` 5 cm high) takes them off it. A palm that
leaves the floor in the next phase keeps its wrist within the free hand's 70 deg already.

**The trunk on the floor.** Under a trunk that curls, list the patches with lock `none`, each in the
keyposes where it still lies on the floor; the pelvis carries the lock:

```json
"contacts": [
  {"site": ["sole.L", "sole.R"], "on": "floor", "lock": "full", "phase": "all"},
  {"site": "sacrum", "on": "floor", "lock": "full", "phase": "all"},
  {"site": "lower_back", "on": "floor", "lock": "none", "phase": "all"},
  {"site": "upper_back", "on": "floor", "lock": "none", "phase": ["down"]},
  {"site": "head_back", "on": "floor", "lock": "none", "phase": ["down"]}]
```

A sit-up peels off in steps (`example_sit_up`): shoulders, lower back, then the pelvis over `tailbone` onto
`ischia`, with a keypose where both touch. Every step is balanced over the contacts that stay, so with free
feet the legs (long, or a light load held in front) have to outweigh the trunk; to hold the feet down use a
`foot_hold` (section Supports that hold or lean). Turn the trunk with `lumbar_axial_rot` and
`thoracic_axial_rot` (positive to the left), bend it to a side with `lumbar_lat_bend`.

**Static holds and stretches** need no field of their own: one keypose held for 3 to 60 s, entered and left
with `smooth` phases of 1.5 to 4 s (`tempo.py`; no phase is `eccentric_ctl` or `concentric_drive`). The held
keypose is not the one the repetition starts and ends on (a repetition with a 3 s rest is still a repetition),
and any other hold lasts at most 1 s. `compile` reports what breaks the tempo (`tempo` in the QA report and a
line of the summary) without failing the motion. All gates
judge every frame of the hold as any other: contacts that do not drift, balance, joint ranges, and joint
torques against peak strength, which says that the position can be taken, not for how long.

```json
"phases": [{"hold": "knees", "dur": 0.05}, {"to": "plank", "dur": 0.2, "ease": "smooth"},
           {"hold": "plank", "dur": 0.5}, {"to": "knees", "dur": 0.2, "ease": "smooth"}, {"hold": "knees", "dur": 0.05}]
```

Examples: `example_split_squat`, `example_reverse_lunge`, `example_single_leg_deadlift`,
`example_calf_raise`, `example_calf_raise_step`, `example_step_up`,
`example_rear_foot_elevated_split_squat`, `example_box_squat`, `example_incline_pushup`, `example_bench_dip`, `example_kneeling_sit_back`,
`example_half_kneeling_press`, `example_bird_dog`, `example_side_plank_dip`, `example_prone_back_extension`,
`example_chest_supported_row`, `example_crunch`, `example_sit_up`, `example_leg_raise`, `example_dead_bug`,
`example_seated_trunk_rotation`, `example_forearm_plank`, `example_half_kneeling_stretch`,
`example_barbell_reverse_lunge`, `example_guided_split_squat`,
`example_seated_forward_fold`.

## Jumps, swings and steps

A controlled lift is a row of balanced poses. A jump, a push press or a step is not: the body leans on its own
acceleration, leaves the floor, and its centre of mass passes outside the foot it stands on. A spec that says
`params.dynamics` is solved over all its frames at once from the forces that move it (`solver/trajectory.py`) and judged
by them (`gates/dynamic.py`, `gates/flight.py`, `gates/fast_effort.py`; table `dynamics`). Every other spec is solved and
judged as before.

```json
"params": {"posture": "stance", "rep_duration": {"v": 2.6, "unit": "s"}, "dynamics": {"jump_height": {"v": 0.2, "unit": "m"}}},
"contacts": [{"site": ["sole.L", "sole.R"], "on": "floor", "lock": "full", "phase": ["stand", "dip", "absorb"],
              "at": {"lateral": {"v": 0.55, "unit": "hip_width"}}},
             {"site": ["forefoot.L", "forefoot.R"], "on": "floor", "lock": "full", "phase": "all"}],
"phases": [{"hold": "stand", "dur": 0.07}, {"to": "dip", "dur": 0.24}, {"to": "takeoff", "dur": 0.15},
           {"to": "landing", "dur": 0.13, "flight": true}, {"to": "absorb", "dur": 0.13}, {"to": "stand", "dur": 0.28}]
```

| Says | Means |
|---|---|
| `dynamics: true` | moved by forces, always with a foot on the floor: a push press, a swing, a march |
| `"flight": true` on a phase | in the air between its two keyposes; several in a row are one flight, with keyposes that have no contact |
| `dynamics.jump_height` (m, H) | rise of a level flight; gravity makes it a time, T = sqrt(8 h / g), rounded to frames (at 30 fps heights go in steps of about 3 cm), and the other phases share the rest of the rep as their `dur` say. Without it a flight lasts its `dur` |
| `dynamics.advance`, `advance_left` (m, H) | the rep ends that far ahead of where it began, in the same pose: a walk. It begins with a hold of one frame, and the last keypose has the targets of the first |
| `dynamics.heel_off`, `heel_down` (ratio) | share of a push-off the heel still bears (0.6), and of a landing before it does (0.35), for a foot with both contacts `sole` and `forefoot` |

* **Write it as keyposes.** The phases' `ease` says nothing here: the curve through the keyposes is only where the solver
  starts. Give a jump its dip, the last frame on the floor, the first one on it again and the lowest point after it. The
  targets of hips, knees and trunk at take-off and landing matter most: a weighted value each.
* **Feet.** A foot that takes off and lands on its ball has `forefoot` in every keypose on the floor and `sole` only where
  the heel is down. One that lands somewhere else is another contact of the same site with its own `at`. Place the
  soles; the ball or the heel a foot lands on first, and the foot left behind at the start of a walk, get their places
  from them. A walker lands on `heel` (lock `position`), in the keypose of the strike and the next.
* **Say what the back does**: `lumbar_flex` and `thoracic_flex` in every keypose, as the examples do (`{"v": 0, "w": 0.3, "min": -8,
  "max": 10}`). A trunk asked only to be upright can be so over a back at the end of its range, and that is red.
* **Every keypose out of a flight has a foot down**, and two in a row share one; a flight passes through keyposes without
  contacts, and lasts two frames (0.067 s) at least. Anything else is refused, with the phase it is in.
* **A rep is a loop** in speed and force too: start it with a movement (`to`) and it runs on into the next one without a rest.
* **How long a push lasts** is the spec's: the centre of mass leaves at g T / 2, and over a push of d m that takes about
  4 d / (g T) s. Too short a push asks for more force than the joints have, and the report says which.
* **Checks** besides those of every motion (thresholds own, in the table, pending the physiotherapist):

  | Check | Fails |
  |---|---|
  | `pressure_support` (balance, in place of `com_support`) | the centre of pressure the full inverse dynamics asks for is less than 5 mm inside the support |
  | `ground.push`, `ground.peak` (dynamics) | the floor would have to pull; over 4 times the weight (warns over 2.5) |
  | `flight.<k>.push` | the mean push from the lowest place to the take-off is over 2.75 times the weight (warns over 2.25) |
  | `flight.<k>.height` | only warns: the body rises 30 % more or less than the declared `jump_height` |
  | `flight.<k>.parabola`, `.momentum` | the centre of mass is 5 mm off gravity's parabola; the angular momentum changes |
  | `landing.<k>.<side>` | after a fall of 10 cm or more, a knee under 10 deg at the touch, or that bends less than 25 deg more or never reaches 45 |
  | `leg_out.<side>` (geometry) | a thigh 20 deg farther out or in than its keyposes say |
  | `posture.lumbar_flex`, `.thoracic_flex`, `.pelvis` (geometry) | a level of the spine 14 deg (warns over 10), or the pelvis against the ribs 20 (15), beyond what the keyposes ask, zero included |
  | `shake` (geometry) | over 6 % of the joints, over all the frames, turn back from one frame to the next (warns over 3 %): a tremble |
  | `effort.power` | more than 75 W (men) or 65 W (women) per kg of body from all the joints at once |
  | `effort.axes.<dof>` | a torque the capacity table has no study for (hip abduction, shoulder blades, bends and turns of the trunk) over a bound made from the region's strongest known axis |
  | `effort.torque_speed` | only warns: a torque beyond what the joint has left at that speed |

  Speed and acceleration caps are the table's (joints 1100 deg/s and 25 000 deg/s^2, the pelvis 4 m/s, a load 40 m/s^2).
  The joint torques are judged against the same slow or isometric capacity as ever. A rep may begin anywhere, at
  the landing too: what follows the last frame is the first.
* **Solver.** The unknowns are the poses of every frame; a banded Gauss-Newton system (Levenberg-Marquardt) keeps the
  contacts, limits and collisions of each frame, the free fall in the air, the centre of pressure, friction and push
  on the floor, the joint torques under 93 % of their fail line, and the caps; below them, a smooth motion with small
  joint torques near the keyposes. The inverse dynamics and its differences are the dynamics gate's.
* **Not covered.** Hands or knees on the floor (posture `stance` only), any equipment but free weights, benches, boxes and
  mats (refused), landing on a pad of another height than the other foot's, a bar that comes to rest on the shoulders in mid rep (in `example_hang_clean` the hands hold it
  all the way) and a load that is let go. An impact is spread over a frame (1/30 s): the real peak is higher.

Examples: `example_push_press`, `example_thruster`, `example_kettlebell_swing`, `example_hang_clean`, `example_hang_snatch`,
`example_march`; `example_squat_jump`, `example_forward_back_jump`, `example_jumping_jack`, `example_split_jump`,
`example_skater`; `example_walk`, `example_farmers_walk`, `example_walking_lunge`, `example_run_in_place`.

## Units

Anatomical degrees (`deg`); widths in `hip_width` (distance between hip joint
centres) or `shoulder_half` (half the distance between glenohumeral centres);
distances as a fraction of stature `H`; time as phase fractions of one rep
(they must sum to 1) plus `params.rep_duration` in seconds; prop dimensions in
`m`, loads in `kg`.

A quantity may differ per subject profile: `{"v": 40, "unit": "kg", "by_profile":
{"male": 40, "female": 25}}` (`titere_motion/quantities.py`). `v` stays the value of a
profile not listed; the engine resolves the map once per profile before the solver reads
the spec, and every per-profile value gets the checks `v` gets. Reference loads use it
(intermediate-moderate loads per profile; barbells with standard-size plates, radius
0.225 m whatever the load, bumper plates for the light loads).

Tempo: every spec moves at a controlled didactic tempo, an eccentric phase of about 2 s, a
short pause and a concentric phase of about 1-1.5 s (`titere_motion/tempo.py`,
`tempo_problems`; the public example specs use a 4 s rep: 2 s, 0.3 s, 1.3 s, holds of 0.2 s).
The designed-to-fail specs keep the tempo they are built to fail with.

Quantities are checked for sign and unit, because gravity and geometry depend
on them: a `mass` is in `kg` and not negative, and `kg` is for masses only;
a length (a name ending in `width`, `radius`, `length`, `thickness`, `height`,
`depth` or `diameter`) is in `H`, `hip_width`, `shoulder_half` or `m` and
positive, as is any quantity in `hip_width` or `shoulder_half`; prop fields
are in `m` (positive), `kg` or `deg`. Offsets in `H` and angles in `deg` may
be signed.

Keypose targets are a number, a reference to a param or prop field
(`"plate_radius"`), or `{v, w, min, max}` (value, weight in (0, 1], bounds).
A skeleton measure written as a reference must name a quantity `{v, unit}` in
the measure's own unit (`deg` for angles, `H` for heights) and gets the same
limit and technique-window checks as the value written inline.
Target names are the measures in `titere_motion/skeleton.py` (`knee_flex`,
`trunk_incl`, ... optionally `.L`/`.R`) or `prop.<name>.<x|y|z|tilt>`.

## Canonical skeleton

`titere_motion/skeleton.py`: world +Z up, subject facing −Y, subject's left
+X — the same frame and rest pose as `pipeline/motion.py` (a test keeps them
in step). ISB joint conventions (Wu et al. 2002, 2005), Seth et al. 2016
scapulothoracic joint, knee translations coupled to flexion. 51 DOFs: pelvis
6, lumbar/thoracic/cervical 3 each, per side scapulothoracic 4, glenohumeral 3,
elbow 1, pronation 1, wrist 2, hip 3, knee 1, ankle 1, subtalar 1, MTP 1.
Contact sites: `palm_center`, `grip_axis`, `sole`, `heel`, `mt1_head`,
`mt5_head`, `toe_tip` (per side), `sacrum`, `upper_back`, `occiput`, `ischia` (the sitting bones).

The sites an arm rests on, `forearm` and `upper_arm_back` (per side), are in the section Resting arms.

## Tables

`titere_motion/data/tables/<name>@<N>.json`, every value with its source:

* `anatomical_limits` — hard limits; a target more than 2° outside fails.
  Every degree measure is bounded, and a degree target with no bound fails:
  * `limits`: joint ROM per measure, with `conditions` that replace a limit
    where it applies (`palm_support`: a palm flat on the floor or a pad under
    body weight extends the wrist to ~90°, beyond the 70° active norm);
  * `orientation`: sanity ranges for segment orientations in the world
    (`trunk_incl`, `pelvis_tilt`, `shin_incl`, `body_incl`), the geometric
    range for any posture and a narrower one per `params.posture`
    (`standing`); `anatomical_limits@2` adds `forearm_incl` (the forearm's angle from the upward
    vertical in 3-D, 0 to 180: a keypose bounds it to ask for vertical forearms under a load).
    `hip_rot`, `lumbar_lat_bend`, `lumbar_axial_rot`, `subtalar_inv` and `thoracic_flex` (the upper
    back) are measured and judged only when a keypose names them, against the model's end stop;
  * `rules`: knee valgus over 10° fails in the archetypes that load the knees
    through their range (`squat.barbell_back`, `hinge.barbell_floor`) and is
    a warning elsewhere.
  * Two limits of `anatomical_limits@3` are **pending confirmation by the project physiotherapist**
    (`status` in the table):
    * `shoulder_plane`, lower side: none up to 60° of elevation, where an arm drawn straight back is
      extension and `shoulder_ext` judges it (at most 60°); from there the plane at which `shoulder_ext`
      reaches those 60°, back to -45° (45° behind the frontal plane) at 68°. The upper side, 135°, stays.
      With it, `rom.shoulder_load`: a warning when an arm that bears or holds a load is behind the trunk
      by more than 30° while its shoulder blade is raised more than 10°.
    * the knee going outward: `knee_over_foot`, the shank's angle out of the vertical plane through the
      foot's own direction (+ medial), within -20° and 30° while the sole or the forefoot bears weight, at
      any depth. `knee_valgus`, the frontal projection, keeps its upper side and the 10° rule (it is what
      catches a dropped pelvis or an adducted hip) and is undefined when the shin points up; there and in
      a deep knee the 10° rule reads `knee_over_foot`.
* `technique_windows` — corridors per template family and keypose; outside is
  a warning for the physiotherapist, not a failure.
* `couplings` — scapulohumeral rhythm (~2:1), lumbopelvic rhythm in hinges,
  pronation by grip type, neutral wrist under a loaded grip, wrist extension
  for a flat palm bearing weight.

* `equipment` — everything about the props of the section Equipment: dimensions, their entries of the
  collision allow-list and the thresholds only they need (`hang_tolerance_H`,
  `guide_reaction_max_fraction`). A motion without them is built and judged from the other tables alone.
* `dynamics` (`DYNAMIC_TABLES`, in the key of a spec with `params.dynamics` and in no other) — caps and checks of a motion moved by forces (section Jumps, swings and steps). A spec without
  `params.dynamics` never reads it.
* `supports` — what holds the feet down, the decline bench, the straps and the stability ball (section Supports that hold or lean): dimensions, contact
  sites, allow-list entries and thresholds of their own.
* `plate` — a weight plate held in both hands: its dimensions and allow-list entry.
* `machines` — levers, carriages and fixed pads (section Machines): dimensions, contact sites, allow-list entries and
  thresholds of their own. A spec without them never reads it.
* `bar_places` — where a barbell rests on the body (section Bar places and starts) and the two bounds that only
  its postures move. A spec without them never reads it.

Template muscle lists name only the prime movers of the archetype's
concentric joint actions, from functional anatomy; secondary and stabilizer
roles belong to each spec.

## Review and motion keys

`review` is `{status: draft}` for every profile, or per profile
(`review.profiles.male|female`) once it moves on: `draft → qa_green`
(automatic, all gates green) `→ physio_approved` (a physiotherapist signs a
specific `motion_key`). If the spec changes, the key changes and `validate`
reports the sign-off as stale.

```
motion_key = sha256(canonical JSON of {spec, templates, compiler, profile, assets})
```

`spec` is the resolved spec without `review`, `provenance` and `x_*` blocks;
`templates` lists every template in the chain with the sha256 of its content;
`compiler` is `COMPILER_VERSION` (`hashing.py`: the last release that moved an existing motion, which is not always the
package's version) plus the sha256 of every table and the value of every constant of `solver/settings.py`; canonical
JSON is UTF-8, sorted keys, no whitespace, integral floats as integers. So every key changes when that version, a table
or one of those constants does, and also when a table or a constant is added, whether or not the motion it names moves: an
unchanged curve under a new key still needs its sign-off carried over (`golden` compares the curves). A table or a constant
for a new kind of exercise must therefore enter the identity only of the specs that use it, or the release that adds it
changes the key of the whole library; today all of them enter every key.

## Spec roots

`validate` and `resolve` search, in order: `--specs-dir DIR`, else
`$TITERE_SPECS_DIR`, else the `engine/private` git submodule when it is
checked out; then the public `examples/`. A spec root may hold `specs/`,
`templates/`, `corrections/` and `schemas/x_<name>.schema.json` (a schema for
an `x_<name>` extension block, which the engine otherwise treats as opaque).

`engine/private` is a private submodule (`update = none`), so public clones
never try to fetch it and everything here works without it. With access:

```sh
git submodule update --init --checkout engine/private
```

## Examples

* `examples/specs/example_deadlift.json` + `examples/corrections/example_deadlift.jsonl` —
  a conventional deadlift (60 / 35 kg) pulled from the floor, compiling qa_green for both
  profiles: the floor keypose from its own seed (bar at the plate radius over the midfoot, in
  front of the shins, hips clear of their end stop), via poses where the bar passes the shins
  and the knees, and the lowering retracing the rise (section Solver).
* `examples/specs/example_pushup.json` — the `pushup.floor@1` template's values at
  the controlled tempo; compiles qa_green for both profiles.
* Capability examples, each compiling qa_green for both profiles (`tests/test_capabilities.py`):
  `example_bench_press` (flat bench, supine seed, back and sacrum on the pad, the bar from a lockout
  0.02 H toward the feet of the shoulders to the lower sternum along a slight arc: `bar_path` j_curve
  with `top_toward_feet_of_shoulder` and `horizontal_exponent`),
  `example_back_squat` (bar resting on the upper back and held in both hands),
  `example_glute_bridge` (supine floor seed, the sacrum on the floor in the bottom keypose only),
  `example_overhead_press` (standing barbell from the front rack),
  `example_dumbbell_curl` (standing dumbbells, hanging), `example_dumbbell_curl_neutral` and
  `example_dumbbell_curl_pronated` (the same curl with the forearm turned),
  `example_dumbbell_press` (standing dumbbells from the shoulders to overhead),
  `example_lateral_raise` (standing dumbbells raised from hanging to shoulder height),
  `example_mixed_grip_deadlift` (the deadlift with one palm each way, section Grip),
  `example_bent_over_row` (barbell held from straight arms in a hinged posture),
  `example_seated_dumbbell_press` (seated on an adjustable bench with the backrest at 85 deg: sitting
  bones on the seat, upper back on the backrest, feet on the floor; dumbbells from beside the head over
  vertical forearms to over the shoulders, `tests/test_seated.py`), all with per-profile loads.
* Equipment examples, each compiling qa_green for both profiles (`tests/test_equipment_*.py`, section Equipment):
  `example_ez_bar_curl`; `example_goblet_squat`, `example_kettlebell_one_arm_press`,
  `example_kettlebell_suitcase_deadlift`; `example_dead_hang`, `example_pull_up`,
  `example_hanging_leg_raise`, `example_dip`; `example_cable_pushdown`, `example_cable_one_arm_curl`,
  `example_cable_row`, `example_rope_pushdown`, `example_seated_cable_row` (a short bench, no backrest),
  `example_seated_cable_press` (the pull from behind held by a backrest); `example_band_curl`, `example_band_lateral_raise`,
  `example_band_one_arm_row`, `example_band_chest_press`; `example_guided_squat`.
* Bar places and starts, each compiling qa_green for both profiles with its form measured (`tests/test_bar_places.py`,
  section Bar places and starts): `example_front_squat`, `example_front_squat_no_hands`, `example_low_bar_squat`,
  `example_zercher_squat`, `example_barbell_glute_bridge`, `example_barbell_hip_thrust`, `example_hack_squat`;
  `example_seated_barbell_press`, `example_seated_good_morning`, `example_reverse_grip_incline_press`,
  `example_drag_curl`, `example_sumo_deadlift`, `example_overhead_squat`; `example_behind_neck_press`,
  `example_front_to_back_press`.
* A weight plate in both hands (`tests/test_plate.py`): `example_plate_front_raise`.
* Two hands on one dumbbell (`tests/test_two_hand_dumbbell.py`): `example_dumbbell_goblet_squat`,
  `example_dumbbell_overhead_extension`, `example_dumbbell_pullover_both_hands`. Resting arms
  (`tests/test_arm_supports.py`): `example_preacher_curl`, `example_standing_preacher_curl` (one arm),
  `example_concentration_curl`, `example_wrist_curl`, `example_reverse_wrist_curl`, `example_wrist_curl_on_pad`, `example_ez_preacher_curl`.
* `examples/invalid/*.json` — each fails for exactly one reason, listed in
  `examples/invalid_expected.json` (the tests assert the message).
* `examples/infeasible/specs/*.json` — valid specs designed to fail in the solver
  or the gates, with the INFEASIBLE item each must report in
  `examples/infeasible/expected.json` (section Compile).

## Physical model (F1)

`titere_motion.model.build_model(profile, props)` generates a MuJoCo model
(MJCF text, `mujoco==3.9.0`) of the canonical skeleton for a subject profile:

* **Profiles** `male` and `female`: stature and body mass are parameters
  (defaults 1.79 m / 80 kg and 1.68 m / 63 kg, `anthropometry@2`: athletic reference
  profiles; statures of the youngest groups of Harbo et al. 2012, whose strength data the
  torque gate uses, unchanged; `anthropometry@1` keeps that population's 74 and 59 kg). Segment lengths, mass
  fractions, centres of mass and radii of gyration are de Leva (1996) Table 4,
  per sex (`data/tables/anthropometry@1.json`); the trunk is pelvis (omphalion
  to mid-hip), lumbar (xiphion to omphalion), thorax (cervicale to xiphion) and
  head (vertex to cervicale). One exception: de Leva's female rows put the knee
  too high (thigh 0.84 x shank, against 0.96 for the male rows), so the female
  hip-to-ankle length is kept and split at the knee with the thigh-to-shank
  ratio of the MPFB2 default female skeleton (0.979; `geometry.thigh_to_shank`).
  Widths, foot and hand geometry are own estimates marked as such; F2
  calibrates them against the MPFB2 meshes.
* **Joints**: a free root at the mid-hip plus one hinge per skeleton DOF (45),
  on anatomical axes so each DOF moves in its positive anatomical direction; the
  right side mirrors the left. The glenohumeral joint is the ISB Y-X-Y sequence:
  the plane-of-elevation and axial angles both turn the arm about its long axis,
  so the clinical humeral rotation is `plane + axial` (an arm elevated in plane p
  without twist has axial = -p). The scapula is a clavicle lever (protraction and
  elevation at the sternoclavicular joint, upward rotation and winging at the
  acromioclavicular joint), an approximation of the Seth et al. 2016 ellipsoid.
  Knee translations are not modelled yet.
* **End stops**: every hinge is limited to the table range
  (`model_geometry.joint_ranges`, copied from `anatomical_limits` where a DOF is a
  measure). Inverse dynamics runs with constraints off, so a frame past a stop
  fails the dynamics gate, and a DOF on its stop hands the torque pushing into
  the stop to the stop instead of to the muscles (the S0 spike's lesson).
* **Sites** (section 5.1): `palm_center`, `grip_axis` (z axis across the palm),
  `sole`, `heel`, `mt1_head`, `mt5_head`, `toe_tip`, `midfoot` per side, plus the
  sole patch points `heel_med` and `heel_lat`, and `sacrum`, `upper_back`,
  `occiput`, `ischia` (between the ischial tuberosities, 0.045 H below and 0.01 H behind the mid-hip at
  rest; its patch is the two tuberosities, 0.033 H either side, so a seated pelvis may rock on them:
  `model_geometry@3`). A support contact carries load on a patch of points: the sole on
  heel medial/lateral and both metatarsal heads, the palm on four corners. Only
  the points within the contact height band of their surface, and over the pad's
  rectangle for a bench, bear load (balance hull, contact forces).
* **Collision proxies**: capsules per segment (one sphere for the skull) with
  radii in fractions of stature, listed in `model_geometry.proxies`.
* **Props** (mocap bodies): `barbell` (20 kg, 2.2 m, shaft radius 1.4 cm, grip
  between the inner collars at +-0.655 m, plates of radius 0.225 m sized from the
  declared total mass), `dumbbell`, flat `bench` (pad top at the body origin,
  31 x 122 cm; a contact on it must lie over that rectangle, not just its plane),
  exercise `mat` (a static pad like the bench with its top at the body origin;
  `thickness_m`, `length_m`, `width_m` from the spec's prop), an `adjustable_bench` with its backrest
  raised (`model_geometry@3`, own estimates of a common commercial bench: a seat 30 x 30 cm with its top
  at the body origin, 0.45 m high, and a backrest 26 x 80 cm whose front surface starts at the seat's
  rear edge level with the seat top and rises toward +Y at `back_angle` from the horizontal, 85 deg by
  default, (0, 90]; both pads 6 cm thick; the spec may set `seat_height`, `seat_length`, `seat_width`,
  `back_length`, `back_width` in m and `back_angle` in deg) and the floor plane. Every static pad is a
  finite rectangle in its own frame (`model/pads.py`: a flat bench's `pad`, a mat's `surface`, the
  adjustable bench's `seat` and `back`); a support contact names its pad (`prop.bench.back`) and the
  gates, the dynamics and the solver measure heights along that pad's normal and the overhang in its
  plane. A barbell takes `plate_radius` and a dumbbell `head_radius` and `head_width` (each head's width
  along the handle; else from the mass at cast-iron density) from the spec; any other field of a held
  prop is refused (the model would drop it silently). The rest of the props are in the section Equipment.

The MJCF is a pure function of (profile, props, table versions): same inputs,
same bytes; `model.key` is its sha256.

## Equipment

Props of `model/equipment.py` (dimensions and thresholds in the table `equipment`; the spec fields are read
in `solver/equipment_props.py`). Lengths are in m unless a field also takes `H`. Which hands hold a prop
follows from the contacts: name one palm for a one-hand hold. A field the attachment or the layout does not use
(`length` or `grip_angle` on anything but a bar, `spacing` on a single bar, `params.grip.half_width` on parallel
bars) and a missing one the prop needs (a cable's `load` and `anchor`, a band's `rest_length`, `stiffness` and
`anchor`, a kettlebell's `mass`) are refused, by `validate` too.

| Prop | Fields | Contacts |
|---|---|---|
| `barbell`, another bar | `bar_mass` (kg, without plates; `mass` stays the total), `length`, `sleeve_length`; `grip_angle` (deg, 0 to 90: the hands' sections turned toward a neutral grip, an EZ bar; needs `params.grip.half_width` and `grip.type`) | as any barbell |
| `barbell`, guided (Smith machine) | `rail {forward, tilt}`: where the rail meets the floor, toward the front of the world origin (signed, `H` or m), and its lean from the vertical (deg, + the top forward) | as any barbell; leave out `bar_path` over the midfoot |
| `kettlebell` | `mass`; `hold`: `hang` (default), `goblet` (by the horns, both hands) or `rack` (one hand, the ball on the back of the forearm); `ball_radius`, `window` | `prop.<name>.handle` or `.horns`; lock `full` turns it with the hand, lock `position` lets it hang plumb |
| `dumbbell`, both hands | `mass`, `head_radius`, `head_width`; `hold`: `end` (both palms under its upper head, the dumbbell under them) or `goblet` (its upper head cupped in front of the chest); without it a dumbbell is held in one palm | both palms on `prop.<name>.head`; with `end`, lock `position` lets it hang plumb (overhead, pullover) and lock `full` turns it with the hands |
| `plate` | `mass`; `radius` (from the mass by default: 10 kg, 0.29 m across), `width`: a weight plate held upright by its rim, the palms on either side facing each other (`params.grip.type` `neutral`; the plate sets how far apart they are) | both palms on `prop.<name>.rim`, lock `full` (the hands turn on the rim no more than the contact slip) |
| `fixed_bar` | `layout`: `single` (across the body) or `parallel` (one bar per hand, along it); `height`, `length`, `radius`, `spacing` | palms on `prop.<name>.bar`, posture `hanging` or `arm_support`, feet without a contact |
| `cable` | `load` (kg: the constant tension over g); `anchor {height, forward, left}`: the pulley, from the world origin (`forward` and `left` signed, `H` or m); `attachment`: `bar` (default with both hands), `handle` (one hand) or `rope` (both); `mass`, `length` and `grip_angle` of the attachment | `prop.<name>.shaft`, `.handle` or `.rope` |
| `band` | `rest_length`, `stiffness` (`N/m`); `anchor`: as a cable's, or `feet`; `attachment`: `loop` (default, the band in the hand), `handle` or `bar` | `prop.<name>.grip`, `.handle` or `.shaft` |

```json
"props": {"cable": {"kind": "cable", "attachment": "handle", "load": {"v": 9, "unit": "kg"},
                    "anchor": {"height": {"v": 0.12, "unit": "m"}, "forward": {"v": 0.6, "unit": "m"}}}},
"contacts": [{"site": "palm_center.L", "on": "prop.cable.handle", "lock": "full", "phase": "all"}]
```

* **Pull.** A cable pulls its attachment with the same force at any length; a band with
  `stiffness x (length - rest_length)` and never pushes. The hands supply the rest of what the attachment
  needs, so the pull reaches every joint torque. A rope's strands pull each hand only along themselves. A
  loop held in both hands, or any band from both hands to both feet, runs as two strands, one per hand,
  each of the declared rest length and stiffness. A band with anchor `feet` is held down by the foot of each
  hand's side, so that foot needs its `sole` or its `forefoot` on the floor from start to end: a spec whose foot
  steps is refused, and `band_foot.<band>.<side>` (contact gate) FAILs a frame without it. A band pulls only while it is longer than its rest length:
  `pull.<band>.tension` (dynamics gate) FAILs a line that is slack on every frame and warns on the frames
  where one is slack.
* **Balance.** An outside pull shifts the point where the floor must push: with one, `com_support` and
  `com_midfoot` judge the static centre of pressure (`equipment.balance_point`) instead of the point under
  the centre of mass; without one they are the same point. Its moments are taken where the supports answer the
  pull (`physics.contacts.support_level`): at the floor for a standing body, at the seat's or the bench's height
  for one it carries, with a backrest pushing the back forward; it agrees with the pressure point of the full
  inverse dynamics. A band under the feet is inside the system and
  shifts nothing. A guided bar's rail holds the lifter fore and aft, and the balance may count on at most
  0.2 of the weight on the feet (of the weight on a bench, times the bar's height over it); the dynamics gate holds the actual reaction to the same fraction of the
  vertical force under them, frame by frame (`guide.<bar>.force`, its value in the report).
* **Hanging.** A static bar pushes the closed hand out from its own axis (four points per hand, friction
  included), so it passes a moment about itself only by friction. From one bar there is no support polygon:
  `com_hang` keeps the centre of mass within 0.03 H of the bar, and the pelvis residuals of the dynamics gate
  are the strict judge. `hang_clearance` (contact gate) FAILs a body carried by its hands alone that comes within
  the contact band of the floor (1.5 cm): a bar too low. Transitions on the hands alone follow one fitted path (`equipment_seeds.CarryPath`).
* **Rail.** The rail pushes the bar only across itself; `guide.<bar>` (contact gate) keeps the whole bar on it: its
  middle and both ends on the plane of the rails, one end level with the other, and the middle where the machine
  has it from side to side, within 5 mm.
* **Lines.** `line.<prop>` (collision gate) keeps cables, bands and strands off the body, 1 cm at most, the
  hands that hold them and the feet that stand on a band aside, and out of the groin, where the proxies leave a
  gap between the thighs (a pulley inside the body cannot pass). They are straight: they do not wrap around it.
* **Not covered.** A mixed grip on a fixed bar (the path of a body carried by its hands is fitted for two
  mirrored arms) and a band stretched between the two hands without an anchor
  are refused. The fitted path of a hands-only transition covers symmetric motions; swings and kips are not
  modelled.

* **Two hands on one dumbbell.** The hold sets how far apart the hands are (no `params.grip.half_width`). Under a head
  the palms face it within 50 deg (`palms_face.<dumbbell>`, contact gate) with the wrists bent back, so the neutral
  wrist of a closed grip does not apply there. Both palms on a dumbbell without a `hold`, or a hold with one palm, is refused. Its contacts are on
  `prop.<name>.head`, both with the same lock. It never touches the forearms, nor any dumbbell the head (collision gate).

## Resting arms

Arms that rest on something while they lift (`model/arm_supports.py`, `solver/arm_rest_*.py`, `physics/arm_rest.py`,
`gates/arm_rest.py`; sizes and limits in the table `arm_supports`, own estimates). Templates: `curl.preacher@1`,
`curl.concentration@1`, `curl.wrist@1` (palms up) and `curl.wrist_reverse@1` (palms down).

| What | Declared as |
|---|---|
| Preacher bench | prop `preacher_bench`: `arm_height` (top edge of the arm pad over the floor), `arm_forward` (that edge ahead of the origin), `arm_angle` (deg from the horizontal, 0 to 90), `arm_length`, `arm_width`; `seat_height`, `seat_length`, `seat_width` only with a contact on `prop.<name>.seat`: without one it has no seat and the lifter stands. The pad's height is set to the lifter unless `arm_height` says otherwise |
| Upper arms on it | `upper_arm_back.L/.R` on `prop.<name>.arms` |
| Forearms on a level pad | `forearm.L/.R` on `prop.<name>.arms` with `arm_angle` 0. On a bench's pad, a box or a mat they rest too when that side's hand holds a load (a wrist curl kneeling behind a bench, `posture: kneeling`); otherwise they bear the body's weight, as in a plank |
| Arm or hand on the lifter's own thigh | `forearm` or `palm_center` on top of it, or `upper_arm_back` against its inner face, on `body.thigh.L/.R` |
| The wrist moves the load | `params.moving_joint: wrist`, and `wrist_flex`, `wrist_ext` or `wrist_ulnar_dev` in the keyposes, without a weight |

```json
"contacts": [{"site": "upper_arm_back.L", "on": "body.thigh.L", "lock": "full", "phase": "all"},
             {"site": "palm_center.R", "on": "body.thigh.R", "lock": "position", "phase": "all"}]
```

* **What the support carries.** Neither the feet nor the seat settle it, and an arm on the thigh pushes both with a pair
  of forces inside the body: an arm at rest lets its support take what spares its shoulder (and, under the forearm, its
  elbow), pushing it sideways as little as friction allows. A force on the upper arm leaves the elbow's torque as
  it is. The balance counts an arm pad as an outside force, not as ground to stand on. The torques of a resting arm are so a
  lower bound of what its muscles do: the dynamics gate marks them (`lower_bound`, `lower_bound_torques`).
* **A hand on the thigh holds its own arm up, not the trunk.** Its support spares the arm's joints and nothing else, so the back
  is not relieved as it is when a lifter props the trunk on the arm: its torque is the one of a trunk held by itself.
* **Checks.** `support.<site>` for a pad, as for any other; `rest.<site>@body.thigh.<side>` for the body: the site on the thigh,
  between the hip and the knee, without slipping; a hand, and a forearm at both its ends, on its upper side (within 50 deg of
  the vertical); an upper arm against its inner face (the surface there within 40 deg of facing the other hip). The arm
  that rests enters that thigh by 1 cm at most.
- Known limit: a kneeling body with its forearms at rest on a bench in front has no start of its own, and the fit may leave
  them under it (red). Seat the body, or say where the hips and knees go and how far apart the loads are.
* **Leaning to an arm on the thigh.** The trunk comes forward from the hips (`curl.concentration@1`: pelvis tilted at least
  22 deg), it does not fold to that side: the side bends are bounded in the template, and a spec of its own that names
  no side bend or turn of the spine keeps them small.
* **One bar in both hands.** With the arms fixed the hands keep their width only if the elbows hinge across the body: they are
  laid down so, and the bar, straight or with grips of its own (`grip_angle`), may slant across the palms by up to 18 deg. Hands
  about a shoulder width apart or wider (`half_width` 0.95 `shoulder_half`, `example_ez_preacher_curl`) curl all the way; closer
  together the curl may stop short of its target, which is then listed as missed.
* **`moving_joint`** replaces the neutral wrist of a loaded grip for the measures the keyposes name, of both hands or,
  with a side (`wrist_flex.L`), of that one. The compiled motion carries them (`wrist_moves`). Any other joint, a wrist no
  keypose moves, or a weighted wrist target (it could be traded away and the wrist left still) is refused.
* **Not covered.** Bars that roll to the fingertips, an arm blaster, and the chest braced against the pad: standing, a load in both hands may leave the feet
  without balance and not compile; one arm at a time does (`example_standing_preacher_curl`).

## Supports that hold or lean

Supports that are not a flat pad under the body (`model/supports.py`, `physics/supports.py`, `gates/supports.py`,
`solver/support_*.py`; sizes, contact sites and thresholds in the table `supports`, own estimates). A spec without them
is built and judged as before.

| What | Declared as |
|---|---|
| Feet held down | prop `foot_hold` (`radius`, `length`): a padded roller fixed to the ground, or a partner's hands. Contacts on `prop.<name>.roller`: `instep.L/.R` (feet flat under it), `shin`, `shank_back` or `heel_back` (face down, or kneeling) |
| Decline bench | prop `decline_bench` (`angle`: how far the head end drops, up to 45 deg; `pad_height` of its middle, `pad_length`, `pad_width`, `roller_radius`). The back on `prop.<name>.pad` as on any bench, `knee_back.L/.R` over `prop.<name>.knees`, `shin` or `instep` under `prop.<name>.feet` (required: nothing else holds the lifter on it). It takes the place of the flat bench in `posture: supine_bench` (and in `press.bench@1`), with a barbell, dumbbells, a cable or a guided bar; a sit-up on it is `supine_free` |
| Straps | prop `straps` (`height` and `forward` of where they are tied, `spacing` between the two, `length`): suspension straps, or a towel over a bar with the spacing of its ends. Contacts `palm_center.L/.R` on `prop.<name>.handles`, or a foot, `instep` or `heel_back`, on `prop.<name>.loops`; one strap a side |
| Stability ball | prop `ball` (`diameter`, 0.45 to 0.85 m; `forward` and `lateral`, where it stands). Any contact site on `prop.<name>.shell`, where `at` places it over the ball's middle |

```json
"props": {"anchor": {"kind": "foot_hold"}},
"contacts": [{"site": ["sole.L", "sole.R"], "on": "floor", "lock": "full", "phase": "all"},
             {"site": ["instep.L", "instep.R"], "on": "prop.anchor.roller", "lock": "position", "phase": "all"}]
```
```json
"props": {"bench": {"kind": "decline_bench", "angle": {"v": 20, "unit": "deg"}}},
"contacts": [{"site": ["upper_back", "sacrum"], "on": "prop.bench.pad", "lock": "full", "phase": "all"},
             {"site": ["knee_back.L", "knee_back.R"], "on": "prop.bench.knees", "lock": "position", "phase": "all"},
             {"site": ["shin.L", "shin.R"], "on": "prop.bench.feet", "lock": "position", "phase": "all"}]
```
```json
"props": {"straps": {"kind": "straps", "height": {"v": 2.3, "unit": "m"}, "length": {"v": 1.25, "unit": "m"}}},
"contacts": [{"site": ["palm_center.L", "palm_center.R"], "on": "prop.straps.handles", "lock": "position", "phase": "all"},
             {"site": ["heel_back.L", "heel_back.R"], "on": "floor", "lock": "position", "phase": "all"}]
```
```json
"props": {"ball": {"kind": "ball", "diameter": {"v": 0.65, "unit": "m"}}},
"contacts": [{"site": "upper_back", "on": "prop.ball.shell", "lock": "position", "phase": "all"},
             {"site": ["sole.L", "sole.R"], "on": "floor", "lock": "full", "phase": "all"}]
```

* **Set to the lifter.** A spec does not say where a roller is: the first keypose that uses it puts the legs where its
  targets say (`hip_flex`, `knee_flex`) and the roller is laid against them. The compiled motion's `props` carry the place.
  One roller lies across both legs, so both take the same contact. Its lock is `position` (the limb stays and may turn) or
  `none` (it may slide). What holds the legs down does so for the whole rep; the thighs may come off the knee roller.
  In a sit-up on a decline bench lock the shins alone: with the thighs locked on their roller too the legs are one rigid
  piece and the pelvis has no way to turn; lock `none` on the thighs and on the pelvis's contacts.
  With dumbbells or a cable on it bound `shoulder_flex` and `shoulder_plane` where the arms are up, as
  `example_decline_dumbbell_fly` does: a weighted flexion alone may leave the arms at the sides (`arm_out` then FAILs).
  The back holds on that pad with a friction of 0.5 (own; 0.8 under a sole). **Keep `angle` at 25 deg or less:** what stops a real
  lifter on a steeper bench is the calves hooked over the knee roller, and that contact is not modelled, so past some 26 deg a
  lying press FAILs `com_support` with its rollers and all. The slope decides, not the prop: a back or a chest on a `pad` or a
  carriage's pad that drops 5 deg or more toward the head bears with the same friction, is judged by the same balance and needs
  a contact that holds a leg (`validate` refuses it without one, and `legs_held`, contact gate, FAILs). The roller and its post are drawn; the post (a `rail` line) is not a solid.
* **It pushes, it does not pull.** A roller is a support like any other whose surface faces down: its force is on the
  skin, straight out of its axis or within its friction, and it is found with the other support forces
  by the same inverse dynamics. It costs more than a support that carries weight, so the force reported is the least that holds
  the body. `hold.<prop>.<part>.<side>` (dynamics gate) FAILs one leg pressed, square to the roller, with more
  than 0.6 of the body's weight. A `foot_hold` is not under what it holds (`over.<site>@<prop>.<part>`, contact gate): laid against the
  front of the shins of a body lying face down it is, and FAILs. Behind the heels of flat feet (`heel_back`), which pull back
  against it, it is level with them and holds by friction alone; give it a `radius` of 3 cm there, since the default one,
  4.5 cm, would be 2 cm in the floor (`collision.fixed`).
* **Balance.** With the feet held the ground reaction may act far outside the ground the body touches, so `com_support`
  judges another set than the supports' polygon: the places the centre of mass may stand over with the body held
  still by contact forces inside their friction pyramids and that cap (Bretl & Lall 2008, IEEE Transactions on Robotics 24(4),
  794-807). On flat ground it is the polygon; the margin is the same 2 cm. Take the roller away from an example and the same
  frames fail `com_support` and the residuals. The gate has that set exact on the sides near the centre of mass.
* **Solved twice when red.** The solver looks for that set in eight directions, which can lose a corner and up to 3 cm of room,
  and puts the lowest point of a limb on a ball or a roller, which can hop between two. A motion that comes out red where
  either mattered is solved again with the exact sides and with the point that touched kept until another comes down, and that
  second motion is the one written if it is green. A green one is never solved again, so nothing that was green moves.
  A spec with none of these supports, no machine and no plate is solved as before them; what was brought with them and could
  act on it too (hands that do not turn on a kettlebell both hold, a hanging body stopped short of its keypose) waits for
  that second time.
* **Hung with the feet down** (`posture: supine_hang`): a straight body, face up, under a fixed bar or leaning back from straps,
  on its heels, soles, forefeet or calves, on the floor or on a `box`. An inverted row needs no more than that posture, the
  bar or the straps and the two keyposes. Where the arms hang, say `shoulder_plane` 90 when the straps are tied close
  together, or the hands spread them apart. Tied wider, lower and shorter, the same straps are a towel over a bar.
* **A strap pulls and no more.** Its end is at its length from where it is tied (`strap.<site>@<prop>.<part>`, contact gate, 5 mm),
  it swings with the hand, and its force goes along it toward that point, with no friction to lend: shorter than its length
  it is slack and FAILs, and tied where it would have to push it does not count in `com_support`. A hand's grip hangs
  across it within 30 deg, and its line stays off the body and off every other prop (`line.<prop>`, collision gate). Without a `length` the first
  keypose sets it. The scene bundle draws each strap as a `rope` line.
* **A ball is not a bench.** What the ball gives the body it has to pass on to the floor over a patch of 4 cm under its middle,
  so it is kept in equilibrium as a body of its own beside the lifter, in the inverse dynamics and in `com_support`:
  alone on top of it there are 3 cm each way to be over, and its side holds nobody. The feet are what steadies a body on it. A patch is flat and a ball is not, so on a round surface the
  contact's own site bears too. On these supports `steady.lumbar_flex` and `steady.thoracic_flex` (geometry gate) warn of a
  spine that bends 6 deg more than the targets ask: a bridge that goes up with the small of the back.
  **Simplification:** the ball stands still, the body rolls over it, and it gives 2 cm where it is pressed, the same everywhere
  (it does not widen or flatten). Exercises in which the ball itself travels, a hamstring curl or a rollout, are not
  covered.
* **Not covered.** One foot held alone, a roller that gives, a strap let go or caught during the rep. The tempo of a lean on
  the knees is limited by the knee flexors: past some 20 to 25 deg from the vertical their torque passes the reference population.

Examples: `example_anchored_sit_up`, `example_kneeling_nordic_lean`, `example_bench_back_extension`;
`example_decline_bench_press`, `example_decline_dumbbell_fly`, `example_decline_guided_press`, `example_decline_sit_up`;
`example_inverted_row`, `example_inverted_row_heels_raised`, `example_suspended_row`, `example_suspended_pushup`,
`example_suspended_split_squat`; `example_ball_seated_lateral_raise`, `example_ball_dumbbell_press`, `example_ball_crunch`,
`example_ball_back_extension`, `example_ball_feet_raised_pushup`, `example_ball_hands_raised_pushup` (`tests/test_supports.py`,
`test_decline_bench.py`, `test_straps.py`, `test_ball.py`).

## Machines

A machine's moving part has one degree of freedom (`model/machines.py`, table `machines`; the spec fields are read in
`solver/machine_props.py`). Two kinds cover them: a **lever** turns about a fixed axis, a **carriage** slides on a
straight rail. A fixed **pad** is the plate under the feet or the pad under the chest or the upper arms; seats and
backrests are the `adjustable_bench`, `bench` and `box` of any spec.

```json
"props": {"arm": {"kind": "lever", "turns": "sagittal", "joint": "knee", "load": {"v": 40, "unit": "kg"}}},
"contacts": [{"site": ["shin.L", "shin.R"], "on": "prop.arm.roller", "lock": "none", "phase": "all"}]
```
```json
"props": {"sled": {"kind": "carriage", "rail": {"tilt": {"v": 45, "unit": "deg"}}, "mass": {"v": 40, "unit": "kg"},
                   "plates_mass": {"v": 80, "unit": "kg"}, "pads": {"platform": {"to_rail": {"v": 115, "unit": "deg"}}}}},
"contacts": [{"site": ["sole.L", "sole.R"], "on": "prop.sled.platform", "lock": "full", "phase": "all"}]
```

| Kind | Fields |
|---|---|
| `lever` | `turns`: `sagittal`, `frontal` or `horizontal`, the plane of its arm. `axis`: the two of `{height, forward, lateral}` its plane needs (`H` or m from the world origin, `lateral` toward the lever's own side), or `joint`: `knee`, `hip`, `ankle`, `shoulder`, `elbow`, `lumbar`, the joint the axis is set level with (one between what the lever touches and the trunk); both: the axis is where `axis` says and the joint is judged against it. `arm` (`H` or m). `load` (kg, a stack, the same at the end of the arm at any angle; with a lever per side it is each side's own) or `plates_mass` (kg hung `plates_arm` from the axis, `plates_angle` round from the arm: the torque changes with the angle). On a handle: `handle`, how it lies at the start (`across`, `upright`, `lengthwise`), and with a stack `drives`, the way it pulls it (`forward`, `back`, `up`, `down`, `out`, `in`). On a roller: `radius` |
| `carriage` | `rail {tilt, height, forward}`: deg from the horizontal, rising toward the front (over 90, toward the back) and, optional, a point of its first pad. `mass` (its own) and `plates_mass`, or `load` (a stack) with `drives`. `pads {name: {to_rail, width, length}}`: `platform`, `shoulders` and `back` have defaults (90 deg across the rail and facing down it, 0 along it and facing the front) |
| `pad` | `height` of its middle, `tilt` (its front edge raised: 0 faces up, 90 back toward the lifter, 180 down, to hold the thighs), `width`, `length`, `forward`, `lateral`; contacts on `prop.<name>.top` |
| `fixed_bar` | beside a machine also `forward` and `tilt`: the handles of its seat (layout `parallel`), which hold either way |

* **Set to the lifter.** What the spec leaves out (the axis of a `joint`, the `arm`, where a pad lies) the first keypose
  decides, as a lifter sets a machine before the first repetition (again until the pose stays; after four times it is
  INFEASIBLE, `contact:machine@prop.<name>:set`, and there is no motion); the compiled motion's `props` carry the numbers.
* **Contacts.** A palm on `prop.<lever>.handle` (lock `full`; it may turn in the hand and lie up to 20 deg oblique); any
  other site on `prop.<lever>.roller` (lock `none`); soles, forefeet, back or shoulders on `prop.<carriage>.<pad>`. They
  last the whole rep. One lever takes both limbs (`sagittal` only) or there is one prop per side. Sites only machines
  need: `thigh_inner`, `thigh_outer`, `arm_outer`, `arm_back`, `shoulder_top` (own estimates on
  the default proxies, not calibrated against the meshes); `shin` and `shank_back` are the ones of table `supports`.
* **Coordinate.** The solver adds no variable: the angle or the travel follows from the contacts, and what is left of each
  contact is a P0 row (`solver/machine_rows.py`). A keypose of a leg press or a hack squat starts from the pose
  before it slid along its rail.
* **One hard target per limb.** A limb on a lever has one way to move: make the joint that drives it hard (the elbow
  of a row, the shoulder of a pulldown) and weigh the rest. Two hard ones ask for two different paths, and the limb twists between the keyposes.
  A row whose elbow ends well behind the trunk (the upper arm passing the vertical outside the body) is not solved yet.
* **Forces** (`physics/machines.py`). The contact forces on the body satisfy `sum f . g = Q - I u''`, `g` the way each
  point moves with the part, `Q` the load, next to the six equations of the free root: one equation per machine, no load
  counted twice, and the axis or the rail answers for the rest. A pad pushes in a friction pyramid (0.8); a roller turns on
  its axle, so it pushes straight from it and no other way; a hand on a handle pulls or pushes along the way the handle
  moves, with no moment: nobody leans on the arm of a machine. A support with lock `none` bears without friction. The stack's and the plates'
  inertia count; the beam's weight (a counterbalanced arm) and the friction of axle and rail do not.
* **Postures.** `machine_seated` (sitting or reclining) and `machine_standing` (on the feet with the back or the shoulders
  on a carriage, or on the knees on it) do not balance over the feet; `prone`, `supine_free`, `stance` and the others that start from a fit work too.
* **Gates.** `track.<prop>` (the part on its axis or rail, 5 mm), `joint_axis.<prop>` (the joint within 3 cm of the axis, every
  frame), `roller.<site>` (touching, within 3 cm of where on the limb it started and 4 cm along the roller, facing it and not
  turned more than 20 deg toward its end), `pad.<site>` (as a support, on the moving pad), `grip.<site>`;
  `machine.<prop>.force` (the contacts give the load what it needs, and never against it: a slack cable);
  `machine.hands` (no hand holds the seat's handles with more than half the body's weight); `still`, in place of
  `com_support`: held still, the supports and the machine hold the body also with its centre of mass 2 cm to each side;
  `steady.<measure>` warns of a spine or a trunk that moves 6 deg more than the targets ask; `prop_acceleration` looks at the
  end of a lever's arm. `collision.prop.<prop>` covers the beams too: the hand enters the handle alone, and the trunk sinks
  3 cm at most into a seat or a backrest (let the sacrum touch it, lock `none`). A beam may pass by the machine's own
  seat (not the roller or a pad).
* **Scene.** Arms, rollers, handles and pads are geoms that move with the part, each with the name of its `part`; a carriage's
  rails and a lever's `axle` are `lines` of kind `rail` (drawn, never a solid).
* **With the supports of the section before** (a seat with rollers over the feet, a ball, straps) there is one balance: `com_support` over the
  places the centre of mass may stand over, the machine's load and its one equation in it as the ball's six are
  (`physics/supports.py`), and `still` is not run: it knows neither the cap of a hold nor the ball's own equilibrium.
  The machine's rules stay (a support with lock `none` bears without friction, a hand on a fixed handle up to half the weight).
* **Not covered.** A hand on a carriage, a free weight together with a machine, a mixed grip, a part that leaves the
  hand, a cam whose resistance changes with the angle, an arm that converges (an axis oblique to the three planes), a
  pad that swivels on its arm, a strap that pulls. And these limits of what is covered:
  a carriage's pads lie on the midline, so one carriage a foot overlaps the other; `shoulder_top` is on the trunk, so a shrug does not
  lift what rests on the shoulder; a lever with `joint: shoulder` and a handle in both hands (a pullover) leaves the shoulder 4 to 8 cm
  off its axis half way; a `lengthwise` handle suits a dip and not a level press, where no hand can hold it; and when the first
  keypose and the machine never settle (`set 4 times ... still moves`) the message does not say what keeps them apart: look for a
  contact that cannot be where the targets put it, such as shins against the seat.

* **Hung over a carriage** (an assisted pull-up or dip): the hands on a `fixed_bar`, the knees or the feet on a pad that `drives` up. It
  is balanced with what the pad carries (`still`) and not as a body that hangs from its hands (`com_hang`). A `rail` with `height` and
  `forward` puts the first pad there and the body goes onto it; the height has to be one it reaches with its arms as the targets say.

Examples: `example_leg_extension`, `example_lying_leg_curl`, `example_machine_chest_press`, `example_machine_row`,
`example_machine_lateral_raise`, `example_machine_hip_abduction`, `example_leg_press`, `example_leg_press_calf_raise`,
`example_machine_hack_squat` (`tests/test_machines.py`). Loads, dimensions and joint angles are own estimates to be
checked by a physiotherapist.

## Grip

`params.grip` says how each hand holds a bar, in two independent parts (`titere_motion/grip.py`):

* `type`, the way the palm faces, is motion: `pronated`, `supinated`, `neutral`, `mixed` (left pronated, right
  supinated) or one per hand, `{"L": "supinated", "R": "pronated"}`. When the two arms move as mirror images, a
  different type in each hand is solved only for both hands on one barbell and refused on anything else. On a barbell
  the lift is solved as with an ordinary grip and then one arm is turned (`solver/mixed_grip.py`): from the shoulder
  joint to the wrist its joints are fitted so that its palm stays on the bar and faces the other way. The legs, the
  pelvis, the spine and the shoulder blades stay mirror images, which the symmetry gate keeps checking; it does not
  compare the arms. `example_mixed_grip_deadlift` shows it.
* `style`, how the hand closes, is only drawn: `full` (default), `hook`, `thumbless` or `straps`, or `open` or
  `relaxed` for the whole rep; one for both hands or `{"L": ..., "R": ...}`. It reaches the scene bundle through the
  compiled motion's optional `grip` and changes no joint, contact, mass or gate. It is part of the spec, so it is
  part of the motion key.

## Bar places and starts

Where a barbell rests and how the arms meet it (`solver/bar_props.py` reads it, table `bar_places`; dimensions
are our own estimates from the model's proxies, to be checked against people). A word the table does not know, a
bar on two places, one palm on a borne bar and the like are refused, by `validate` too; a word that does not
apply to the spec's contacts, or to a posture with a start of its own, is reported as a parameter not used.

| Place | Spec | Hands |
|---|---|---|
| Upper back, a high bar | contact `upper_back` on `prop.bar.shaft`; `bar_position: high_bar` | both palms |
| Back of the shoulders, a low bar | the same contact with `bar_position: low_bar` (it moves to `rear_shoulders`) | both palms |
| Front of the shoulders | contact `front_shoulders`; `front_rack` | both palms, or none |
| Crooks of the elbows | contacts `elbow_crook.L` and `elbow_crook.R`; `zercher` | none |
| Crease of the hips | contact `hip_crease`; `hip_crease` | both palms, or none |
| Behind the legs | no contact on the body; `behind_body` | both palms |

```json
"params": {"bar_position": "front_rack", "grip": {"half_width": {"v": 2.0, "unit": "shoulder_half"}, "oblique": {"v": 25, "unit": "deg"}},
           "bar_path": {"kind": "vertical", "over": "midfoot", "forward_of_midfoot": {"v": 0.018, "unit": "H"}}},
"contacts": [{"site": "front_shoulders", "on": "prop.bar.shaft", "lock": "full", "phase": "all"}]
```

* **Close to its place, on every frame.** On the places of the table the bar lies within 6 mm of the skin and 15 deg
  of the place's normal where it is placed, 20 deg later (`rest`; the solver aims at 3 mm): a bar the hands cannot bring there fails the contact gate.
  The upper back keeps the wider band of any bar contact. Nowhere may a bar enter the head or the neck, as it may not
  enter the legs, and a bar on the trunk goes at most 2 cm into its proxy.
* **High elbows in a front rack** need a wide grip and the bar oblique across the palms: with the bar square across
  them, its place reached, the upper arm stops about 45 deg to the front at 1.9 shoulder halves (the elbow closes at
  150 deg, the shoulder turns out 90). With `oblique` 25 and 2.0 halves it reaches 70.
* **A bar no hand holds** is placed by what bears it (`model/bar_places.py`): over both crooks, or fixed to the
  trunk or the pelvis. Its weight enters the joint torques there. Every contact on a borne bar lasts the whole rep.
* **The back across a bench** (`example_barbell_hip_thrust`): a contact of `mid_back` on the pad with lock
  `position`. It bears on one line across the back, below the shoulder blades, so the trunk pivots on the pad's
  edge; `upper_back` lies flat and does not. `params.mid_back_from_pad_end` (3 cm) is how far in from the edge. The
  bench lies across the body: a short `pad_length` and a wide `pad_width`. Start the rep at the top.
* **`bar_path.forward_of_midfoot`** (`H` or `m`, at most 0.06 H either way): a vertical path ahead of the midfoot
  (negative, behind). A load carried in front balances with the bar a little ahead.
* **`bar_path: {kind: around_head}`**: between keyposes a bar in both hands goes the shortest way over or behind the
  head instead of through it (`solver/bar_head_path.py`: via poses 2.5 cm clear of the head, or as clear as the
  nearer keypose), or in a straight line when nothing is in the way, instead of swinging forward as a blend of the
  joints does. `behind` and `in_front` name the keypose on each side: there the bar is wholly past the skull and,
  behind it, no higher than its middle (judged by the balance gate). Say them: a keypose's arm angles alone fit either side.
* **`params.elbows: behind_trunk`** and **`bar_position: behind_body`**: the arms start drawn back or behind the
  legs. They open no limit (a low arm's plane is free for every spec, `anatomical_limits` `shoulder_plane`).
* **`params.grip.oblique`** (deg, at most 25): how far from square a straight bar may lie across the palms. An
  underhand bar brought to the body otherwise asks for more supination than a forearm has.
* **`params.stance: sumo`**: a pull with the feet at least 2.5 hip widths apart and turned out at least 15 deg starts
  from open hips (`solver/bar_body_seeds.py`). Bent 60 deg or more, each knee stays over its own foot: at most 8 deg to
  the inside of it (`knee_over_foot`). Wider feet than the thighs reach leave the knees inside them; narrow the stance.
* **Said and shown.** What `elbows`, `behind_body` and `stance` say is checked on the frames (`declared.<word>` of the
  ROM gate, `gates/declared.py`): both upper arms reach 25 deg of extension; the bar is behind the line of the legs on
  every frame; the feet are as wide and turned out as above and the hands between the knees.
* **One palm each way** works on a bar that hangs in front of the body, sumo included. Behind the body, on it or round
  the head it is refused: the turned arm would run past the shoulder's rotation (161 deg behind the legs).
* **Starting arms.** The arms of the first keypose, and of each later one that sets them, are fitted to its own
  arm targets with both palms on the bar (`solver/bar_seeds.py`): always sitting up with a bar, lying or reclined
  with an underhand one, with a bar on one of the places above, with the arms behind the trunk or round the head;
  on anything else with `params.arm_start: targets`. The fit reads the bounds of the targets first: give the
  elbow, the arm and the wrist a `min` and `max`, not only a weighted value.
* **Not covered.** Crossed arms on a front rack (the two forearms are solved as mirror images and would meet), a bar
  between the legs one behind the other, and an underhand press on a flat bench that comes down to the chest: both
  keyposes are found, but the arm turns through the pole of the shoulder's angles between them and the bar jumps.

## Scene bundle

`python -m titere_motion scene <compiled.json> --out <scene.json> [--qa ...]` writes `titere.scene/1`, what the web player
(`player/`) and an editor need without MuJoCo (`schema/titere.scene-1.schema.json`). Besides the geometry, the
skeleton, the series and the issues:

* **`skeleton.editable`**: the joints a reviewer may turn, each with its range and its windows. The `wrist.<side>` handle
  cycles through the forearm's rotation, the wrist's flexion and its deviation (`forearm_pro`, `wrist_flex`,
  `wrist_dev`); the forearm's ring is drawn at the wrist (`at`). A correction is the measure's target on the keypose
  (`forearm_pro`, `wrist_flex`, `wrist_ulnar_dev`), checked and solved as any other. With both palms locked on a
  bar the hands cannot turn on it, so a corrected wrist is reached by the rest of the arm, as a corrected elbow is;
  a forearm can only turn as far as the shoulder turns back, and a target beyond that is reported unmet.
* **`hands`**: what each hand does per frame range (`hands.py`), from the contacts and `params.grip.style`: a `fist`
  round what it holds (its radius and centre line in the hand's frame, its style and the styles that suit it), `open`
  on a floor, a mat, a bench or a box, else `relaxed`. A viewer draws them; the model keeps one capsule per hand.
  In the player, `setGripStyle("hook")`, `setGripStyle({R: "straps"})` and `setGripStyle(null)` (back to the bundle's)
  redraw the closing without another bundle; `gripStyle` says what is drawn and `gripStyles(side?)` what suits the hold.

  ```json
  "hands": {"shape": {"L": {"body": "hand.L", "geom": 8, "palm": [-1, 0, 0], "thumb": [0, -1, 0], "fingers": [0, 0, -1],
                            "length": 0.08863, "surface": 0.01329}, "R": {"...": "..."}},
            "L": [{"frames": [0, 120], "state": "fist", "on": "prop.bar.shaft", "radius": 0.014, "style": "hook",
                   "styles": ["full", "hook", "thumbless", "straps"], "point": [-0.0133, 0, -0.0487], "axis": [0, -1, 0]}],
            "R": [{"frames": [0, 120], "state": "relaxed"}]}
  ```
* **`feet`** (optional): where each foot is and its size (`feet.py`), read from the model: the hindfoot's body and geom, those
  of the toes and of the lower leg, the foot's directions, its length and the plantar points that give the sole's plane. A
  viewer draws a bare foot from it; the model keeps its two capsules per foot. In the player (`feet.ts`) the toes turn about
  the model's hinge, the sole lies within 2 mm of the plantar points (default tables), and a bundle without `feet` shows the capsules.
* **`muscles`**: per phase, the groups behind each net joint torque. Where the table (`muscle_groups@2`) has a rule with
  a source, a group carries its `role`, `main` or `assist`, and the `position` it follows from: elbow flexion names the
  biceps and the brachialis as leaders with the forearm supinated, and the brachialis alone with it neutral or pronated.
  The brachioradialis only assists in all three, because the two studies cited disagree on where it works most; the
  evidence for the biceps is for raising the load, not for lowering it (the table's `note` says which study each rule
  follows). A role is no percentage of activation. `setMuscles(true)` tints the
  segments of the leaders in full, those of the groups that only assist lighter, and lightest those of groups without a role.

## Calibration against MPFB2 (F2, opt-in)

Design section 5.1: the canonical skeleton is calibrated once per sex against the MPFB2 humans
the renderer skins; the residual per joint is measured and corrected with offsets, and every
canonical joint must lie within 1.5 cm of the corrected MPFB2 rig's joint. The canonical skeleton
stays the anatomical (ISB) one (sections 2 and 4, option C); MPFB2 is the calibrated skin. The
calibration is a table set, off by default; `mpfb2@2` is the current set (`mpfb2` names it):

```sh
cd engine && export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
TITERE_MPFB2_DATA=<MPFB2 data dir> uv run python -m titere_motion.calibration measure --check   # no Blender
uv run python -m titere_motion.calibration fit --check     # the committed tables from the committed measurements
uv run python -m titere_motion.calibration gate            # residuals, offsets, plausibility; exit 3 / 5
TITERE_CALIBRATION=mpfb2@2 uv run python -m titere_motion compile example_bench_press --profile male --out /tmp/out
```

* **Switch** (`calibration/switch.py`): `TITERE_CALIBRATION` unset, empty or `none` reads the
  default tables, byte for byte. `mpfb2@2` makes `tables.load` return the set's tables:
  `anthropometry_mpfb@2`, `model_geometry_mpfb@1` (fitted collision proxies) and
  `collision_allowlist_mpfb@1` (allow-list reviewed against them); an unknown value is an error.
  The tables' identities enter the compiler identity, so every motion key changes with the
  switch. A compiled motion records the set it was compiled under (`"calibration": "mpfb2@2"`,
  only when the switch is on), and the gates refuse to judge it on a model of another set
  (`CalibrationMismatch`; `check` exits 1). A calibrated QA report lists the set's open blockers.
* **Measurement without Blender** (`calibration/mpfb2_mesh.py`, `calibration/landmarks.py`):
  MPFB2's CC0 data files (base mesh, macro targets, vertex groups, default rig and its weights)
  are read with numpy: the subject's macro targets, the rig's bone ends (joint cubes, vertices),
  helper geometry removed, one Catmull-Clark level on the limit surface as rendered. The rebuild
  equals the Blender measurement of `mpfb2@1` (`tools/mpfb2_measure.py`, run in Blender 5.3 with
  MPFB2 2.0.16) to 0.01 mm: rig joints, spine, posterior height map, foot and palm, and Blender's
  vertex count (`tests/test_calibration_mesh.py`). Two runs give the same bytes (tested where the
  data files are). Format 2 adds the anatomical facts below and, per body (arm, forearm, hand,
  thigh, shank, foot, trunk, neck, head), plane sections every centimetre along its axis with the
  cross-section radii (median, 90th percentile, largest) and the radial envelope per 22.5 degree
  sector. The renderer adds a relief sculpt on top (up to 8.2 mm male, 5.5 mm female); it is not in
  this measurement.
* **Anatomical joint centres** (`calibration/anatomy.py`): the MPFB2 skin is smooth, without
  epicondylar, malleolar or pelvic bony relief (its width narrows steadily through the knee, the
  ankle and the elbow: no maximum of 2 mm, recorded per joint), so landmark methods that need
  those cannot run. Per joint:
  glenohumeral: across, the centre of the deltoid cap (a sphere fit, rms 3 mm); height, 0.026 H
  below the skin over the acromion (skin, acromion, acromiohumeral interval, humeral head radius);
  wrist: the head of the capitate, proximal to the rig's third metacarpal base by 0.34 of that
  bone's length (the rig's wrist bone starts at the forearm's end, proximal to the carpus);
  hip: the anatomical width of the reference skeleton (`hip_half_width_H`; pelvic regressions need
  the iliac spines the skin does not show), the rig's height and depth, checked against the skin:
  the tissue lateral of the joint at its height must hold the greater trochanter (0.034 H). The
  male rig's hip joint leaves 0.029 H and fails that check; the anatomical estimate leaves 0.042 H.
  Knee, ankle, elbow, knuckle, sternoclavicular, toes and spine: the rig's (no bony relief to do
  better; MakeHuman's joint cubes sit in the joints).
* **Fit and offsets** (`calibration/fit.py`): segment lengths, widths and heights between the
  anatomical joint centres; de Leva's masses, centres of mass and radii of gyration on the new
  lengths; `joint_pivots` (the spine turns where the rig's spine is) and `sites` (sacrum, upper
  back, occiput, the bar patch, at the skin). The table records each joint's method and the
  per-joint rig offsets (`calibration.rig_offsets`: anatomical centre minus rig bone head, MPFB2
  rest frame, left side): male hip 2.2 cm medial, shoulder 1.2 cm, wrist 2.7 cm distal; female hip
  0.7 cm, shoulder 1.3 cm, wrist 2.1 cm. A retarget moves those bone ends before copying rotations.
* **Residual gate** (`calibration/residual.py`): the canonical skeleton stands in the MPFB2 rest
  pose; limit 1.5 cm at the profile's stature. Default skeleton against the rig: worst 6.1 cm
  (male) / 8.0 cm (female), FAIL. `mpfb2@2` against the rig as it is: worst 2.8 / 1.9 cm, FAIL (the
  correction the offsets make). Against the rig corrected by the offsets: worst 1.1 / 0.4 cm (the
  MTP line, which the canonical foot keeps on its midline), PASS. The rest residual is gated; the
  posed residual of the retarget is not measured yet (blocker).
* **Anatomical plausibility, a hard check** (`residual.plausibility`): hip and glenohumeral joint
  centre separations, thigh, shank, upper arm, forearm and hand, the upper-arm-to-forearm and
  hand-to-forearm ratios within +-10 % of the engine's anatomical skeleton (the default tables),
  and the thigh-to-shank ratio within the F1a bound [0.92, 1.05]. `mpfb2@2` fails it on the
  athletes' build, not on joint placement: male glenohumeral centres 43.2 cm apart (+21 %; the
  deltoid caps are centred there), upper arm short for its forearm (-15 %), hand +12 %; female
  thigh-to-shank 0.911 (the knee is the rig's joint cube; the hip at the rig's height) and hand
  long for her forearm (+12 %). `gate` exits 5.
* **Collision proxies** (`calibration/proxies.py`, `model_geometry_mpfb@1`): the measured skin is
  carried into the canonical rest body by body; each capsule's radius and the offsets of its ends
  are those of the smallest capsule containing the skin it covers (limb capsules split in two or
  three along the limb, the upper arm's reaching over the deltoid, the forearm's and shin's to the
  joints; the trunk capsules replaced by three medio-lateral capsules per body; the skull a sphere
  on the midline). Legs, trunk, head and arms are contained (to 1 mm); the default capsules left
  the thigh skin 4-5 cm outside, so a bar 7-14 mm deep in the drawn knee passed the gate. The
  leg capsules stand up to 2.7 cm proud of the drawn knee. Hands, feet and toes keep the base
  capsules (they grip props, rest on the sole) and their skin is not contained (reported per body).
  Several thorax capsules: the chest measures (`chest_clearance`, the bench bar's gap and seed)
  take the nearest of them.
  The contact sites (`contact_sites`) go with the proxies: each patch is moved flat along its outward
  side until it lies on the fitted capsules as it lies on the default ones, and the lower back and the
  tailbone stay level with the sacrum and the upper back. **A new version of `model_geometry` or
  `collision_allowlist` needs the set rebuilt**: name it in the manifest's `base_tables` and run
  `calibration fit --set mpfb2@2` (a test fails until then).
* **Allow-list review** (`collision_allowlist_mpfb@1`): capsules that contain the skin overlap
  where the skins touch at rest (thighs, arms against the trunk). A pair whose capsules overlap
  at rest by more than the gate's 1 cm keeps its allowance relative to rest: the rest overlap of
  the larger sex plus the base allowance (humerus-thorax 0.19 m instead of 0.04 m).
* **Open blockers** (`blockers` in the set's manifest, `switch.open_blockers`):
  `anatomical_plausibility_fails` (the owner: accept the athletes' build or change the MPFB2
  bodies; blocks the default and F3), `proxy_coverage_gaps` (hands, feet; blocks the default),
  `arm_trunk_overlap_at_rest` (blocks the default), `posed_residual_not_measured` (blocks the F2
  render acceptance), and `examples_not_green_under_set` (blocks the default).
* **What the set is for.** Motions are compiled on the default body, so a library does not depend on any
  athlete's build. The set gives a retarget the per-joint rig offsets and, to check the result, capsules that
  contain the athlete's skin. Compiling directly on it is possible but not expected to pass with values chosen for
  the default body (16 of 22 example compiles are green on engine 0.10.0).
* **`mpfb2@1`** (superseded): its canonical joints copied the rig's bone heads, so its residual
  gate passed by construction and its skeleton failed the plausibility screen on joint
  placement (male hip joints 22.4 cm apart). Kept so that a motion compiled under it can still be
  checked and its table rebuilt (`fit --set mpfb2@1 --check`).

## Compiled motion (`titere.compiled/1`)

The solver's output and the gates' input: one rep for one profile.

```json
{"format": "titere.compiled/1", "motion_key": "...", "slug": "...", "profile": "male",
 "fps": 30, "n_frames": 91, "families": ["squat.barbell_back", "stance.standing"],
 "posture": "standing", "symmetric": true,
 "props": {"bar": {"kind": "barbell", "mass_kg": 60}},
 "bar_path": {"kind": "vertical", "over": "midfoot"},
 "root": {"pos": [[x, y, z], ...], "quat": [[w, x, y, z], ...]},
 "joints": {"hip_flex.L": [deg, ...], "...": "all 45 hinge DOFs"},
 "prop_poses": {"bar": {"pos": [[...]], "quat": [[...]]}},
 "contacts": [{"site": "sole.L", "on": "floor", "lock": "full", "frames": [[0, 90]]},
              {"site": "palm_center.L", "on": "prop.bar.shaft", "lock": "full", "frames": [[0, 90]]}],
 "phases": [{"name": "hold", "keypose": "top", "frames": [0, 0]},
            {"name": "to", "keypose": "bottom", "frames": [1, 45]}],
 "targets": {"bottom": {"knee_flex": {"unit": "deg", "v": 100, "w": 0.8}}},
 "dynamics": {"flights": [[36, 46]], "advance_m": [0.9, 0.0], "jump_height_m": 0.2},
 "calibration": "mpfb2@2"}
```

`dynamics` (only for a spec with `params.dynamics`): the frames in the air and how far forward and left the last frame is from
the first; whoever plays the loop of a walk moves it on by that much. The scene bundle carries the same block. The root is the pelvis frame (origin at the mid-hip). `on` is `floor` or
`prop.<name>.<part>`. Frame ranges are inclusive; a keypose's frames are its
`hold` phases and the last frame of each `to` phase. `targets` (optional, written
by the compiler) are the spec's keypose targets in the measure's unit (`deg` or
`H`; `m` or `deg` for a prop), judged by the `targets` gate. `calibration` (only
when the calibration switch was on at the compile) names the set whose skeleton the
motion was solved on; the gates judge it only on a model of the same set. `motion.save()` writes
canonical JSON (equal motions, equal bytes); `motion.load()` validates shapes,
the 45 DOFs, unit quaternions, contact ranges and surfaces.
`titere_motion.motion.compose` builds motions by hand (feet anchoring, bar between
the palms); `examples/make_motions.py` writes the public examples.

## QA gates

`titere_motion.report.evaluate(motion)` runs every gate on the motion's model.
Each check returns per-frame values, its thresholds, the worst value and frame,
and PASS / WARN / FAIL. Thresholds live in versioned tables
(`gate_thresholds`, `anatomical_limits`, `technique_windows`,
`collision_allowlist`, `joint_torque_capacity`), part of every motion key; the
solver's tables (`easing`, `postures`) and its numerical settings
(`solver/settings.py`) are part of it too. F1b added `gate_thresholds@2` (barbell
against the legs 0, target tolerances, lock and Hicks notes) and
`collision_allowlist@2` (an exercise mat allows what the floor allows), then
`gate_thresholds@3` (root acceleration caps, linear and angular); F1c added
`gate_thresholds@4` (held prop acceleration cap) and `gate_thresholds@5` (two props never
into each other: `prop_pair_overlap_max_m` 0); earlier versions stay as published.

| Gate | Checks |
|---|---|
| `contact` | grip: palm centre to prop axis <= 1.0 cm, on the grip section, prop axis across the palm (<= 30 deg to the grip axis), a locked grip slips <= 5 mm (along the axis, and the hand's roll about it as an arc on the grip surface); support (sole, palm, back on a pad): lowest patch point within [-1.0, +1.5] cm of the surface, every patch point over the pad (1 cm edge tolerance); lock `full` fixes position and orientation: every patch point in that band, the patch flat (its point heights within 5 mm of each other on every frame, so a heel lifted from the first frame fails) and within 5 mm of where the contact started in any direction; lock `position` lets the patch pivot, its site slips <= 5 mm; load-bearing contact on a movable prop without a grip (bar on the upper back): closest patch point within [-1.0, +1.5] cm of the prop part, locked points slip <= 5 mm on the prop |
| `rom` | every degree measure, both sides, measured from frames: anatomical limit (FAIL beyond 2 deg; `palm_support` condition while the palm bears weight on the floor or a static pad), technique windows as corridors over every frame of their phases (WARN; a hold stays in its keypose's window, a transition in the envelope of the windows it leaves and enters), knee valgus over 10 deg (FAIL in loaded squats and hinges, WARN elsewhere; a frontal projection, judged only while the thigh and the shank project at least 0.6 of their length, thigh within about 53 deg of the vertical) |
| `geometry` | bone lengths within 0.5 %, joint speed <= 600 deg/s (flips), joint acceleration <= 10 000 deg/s^2 (one-frame pops under the speed cap, a phase starting or stopping at speed in one frame), root speed (2 m/s) and turn (600 deg/s), root acceleration <= 30 m/s^2 and root angular acceleration <= 10 000 deg/s^2 (a pelvis popping or thrashing with the feet locked), bilateral symmetry <= 5 deg (symmetric motions), loop closure (1 deg, 5 mm); an upper arm that goes more than 8 % farther than the direct arc between two keyposes warns (`arm_path.<side>`); `twist.<measure>`: side bend and turn of the lumbar and the thoracic spine beyond what the targets ask (WARN over 8 deg, FAIL over 15 deg), of both together (`twist.trunk_*`, 15 and 20) and of the neck (`twist.cervical_*`, 15 and 30); `arm_out.<side>`: an arm given a flexion alone, in the whole spec or in one keypose, over 45 deg out to the side there warns, over 55 fails; hold the spine with targets on `thoracic_lat_bend`, `thoracic_axial_rot`, `lumbar_lat_bend`, `lumbar_axial_rot` |
| `balance` | centre of mass of body and held props inside the polygon of the load-bearing support points by at least 2 cm (a hard gate: less fails); with the spec's `balance {com_over: midfoot, tol_H}` (carried by the compiled motion) and both soles on the floor, that centre of mass within tol_H x stature of the midfoot, horizontally (FAIL P2); barbell tilt <= 3 deg, its turn from the left-right line <= 3 deg while both hands hold it (`bar_turn`), bar path vertical over the midfoot within 0.03 H; a bench J (`j_curve`, keyposes `top` and `bottom`) judged on the frames: the bar's place along the body at its ends (from the midpoint of the shoulder joints, by the declared offsets; else over the shoulders at the top and level with the xiphoid at the bottom) and its arc between them within 0.03 H (`bar_path.<bar>`, P3), and on the bottom keypose the bar resting on the chest proxy, its gap within the contact band [-1.0, +1.5] cm (`bar_chest.<bar>`, P0: neither above the chest nor into it) |
| `collision` | capsule proxies with `mj_geomDistance`: self-overlap > 1 cm outside the explicit allow-list, body into a prop or the floor > 1 cm without a scheduled contact, a barbell part into a thigh or shank proxy at all (0 overlap, whatever is scheduled: project QA policy), props below the floor; `prop_pair`: any overlap of a movable prop with another prop (two dumbbells converging over the head), solid to solid, 0 overlap on every frame (project QA policy, no allow-list entry waives it); `fixed`: the props that do not move, once: into one another or under the floor > 1 cm; `allowance`: every depth the allow-list waived beyond the plain 1 cm, per surface and segment, against the entry's `max_overlap_m` (used depth, fraction of the allowance, frames), WARN when the segment has no contact of its own on that surface (no contact force: a penetration without a reaction, for review) |
| `dynamics` | inverse dynamics with gravity and declared loads; each held prop's load shared over its contacts (load-bearing contacts first, then grips); support forces by two-stage NNLS in 4-edge friction pyramids (mu 0.8), shared evenly over the points in contact, except that a palm without a lock (`lock: none`, a supine bridge's hands) only rests: it carries what balance needs of it and no more; pelvis residual force and moment within Hicks et al. 2015 (5 % force; 1 % of the body's CoM height on that frame x force), two checks with their own excess in N and N m; each movable prop in equilibrium on every frame (same fractions): on its contacts while held, else on the floor under it (lowest points within [-1.0, +1.5] cm), so a prop nobody holds cannot float; no frame past an end stop; active joint torque against the reference population (WARN above the mean, FAIL above mean + 2 SD; posture-dependent for trunk extension); DOFs without a verified capacity are reported, not judged |
| `targets` | the spec's keypose targets on the frames of their keyposes: a bound or a value without a weight below 1 is hard (beyond 2 deg, 0.005 H or 5 mm FAILs, P3); a weighted value (w < 1) WARNs with its residual (and the compile lists it as a weighted P3 item that does not block) up to a miss of 20 deg (0.05 H) divided by its weight, never more than 40 deg (0.1 H), and FAILs beyond: that is not the pose the spec describes; `travel.<name>`: of the way between two keyposes' weighted values of a measure 15 deg apart or more, less than three quarters covered WARNs, and less than half of 30 deg or more FAILs (not of `shoulder_plane`, a direction); the shoulder-blade set on transition frames (`scapula_set.<dof>.<side>`, below) |

The **collision allow-list** (`collision_allowlist@3`) is data, never implicit: joint neighbours, thigh
against calf in a deep squat, arm against the chest, hands against the thighs
are listed with a reason and a maximum overlap; a body segment may enter a prop
only while a contact between that segment and the prop is scheduled, and no deeper than the entry's
`max_overlap_m` when it has one (the thighs resting on an adjustable bench's seat while the sitting
bones are on it: 3 cm of soft tissue and seat foam; the solver keeps that depth as a P0 row). What an
entry waived is never hidden: the collision gate's `allowance` check lists each use and warns when
the segment carries no contact force there (the thighs in the seat: the dynamics gives them no
reaction).

The **joint torque capacity** table (Harbo et al. 2012; Keller & Roy 2002 for
trunk extension) is flagged for physiotherapist review.

## Reports

`report.evaluate()` returns `titere.qa/1` JSON: model identity, per-gate checks,
`verdict` (PASS, WARN or FAIL) and `qa_green` (nothing fails; warnings are for
the physiotherapist). `report.dumps()` is canonical JSON, byte-identical across
processes; `report.summary()` is a short text summary.

Every failed hard check also lands in the **INFEASIBLE report**
(`schema/titere.infeasible-1.schema.json`), the F1b solver's feedback:

```json
{"schema": "titere.infeasible/1", "motion_key": "...", "status": "INFEASIBLE",
 "items": [{"target": "contact:palm_center.L@prop.bar.shaft", "priority": "P0",
            "residual": 0.07, "unit": "m", "frame_ranges": [[0, 9]],
            "gate": "contact", "check": "grip.palm_center.L@prop.bar.shaft",
            "blocking": true}]}
```

Priorities follow the design (section 5): P0 contacts and non-penetration, P1
joint limits and trajectory sanity, P2 balance, contact equilibrium and joint
torque, P3 symmetry, posture, effector, prop and loop targets, P4 style. Items
are sorted by priority. Every item blocks except a weighted keypose target (w < 1)
the solver traded away beyond its tolerance: a P3 item with `"weighted": true`,
listed with its residual for the reviewer and never blocking; `status` is
INFEASIBLE only when an item blocks. Weighted targets stay non-blocking warnings
(weighted P3 items) and hard targets block, by decision of the project owner.

## Golden curves

`golden.curves(motion)` resamples every joint (deg) and effector (palm centres,
soles, toe tips, pelvis, prop centres; m) at 30 points over the rep;
`golden.diff(old, new)` passes when every joint is within 1 deg and every
effector within 5 mm, always with the module's tolerances (the ones written in a
golden file are informative only), and only for the same slug and profile; a
changed `motion_key` is reported, not failed. Golden files of product exercises
live with the private specs.

```sh
uv run python -m titere_motion golden save motion.json golden.json
uv run python -m titere_motion golden diff motion.json golden.json   # exit 3 beyond tolerance
```

## Physics notes

`titere_motion.physics` holds the inverse dynamics and contact distribution
proven in the S0 spike (moved here, generalised to a surface normal per point).
A movable prop of mass m with acceleration a needs m (a - g) from the body
and no moment about its centre (its rotational inertia is ignored). That wrench
is shared over the prop's contacts by a lexicographic NNLS: load-bearing
contacts without a grip (bar on the upper back: the patch points touching the
bar, in friction pyramids) carry what they can, then grips (palms: bilateral
force and moment) the rest, so a back-loaded bar does not hang from the
hands. A prop with no body contact on a frame rests on the floor (its lowest
points within the contact band push up inside their friction pyramids; that
force never reaches the body) or on nothing. What no contact can supply fails
`prop_equilibrium`. Tendon elasticity
is not modelled (slow gym lifts). Velocities and accelerations are central finite differences of the
frames, so the rep's tempo matters: the same curl passes at 3 s and fails the
residual gate at 2 s when its centre of pressure would have to leave the feet.

## Solver (F1b)

`titere_motion.solver` compiles a resolved spec for a profile into a
`titere.compiled/1` motion: priority differential IK on the canonical MuJoCo
model, own numpy/scipy code (see below why not `mink`).

**Timing** (`solver/timing.py`, `easing@1`). A rep of `params.rep_duration` T
seconds at 30 fps has `round(30 T) + 1` frames; phase boundaries are the
cumulative durations rounded to frames, and the last frame of a `to` phase is
exactly its keypose. Eases are regularized incomplete beta functions
`I_s(alpha + 1, beta + 1)`: `linear` (0, 0), `smooth` (2, 2, minimum jerk, Flash &
Hogan 1985), `eccentric_ctl` (2, 3: velocity peaks at 40 % and brakes into the
bottom), `concentric_drive` (3, 2: peaks at 60 %); with alpha, beta >= 2 a phase
starts and ends with zero velocity and acceleration. Keypose targets are
interpolated per frame in target space (the measured values of the two solved
keyposes), never by blending joint angles.

**Priorities** (`solver/solve.py`), highest first; a level is solved in the null
space of every level above and may never make their inequalities worse:

| Level | Rows |
|---|---|
| P0 | contacts active on the pose: every point of a `full` lock on its anchor (position and orientation: no heel or palm lifts), the site of a `position` lock, the lowest point of a `none` lock (touching only) on its surface, the keypose that first activates a contact placing it flat at the params' offsets (`stance_width`, `toe_out`, `hand_half_width`, `hands_forward_of_origin`, `foot_half_width`, `sacrum_from_pad_end`) with fingers or toes forward within 30 deg (each foot turned out by `toe_out`); a load-bearing contact on the barbell (the bar on the upper back: placed with its bearing patch on the shaft and the contact normal within 29 deg of the thorax axis, 1 deg inside the 30 deg the audit judges, then every patch point fixed in the bar's frame); grips (the bar through both palm centres at `grip.half_width`, each grip axis along it; a dumbbell on its palm); non-penetration: held props never into a body proxy (the barbell not into a thigh or shank at all, hard inequality with a 2 mm margin) nor into each other (two dumbbells, solid to solid: a head as its cylinder, `solver.geometry.part_distance`, the same 2 mm margin), proxies without a contact no deeper into the floor, the mat or the bench pad, and proxy pairs no deeper into each other, than the collision gate allows |
| P1 | model end stops and every anatomical limit of the ROM gate (palm-support condition included); on transition frames joint speed and joint acceleration of every hinge, and the root's speed, turn, acceleration and angular acceleration, under the geometry gate's caps (90 % of each, from the two frames before; the root's per axis). A held prop's acceleration is audited and gated (10 m/s^2) but not a row: a cap on it made the frames lag the phase and jump into the keypose that ends it (165 m/s^2 on the designed heavy curl) |
| P2 | centre of mass (body and held props) inside the support polygon by the balance margin + 15 mm (room for the dynamic centre of pressure of a moving load); within `tol_H` of the midfoot, less 15 mm, when `balance.com_over: midfoot` (an octagon inscribed in that circle; refused without `tol_H` or without both soles on the floor); on keyposes only, joint torque within capacity: the quasi-static active torque (`solver/torque.py`: the dynamics gate's computation with the pose held still: gravity, the held props' weight, support forces in friction pyramids, end stops) of every DOF and direction the capacity table judges at or under 95 % of the gate's fail line (mean + 2 SD) |
| P3 | first symmetry (symmetric specs), the alignment the posture declares (`postures@3`: a `prone_plank` keeps hips, knees and upper back straight; `standing` and `seated` keep the spine near neutral, lumbar -10..20, thoracic -15..20, cervical -20..25 deg) and, on a transition frame, the arms of a closed loop (a bar on the back held in both hands) at the blend of their keyposes; then hard targets (bounds; values without a weight below 1) within half the targets gate's tolerance, the bar path and, on a transition frame between two keyposes that set the shoulder blades, every scapulothoracic DOF within its keyposes' values |
| P4 | style: technique windows of the keypose, couplings (wrist under a flat palm or a loaded grip, pronation by grip type, scapulohumeral rhythm), each hinge out of the outer 10 % of its range unless a contact shapes it |
| objective | weighted targets (w < 1: P3 targets of the spec that their weight declares negotiable) and a weak posture prior, one weighted least-squares objective below every level: a negotiable target cannot drive the free joints to their limits; on a transition frame, the centre of mass on its look-ahead path (weight 50) |

The torque rows are keypose rows: bound on a transition frame, with only the
frame's speed and acceleration caps above them, they made the frame chatter (a
40 kg curl swung the lumbar and thoracic spine about 20 deg within two frames at
the acceleration cap and drove the pelvis at up to 59 m/s^2 with the feet
locked). Between keyposes the torque is judged, not chased: the audit lists any
frame beyond the fail line. The torque rows see one pose at a time (no velocities or accelerations): they bound
the static part of the torque only. The inertial part is not a solver row (a row on
it would make a frame lag the phase's ease and jump into the fixed keypose that ends
the transition); it is not small: in the concentric phase of `example_pushup`
(male) it adds up to 27 N m at the shoulders (static 58, full 76.5 N m). The dynamics gate judges the full inverse dynamics on the
result. Contact-force equilibrium is not a solver row.

**Keyposes, then frames.** Each keypose is solved once, in order of first
appearance, from a posture seed and then from the previous keypose, and polished with
the frames' gains so it meets its equalities as exactly as the frames will. Seeds
(`solver/run.py`): `standing` with nothing held, the rest pose; a barbell hanging from
straight arms in front of an upright body, the F1b preset; any other standing load, the
knees and the trunk incline of the first keypose's targets, the arms (girdle, shoulder,
elbow, forearm, wrist, mirrored) fitted by least squares within every anatomical limit so
the palms hold the load where it starts (bar on the upper back, bar or dumbbells at the
shoulders when the first keypose bends the elbows 60 deg or more, else hanging), and the
body leaned at the ankles so the bar (or the centre of mass) starts over the midfoot;
`prone_plank`, a straight plank fitted by least squares; `supine_bench`, lying on the
bench, head toward +Y, the sacrum `sacrum_from_pad_end` from the pad's foot end, knees bent
to the floor and the arms raised to the bar; `supine`, lying on the floor or a mat with
hips and knees from the first keypose's targets; `seated`, the sitting bones on a pad (an adjustable
bench's seat), the upper back flat on another (its backrest) when the spec puts it there and the feet
flat on the floor, a least-squares fit of the root's place and pitch, the lumbar and thoracic spine
(sharing the trunk's recline equally), the hips and the ankles with the knees at the first keypose's
value (90 deg without one), then with dumbbells at the shoulders the arms fitted to hold them beside
the head over vertical forearms (the upper arm abducted 80 deg, 20 deg forward of the frontal plane,
or where a press path's rack offsets put them). Each contact is placed and anchored by
the first keypose it is active in. Each transition frame is re-solved from the previous
frame (P0-P3 without the torque rows, plus the trajectory rows, and the objective with
the interpolated targets and the blended prior), a fixed number of iterations, no random
seed, in three passes: the second toward the blend plus a smooth fit (s^2 (1 - s)^2 times a
polynomial of degree 7 in the phase time) of how far the first pass had to leave it, so a
frame starts leaving the blend before an inequality binds (the look-ahead), the third
likewise from the second, and with the centre of
mass on a path: the eased blend of its keyposes' centres of mass, plus the smooth shift S
whose effect on the centre of pressure, S - (z / g) S'', moves the first pass's dynamic
centre of pressure (centre of mass minus its height over g times its acceleration) back
inside the feet by the balance margin and buffer wherever it left them (balance looked
ahead over the phase: the body leans against a load the arms accelerate). On a frame a hard value
target follows the eased interpolation of its keyposes' measured values, a weighted one
is a weighted target, and a bound in both keyposes keeps their envelope; a bound in one
keypose only is that keypose's; inside its band a hard interpolated value is also the
objective (weight 50), so a held load does not wander across the band from frame to frame. A target whose measure is undefined at the pose (the plane
of elevation with the arm below 20 deg) adds no row there, as the gates do not judge it, and
one undefined in either keypose has no path on the frames between them. Hold frames are the
keypose itself. Same input, same bytes (tested across processes).

**A barbell pulled from the floor** (a keypose after the first with a hard `prop.<bar>.z`
target, the bar held in the hands): the keypose starts from its own seed, a least-squares fit
of the sagittal joints with the feet on their anchors that holds the bar at that height over
the midfoot, in front of the shins and clear of every leg proxy, keeps every anatomical limit,
keypose bound and posture band 1 deg inside, the hips 4 deg from their flexion end stop where
it can, the elbows straight and the centre of mass within the midfoot tolerance, and pulls the
shins up to the bar. Its transitions pass via poses (the same fit, the bar half way to the
knees and at the knees, over the midfoot, 1.5 cm clear of the knees, the other measured values
pulled weakly toward the straight line between the keyposes), followed through a cubic spline;
the lowering retraces the rise (each lowering frame starts from the rise at the mirrored
progress). From the standing keypose alone, per-keypose IK reached a deep squat with the hips
at their end stop and the bar 7 cm ahead of the midfoot, and the frames snapped onto it.
  The bottom of a squat with the bar on the back (a keypose that bends the knees 40 deg or more past the one before)
  has a seed of its own too (`solver/run.py`, `_squat_seed`): soles on their anchors, bar over the midfoot, limits kept.

**A bench J** (`bar_path: {kind: j_curve, bottom: lower_sternum, top: over_shoulder}` on a
bench, keyposes `top` and `bottom`): on `bottom` the bar rests on the chest proxy level with the
xiphoid, on `top` it is over the shoulder joints (P3 keypose rows and audit); the bottom starts
from the arms refitted to hold the bar there; between them the bar's centre follows the eased
straight line. Optional fields: `top_toward_feet_of_shoulder` and `bottom_toward_feet_of_shoulder`
(`H` or `m`) put that end's bar centre so far toward the feet of the midpoint of the shoulder
joints along the body (the bottom still resting on the chest: the offset replaces the xiphoid
level); `horizontal_exponent` (`ratio`, positive) bends the line into an arc, the bar's progress
along the body being its progress in height (0 at the top, 1 at the bottom) to that power, the
same path down and up (below 1 the bar leads toward the chest on the way down). The balance gate
judges the ends, the arc and the bar on the chest on the frames. Its other fields are not used
(and block, see Compile).

**A dumbbell press path** (`params.path`, a dumbbell in each palm, posture `standing` or `seated`,
keyposes `rack` and `lockout`; `measures.DUMBBELL_PATH_FIELDS`): each dumbbell's centre is placed from
the glenohumeral centre of its own side in world axes (forward is -Y, lateral away from the midline):
`rack_lateral_of_shoulder`, `rack_forward`, `rack_above_shoulder` (H or m) on `rack`;
`lockout_half_width` (shoulder_half, H or m, from the midline: the midpoint of the shoulder joints) and
`lockout_forward` (H or m) on `lockout`, its height left to the locked-out arm (P3 keypose rows and
audit). Between them each dumbbell follows its path (hard, the same up and down): the height by the
eased progress h, the horizontal place with `horizontal_exponent` (lateral and fore-aft progress h to
that power) or `lateral_exponent` (lateral progress h to that power, fore-aft h), with neither the
fore-aft progress h and the lateral place left to the arms. The balance gate judges it on the frames
(`dumbbell_path.<prop>`, P3, within 0.03 H). The compiled motion carries it (`dumbbell_path`).

**The shoulder blades set** (`skeleton.SCAPULA_SET_MEASURES`): a transition whose two keyposes
both bound `scap_retract` or `scap_elev` (a `min` or a `max`) keeps every scapulothoracic DOF
(retraction, elevation, upward rotation, winging, both sides) within its two keyposes' values on
its frames, half the targets gate's angle tolerance outside (P3 rows `scapula:set`, audited as
`scapula:set.<dof>`; the targets gate judges `scapula_set.<dof>.<side>` on the frames with the
full tolerance, FAIL P3). Bounds alone keep only their own measures' envelope; the arms' free
DOFs then took up the redundancy of the grip: a bench press swung the blades to about 15 deg of winging
and to the retraction end stop mid-descent and back at the keyposes. `example_bench_press` sets
them (retraction at least 10 deg, elevation at most 8 deg in both keyposes, own values).

A contact listed for some keyposes (`phase: [kp, ...]`) is active on the hold frames of
those keyposes, on the last frame of a transition into one of them and on every frame of
a transition between two of them; the compiled motion carries those frame ranges.

**Each iteration** linearizes every row by finite differences on a batch of
poses (`solver/kin.py`: the pose and its 51 tangent perturbations through
`mj_kinematics`) and solves the levels in order (`solver/hqp.py`):
inequality-constrained least squares per level (Lawson & Hanson's LSI -> LDP ->
NNLS with `scipy.optimize.nnls`), the slack a level is left with frozen for the
levels below (never asked to improve on where it stands: roundoff left held rows a few
1e-12 past their bound on directions no lower level could move, the LSI judged that
infeasible and the weighted targets were never pursued); a level whose reduction ends a
hair outside its constraints backs off toward its feasible start instead of taking no
step. The damping term weighs the toes, subtalar joint, neck, wrists, forearm, scapulae
and spine above the hips, knees and ankles (`settings.DAMPING_WEIGHTS`). Measures come from `titere_motion.measures`, the same code the gates
use.

**Why not mink.** `mink` (Apache-2.0) solves one weighted QP per step: priorities
are weights, not a strict order, so a lower task could still bend a contact or the
bar's non-penetration; and its QP back end comes through `qpsolvers` (LGPL-3.0),
outside the licences this project accepts (MIT, BSD, Apache, CC0). The engine
keeps to `mujoco`, `numpy` and `scipy`.

**INFEASIBLE.** After solving, the solver audits every frame with the gates'
thresholds against every blocking row family it builds (`solver/run.py`
`ROW_AUDIT`; a test fails when a row family has no audit item): P0 contacts
(anchors, height band, flatness, the pad, placement and direction on the first
keypose, grip width, centre and axis) and non-penetration (held props, plates,
floor or mat, proxy pairs), P1 end stops, anatomical limits and the joint and
root trajectory caps, P2 balance (support polygon and midfoot) and quasi-static
joint torque on every frame, P3 symmetry, posture bands, hard targets on their
keyposes, the eased interpolation on transition frames and the bar path, and
weighted targets. It lists what it could not meet (`gate: "solver"`); the gates
add every failed check measured on the frames. Anything left unmet is an item;
only a weighted target does not block.

## Compile

```sh
uv run python -m titere_motion compile <slug|path> --profile male|female [--specs-dir DIR] [--out DIR]
uv run python -m titere_motion sheet <compiled.json> --out <png> [--frames 0,66]
```

writes `<slug>.<profile>.compiled.json` (the motion), `<slug>.<profile>.qa.json`
(the `titere.qa/1` report plus a `solver` block: unmet items, params the solver
does not use, the measured keypose values, the contact anchors) and, when
something is unmet, `<slug>.<profile>.infeasible.json` (`titere.infeasible/1`;
written with status FEASIBLE when only weighted targets are unmet).
Exit code: 0 qa_green; 4 INFEASIBLE (the solver could not meet a blocking row of
the spec, or the spec declares a param the solver does not apply and does not mark descriptive:
a blocking P3 item `param:<name>`, so a motion that ignores part of its spec is never qa_green,
and the QA report's `qa_green` is false whenever a solver item blocks); 2 not green otherwise (the solver met its rows but a gate fails on what
it does not model, e.g. the inertial part of the joint torque). Weighted items never change the exit code.
**Descriptive params.** A param that documents the exercise without driving the motion (a cue, a
reference measurement) is marked `"descriptive": true`: on a quantity (`{"v": 0.1, "unit": "H",
"descriptive": true}`), on an object param (`{"text": "...", "descriptive": true}`, the whole
object) or on one field of one (`bar_path.<field>`). The solver does not apply it and lists it in
the QA report's `solver.descriptive_params` and in the compile summary, so the reviewer sees it;
it does not block. Every other param the solver does not apply blocks (`param:<name>`). A param
marked descriptive that the solver does apply is refused (exit 1: the mark would hide what
shapes the motion), and only params may carry the mark (a prop's fields shape the model).

**Contact sheet.** `sheet` draws a compiled motion as an 8-frame stick figure (frame 0, every
keypose reached, then the frames farthest from those chosen; `--frames` picks others) in two
rows, front (camera on -Y) and side (camera on -X, the subject's right), orthographic at one
scale: the collision proxies coloured by side (left blue, right red), the skeleton through the
joint centres, the props (plates see-through), the floor, a stand under a bench pad (drawn for
orientation only), the active contact sites (green) and the path of every movable prop's centre
over the rep (orange). Pure numpy and zlib: the same motion gives the same bytes. Builders and
reviewers look at it next to the QA report: gates passing is not the same as correct form.

A tempo too fast to sample (a phase shorter than one frame) has no motion: the
compile writes only the INFEASIBLE report, with a blocking P1 `trajectory:tempo`
item, and exits 4. A spec the solver cannot compile at all is an error (exit 1).

Public designed-to-fail specs, each with the item its test asserts
(`examples/infeasible/expected.json`):

| Spec | Exit | Reported |
|---|---|---|
| `fail_lean` (rigid forward lean of the whole body; CoM outside the feet) | 4 | `target:lean.shin_incl` P3: balance (P2) wins |
| `fail_bar_through_knees` (bar below the knees over the midfoot, shins 25 deg forward) | 4 | `prop.bar.path` P3: the bar stays out of the shins (P0) |
| `fail_grip_wider_than_arms` (barbell grip half-width 5.5 shoulder_half, about 2 m between the hands) | 4 | `contact:grip@prop.bar` P0, about 0.36 m short |
| `fail_keypose_past_spine_limit` (straight knees, vertical shins, hips flexed 90 deg, trunk upright: each target within its limit, together past the lumbar limit) | 4 | `target:tilt.trunk_incl` P3: the limits (P1) win, the ROM gate passes |
| `fail_fast_squat` (bodyweight squat to 100 deg and back in 0.3 s) | 4 | `trajectory:joint_acceleration.knee_flex.L` P1 (and joint speed items) |
| `fail_hands_out_of_reach` (palms on the floor 0.9 H ahead of the feet) | 4 | `contact:palm_center.L@floor` P0 |
| `fail_dumbbells_through_each_other` (seated press, 9 cm heads, lockout 0.1 shoulder half-widths from the midline) | 4 | `prop.db_l.path` P3 (solver and balance gate): the dumbbells stop 2 mm apart (P0), the collision gate passes |
| `fail_heavy_curl` (40 kg dumbbells) | 4 | `torque:elbow_flex.L:elbow flexion` P2 (solver audit, quasi-static, and dynamics gate): the keyposes keep the torque rows, the transition through a horizontal forearm cannot; the dumbbells still jerk at about 12 m/s^2 past the thighs (male), beyond the 10 m/s^2 prop acceleration cap: `trajectory:prop_acceleration.db_l` P1 and the geometry gate. Its 40 kg dumbbells' heads would hang 12 cm inside each other in front of the thighs; since `gate_thresholds@5` the solver keeps them 2 mm apart, so the hanging arms miss their targets too (`target:bottom.elbow_flex` P3) and the male's residual moment at the hang exceeds the Hicks limit (an open engine item: the second, look-ahead pass raises it from 16 to 43 N m) |
| `fail_jump_without_dip` (25 cm from straight knees and hips) | 2 | `flight:1.push` P2: a mean push of 3.2 times the weight over the 11 cm the ankles give |
| `fail_jump_floats` (0.8 s in the air after an ordinary dip) | 2 | `effort:power` P2: gravity asks for a rise of 0.78 m, 111 W/kg |
| `fail_stiff_landing` (a 20 cm jump onto straight knees) | 2 | `landing:1.knee_flex.L` P2 |
| `fail_swing_off_the_feet` (a 48 / 40 kg kettlebell swung in 0.9 s) | 4 | `balance:pressure_over_support` P2 |

The first five are the acceptance cases (bar through the knees, centre of mass
outside the feet, grip wider than the arm span, keypose past an anatomical limit,
impossible tempo). A tempo too fast even to sample (a phase shorter than one
frame) is reported as `trajectory:tempo` P1 without a motion (tested from
`fail_fast_squat` at 0.02 s).

Contact orientations (`orient`) the solver imposes: `fingers: forward` on a flat
palm and `toes: forward` on a sole (P0, within 30 deg), `knuckles: bar_axis` on a
barbell grip (P0: the knuckle line, each hand's grip axis, along the bar), and
`palm: forward|down` on a grip, realized through the declared grip type's
pronation window (P4 coupling). Any other orientation is refused, never dropped.

Not supported yet (the compile stops with a clear error): two contacts on one site in the same keypose, a
movable prop borne without a grip (a barbell on the back is held in both hands too),
more than one mat, props other than barbell, dumbbell, mat, bench, adjustable bench, box and those of
the section Equipment. A bar path
other than vertical over the midfoot or a bench J, and fields of it the solver does not apply,
are listed as params the solver does not use.

A barbell resting on the upper back (`upper_back` on `prop.bar.shaft`, lock `full`) uses
the bearing patch of `upper_back` (`model_geometry@2` `contact_patches.upper_back_bar`: the
upper trapezius, about 0.015 H above and 0.035 H behind the glenohumeral centres), in the
solver, the contact gate and the dynamics; lying on a pad uses the mid-thoracic patch. In
the solver the pronation-by-grip coupling and the comfort band leave the arms of that
closed loop to the bar's place (an overhand grip behind the neck is a near-neutral forearm).
