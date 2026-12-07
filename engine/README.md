# titere_motion — declarative exercise motion

`titere_motion` describes each exercise as a small, versioned JSON spec
(`titere.motion/1`) instead of per-exercise code. This package is the first
layer of the engine: the schema, the template resolver, the correction
overlay, the canonical skeleton vocabulary and the anatomical tables. The
solver, gates and exporters build on it.

Python 3.12, managed with [uv](https://docs.astral.sh/uv/). Only dependency:
`jsonschema` (MIT).

```sh
cd engine
uv sync
uv run pytest                                              # engine tests
uv run python -m titere_motion validate examples/specs/*.json titere_motion/templates/*.json
uv run python -m titere_motion resolve example_deadlift   # resolved spec + provenance + motion keys
```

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

## Units

Anatomical degrees (`deg`); widths in `hip_width` (distance between hip joint
centres) or `shoulder_half` (half the distance between glenohumeral centres);
distances as a fraction of stature `H`; time as phase fractions of one rep
(they must sum to 1) plus `params.rep_duration` in seconds; prop dimensions in
`m`, loads in `kg`.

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
`mt5_head`, `toe_tip` (per side), `sacrum`, `upper_back`, `occiput`.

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
    (`standing`);
  * `rules`: knee valgus over 10° fails in the archetypes that load the knees
    through their range (`squat.barbell_back`, `hinge.barbell_floor`) and is
    a warning elsewhere.
* `technique_windows` — corridors per template family and keypose; outside is
  a warning for the physiotherapist, not a failure.
* `couplings` — scapulohumeral rhythm (~2:1), lumbopelvic rhythm in hinges,
  pronation by grip type, neutral wrist under a loaded grip, wrist extension
  for a flat palm bearing weight.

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
`compiler` is the engine version plus the identity of every table; canonical
JSON is UTF-8, sorted keys, no whitespace, integral floats as integers.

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

* `examples/specs/example_deadlift.json` + `examples/corrections/example_deadlift.jsonl`
* `examples/invalid/*.json` — each fails for exactly one reason, listed in
  `examples/invalid_expected.json` (the tests assert the message).
