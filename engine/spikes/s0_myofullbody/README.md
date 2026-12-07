# S0 spike: MuJoCo MyoFullBody as muscle oracle and physics checker

Measurement code for the feasibility spike of the motion engine (design sections
5.1, 5.4, 7 and 12): can MyoFullBody (`myo-sim==0.2.5`, MuJoCo, 123 joints,
416 muscles) serve as the anatomical oracle (muscle-tendon paths, static
optimization) and the physics checker (inverse dynamics with gravity, declared
load and foot contacts)?

Everything here measures; nothing edits the model. Thresholds are written in
the tests before the measurement; a criterion the model does not meet is kept
as a strict `xfail` with the finding in its reason, never relaxed.

## Run

```sh
cd engine/spikes/s0_myofullbody
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
uv sync
uv run pytest                                          # all criteria (about 30 s)
uv run python -m s0_myofullbody.report --out numbers.json   # every number as JSON (about 40 s)
```

## Layout

| module | criterion |
|---|---|
| `model.py` | 1. load, inventory, floating root (adds a free joint through MjSpec if missing), coupling-checked kinematics |
| `spine.py` | 2. lumbar flexion commanded through the `mjEQ_JOINT` couplings, measured from sacrum/L1/thorax frames |
| `shoulder.py` | 3. humerothoracic elevation and scapular upward rotation, measured geometrically |
| `muscles.py` | 4. one anatomical group per model muscle; generic totality check for any product mapping |
| `collision.py` | 5. barbell capsule (r = 1.4 cm) vs leg proxies with `mj_geomDistance`, per frame of a rep; proxy inventory and rest overlaps |
| `contacts.py`, `dynamics.py` | 6. `mj_inverse` (constraints off), barbell load at the palms, 4 points per foot, NNLS in a 4-edge friction pyramid (mu = 0.8), Hicks et al. 2015 residual gate |
| `poses.py` | feet flat and fixed (closed-chain solve of pelvis + hip/subtalar), ankle solved for balance, hanging arms with the shoulder-to-palm load line vertical |
| `static_opt.py`, `reps.py` | 7. static optimization `min sum a^2 + w sum r^2` (dual semismooth Newton, KKT-checked), passive forces and end-stop reactions included, two synthetic 4 s reps at 30 Hz, reserves per joint group |
| `reps.py` (`RepResult.sha256`) | 8. bitwise determinism across processes and timing |
| `licences.py` | 9. upstream provenance and licence text of every model part |

## Conventions

- World: +Z up, the figure faces -Y, its left is +X (same as `pipeline/motion.py`).
  MyoFullBody body frames are OpenSim frames (X anterior, Y superior, Z right).
- Angles in degrees at the API, radians in `qpos`. Flexion positive; ankle
  dorsiflexion positive; lumbar flexion is the forward tilt of L1 (and thorax)
  in the sacrum frame.
- Coupled joints are always written from their master
  (`myo_sim.physics.joint_coupling`); `Body.kinematics` refuses a pose that is
  off its couplings.
- Joint torques and muscle moment arms are reduced to independent coordinates
  by virtual work (`tau_ind = G^T tau`).
- `mj_inverse` runs with constraints disabled, which drops joint-limit reactions
  as well as contacts. Poses never go past a joint limit (tested); a joint held
  on a range end (locked knee or elbow) gets a one-sided end-stop torque in the
  static optimization instead of loading the muscles.

## Licences

This code is MIT. The model it loads is `myo-sim` (Apache-2.0), whose arm and
hand derive from MoBL-ARMS, released by its authors for non-commercial use
only; see `licences.py` for the recorded texts.
