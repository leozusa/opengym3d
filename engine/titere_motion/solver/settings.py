"""Fixed numerical settings of the solver. They are part of every motion key
(hashing.compiler_identity), so changing one changes every key."""

from __future__ import annotations

FPS = 30

# finite-difference step of the task Jacobians (rad, or m for the root translation)
FD_EPS = 1.0e-6
# damped least squares: damping of each level's step, and the singular values below which a
# direction is not taken out of the null space of the lower levels
DAMPING = 0.03
RANK_TOL = 1.0e-5
# the cost of moving a DOF in the damping term of every level (1 for the root and the rest): a
# level with only inequalities (balance, non-penetration, limits) moves the cheapest DOFs first,
# so a centre of mass drifting to the edge of the feet is brought back by the hips, knees and
# ankles rather than by the toes, the neck or the arms of a closed loop
DAMPING_WEIGHTS = {"mtp_ext": 10.0, "subtalar_inv": 5.0, "cervical": 5.0, "wrist": 3.0, "forearm_pro": 2.0,
                   "scap": 3.0, "thoracic": 2.0, "lumbar": 2.0}
# largest step per iteration (norm of the tangent-space step, mixed rad and m)
MAX_STEP = 0.2
# iterations: fixed counts, no random seeds, no early stop
KEYPOSE_ITERS = 160
FRAME_ITERS = 12
LOOK_AHEAD_EXTRA_PASSES = 1     # passes over the frames after the second, each looking ahead from the one before

# the solver keeps these margins inside what the gates allow
PENETRATION_MARGIN_M = 0.002     # bar clear of the legs, proxies clear of forbidden overlaps
LIMIT_MARGIN_DEG = 0.25          # inside every anatomical limit
BALANCE_BUFFER_M = 0.015         # CoM inside the support polygon by the gate margin plus this: room for the
                                 # dynamic centre of pressure of a moving load (a 10 kg curl at the controlled
                                 # tempo pushed it 1 cm past the toes with 5 mm)
MIDFOOT_BUFFER_M = 0.015        # CoM this far inside the spec's tol_H of the midfoot (its inscribed octagon): room
                                 # for a transition that moves the centre of mass back (a floor pull's hips going back
                                 # from a lockout whose bar is over the midfoot)
SELF_ACTIVATION_M = 0.03         # proxy pairs closer than this get a non-penetration row
ORIENT_TOLERANCE_DEG = 30.0      # a flat palm's fingers (a foot's toes) point forward within this
COMFORT_FRACTION = 0.1           # P4 style: each hinge stays out of the outer 10 % of its range
RESTING_ARMS_SLANT_DEG = 18.0    # a bar in two hands whose arms rest on something slants across the palms by up to
                                 # this (the contact gate allows 30): with the arms fixed and the hands square on
                                 # it, neither the wrists nor the elbows could turn past the end of the forearms'
                                 # rotation
BENCH_SACRUM_FROM_END_M = 0.10   # lying on a bench: the sacrum this far from the pad's foot end
BENCH_BACK_FROM_END_M = 0.03     # the back across a bench's edge: the line it bears on this far in from it
BEARING_CLEARANCE_M = 0.003      # a load-bearing patch point this far above the bar's surface (inside the band)
BEARING_TILT_DEG = 30.0          # a bar rests on top of its bearing patch, its contact normal within this of
                                 # the segment's long axis
BEARING_TILT_MARGIN_DEG = 1.0    # the solver keeps the normal this far inside that bound (the audit judges the
                                 # bound itself with a 0.5 deg allowance): a bar left on the boundary failed the
                                 # audit by micrometres (a P0 inequality met to the linearization error of the
                                 # last iterations)
COM_PATH_WEIGHT = 50.0           # objective on a transition frame: the centre of mass on its path (the eased
                                 # blend of its keyposes' centres of mass, leaning against the dynamic centre of
                                 # pressure of the first pass): balance looked ahead over the phase
FRAME_PATH_WEIGHT = 50.0         # objective on a transition frame: each hard interpolated value at the centre of its
                                 # band (a held load kept on its path, not wandering across the band frame to frame)
TORQUE_BOUND_FRACTION = 0.95     # P2: quasi-static active torque <= 95 % of the gate's fail line
TORQUE_ACTIVATION = 0.8          # a torque row enters once the pose is above 80 % of its bound

# weights inside a level (rows of different units are scaled to comparable sizes)
ANGLE_SCALE_M_PER_RAD = 0.3      # 1 rad of a measure weighs like 0.3 m of a point
TORQUE_SCALE_M_PER_NM = 0.001    # 1 N m of torque beyond its bound weighs like 1 mm of the CoM
PRIOR_WEIGHT = 0.005             # posture prior (the objective), per DOF: the previous keypose, a blend on frames
SEED_PRIOR_WEIGHT = 0.2         # the first keypose stays nearer its posture seed
FRAME_PRIOR_WEIGHT = 0.5        # a transition frame stays near the eased blend of its keyposes

STEP_ACTIVATION_M = 0.03         # next to a step: the balance over the feet that stay gets rows from this close
SWING_LOOSE = 0.2                # and how stiffly (of a hinge's prior) that limb's own joints keep their blend
MIDDLE_WEIGHT = 5.0              # objective on a keypose with a narrow support: the centre of mass over its middle
FRAME_TURN_WEIGHT = 3.0          # on a transition frame the pelvis's turn weighs this much of a hinge's prior
NARROW_ROOM_M = 0.012            # on a narrow support the centre of mass keeps this much room about its middle
STEP_ROOM_M = 0.004              # and this much on the keyposes either side of a step
OPEN_ACTIVATION_DEG = 15.0       # a limit that opens with the pose is evaluated this close to where it was shut (more
                                 # than MAX_STEP turns a joint)
KNEE_ACTIVATION_DEG = 10.0       # the knee over its foot gets a row this close to its limits
FACING_MARGIN_DEG = 3.0          # a contact that pivots faces its surface this far inside what the contact gate allows
CROSS_DEPTH_M = 0.015            # two keyposes whose blend goes this deep through a limb lie on either side of it
WALK_STEPS = 8                   # steps from one keypose to the next when the second is found on the side of the first
CARRY_MISS_DEG = 15.0            # a keypose next to a release is balanced over all its own contacts when that brings its
                                 # farthest target this much nearer (weight_transfer.py)
CARRY_ROOM_M = 0.01              # and the contact let go once the centre of mass is this far inside the gate's margin
CARRY_BEND_DEG = 2.0             # the small of a flat back is rounded this much (either half) past where it rolls
FREE_CLEAR_M = 0.012             # a foot, hand or knee without a contact keeps this height over the floor and the pads,
FREE_CLEAR_FRAMES = 3            # reached over this many frames from a release and given back before a touch-down
FREE_REST_M = 0.002              # a knee no contact ever puts down (the leg of a prone or side-lying body) this much
FREE_ACTIVATION_M = 0.05         # patch points within this of it get a row
SWING_WEIGHT = 50.0              # objective on a transition frame: a foot or hand in the air on its swing
SWING_HEIGHT_H = 0.04            # how high a swing arches over the straight line (params.step_height)
# the seed fit of the postures with a start (poses.fit): iterations, damping, step cap and the weight of
# each level's rows in one least-squares problem
FIT_ITERS = 80
SHIFT_QUIET = 1.0               # weight of a still centre of pressure at the keyposes when the body leans ahead
FIT_FRAME_ITERS = 20            # iterations of each of their transition frames, from the blend
FIT_DAMPING = 0.05
FIT_MAX_STEP = 0.15
FIT_LEVEL_WEIGHTS = (30.0, 10.0, 10.0, 3.0, 5.0, 3.0, 1.0)
FIT_PRIOR_WEIGHT = 0.1           # the start pose of the posture, per DOF, and how much stiffer the trunk
FIT_STIFF = {"lumbar": 3.0, "thoracic": 3.0, "cervical": 3.0, "scap": 3.0, "subtalar_inv": 2.0}   # keeps it
ARM_DOFS = ("gh_", "elbow_flex", "forearm_pro", "wrist")
FREE_ARM_STIFF = 4.0             # and an arm that holds and bears nothing

# priority levels, highest first, then the weighted least-squares objective (the weighted
# keypose targets, which are P3 targets of the spec, and the posture prior), and the fraction of
# an equality's error each level corrects per iteration (contacts in full, style gently so it
# only shapes what is left free)
LEVELS = ("P0", "P1", "P2", "P3a", "P3", "P4", "objective")
GAINS = (1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.3)
# on a transition frame every level tracks its moving target in full (the warm start is close)
FRAME_GAINS = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
# largest step the objective may add per iteration (it is solved in the null space of the levels above,
# but a large step there would bend them through the model's nonlinearity)
LOW_LEVEL_STEP = 0.05

# an upper arm given a shoulder flexion and neither its elevation nor its plane stays this near the sagittal plane
# of the trunk (deg), inside the geometry gate's arm_out_warn_deg; the examples go 41 deg out at most
ARM_OUT_DEG = 42.0
# a keypose that misses a shoulder target by this much (deg) is solved again from the targets
ARM_MISS_DEG = 20.0


def identity() -> dict:
    return {k: v for k, v in sorted(globals().items()) if k.isupper()}
