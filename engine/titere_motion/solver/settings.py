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
# largest step per iteration (norm of the tangent-space step, mixed rad and m)
MAX_STEP = 0.2
# iterations: fixed counts, no random seeds, no early stop
KEYPOSE_ITERS = 160
FRAME_ITERS = 12

# the solver keeps these margins inside what the gates allow
PENETRATION_MARGIN_M = 0.002     # bar clear of the legs, proxies clear of forbidden overlaps
LIMIT_MARGIN_DEG = 0.25          # inside every anatomical limit
BALANCE_BUFFER_M = 0.005         # CoM inside the support polygon by the gate margin plus this
SELF_ACTIVATION_M = 0.03         # proxy pairs closer than this get a non-penetration row
ORIENT_TOLERANCE_DEG = 30.0      # a flat palm's fingers (a foot's toes) point forward within this
COMFORT_FRACTION = 0.1           # P4 style: each hinge stays out of the outer 10 % of its range
TORQUE_BOUND_FRACTION = 0.95     # P2: quasi-static active torque <= 95 % of the gate's fail line
TORQUE_ACTIVATION = 0.8          # a torque row enters once the pose is above 80 % of its bound

# weights inside a level (rows of different units are scaled to comparable sizes)
ANGLE_SCALE_M_PER_RAD = 0.3      # 1 rad of a measure weighs like 0.3 m of a point
TORQUE_SCALE_M_PER_NM = 0.001    # 1 N m of torque beyond its bound weighs like 1 mm of the CoM
PRIOR_WEIGHT = 0.005             # posture prior (the objective), per DOF: the previous keypose, a blend on frames
SEED_PRIOR_WEIGHT = 0.2         # the first keypose stays nearer its posture seed
FRAME_PRIOR_WEIGHT = 0.5        # a transition frame stays near the eased blend of its keyposes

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


def identity() -> dict:
    return {k: v for k, v in sorted(globals().items()) if k.isupper()}
