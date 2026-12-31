"""Contact gate, free.<limb>.<side>: a foot, hand or knee without an active contact neither stands in the
floor (or a pad) nor drags along it."""

import numpy as np
import pytest

from handbuilt import both, custom, squat, standing
from titere_motion.gates import Context
from titere_motion.gates import contact as contact_gate
from titere_motion.motion.format import Contact

N = 15


def on_left(n=N, *more):
    return [Contact("sole.L", "floor", "full", [(0, n - 1)]), *more]


def judged(frames, contacts=None, **kw):
    mo = custom("male", frames, contacts=on_left(len(frames)) if contacts is None else contacts, **kw)
    return contact_gate.run(Context(mo))["checks"]


def swept(k, knee=0.0):
    """The right leg swung k deg outward, its knee bent."""
    return {"hip_add.R": -k, "knee_flex.R": knee, "hip_flex.R": knee}


def test_a_free_foot_at_rest_on_the_floor_passes_and_one_that_slides_over_it_drags():
    still = judged([{}] * N)["free.foot.R"]
    assert still["status"] == "PASS" and abs(still["worst"]) < 0.002
    c = judged([swept(0.35 * i) for i in range(N)])["free.foot.R"]
    assert c["status"] == "FAIL" and c["detail"]["drag_frames"] > 5 and c["detail"]["sunk_frames"] == 0
    assert c["infeasible"]["target"] == "contact:free.foot.R" and c["infeasible"]["priority"] == "P0"
    # the same sweep with the foot off the floor is a step
    assert judged([swept(0.35 * i, 50.0) for i in range(N)])["free.foot.R"]["status"] == "PASS"
    # and one declared as a sliding contact is the contact's business
    slide = on_left(N, Contact("sole.R", "floor", "none", [(0, N - 1)]))
    assert "free.foot.R" not in judged([swept(0.35 * i) for i in range(N)], slide)


def test_toes_hanging_into_the_floor_fail_on_a_hold_too():
    c = judged([{"ankle_dorsi.R": -5.0}] * N)["free.foot.R"]
    assert c["status"] == "FAIL" and c["detail"]["sunk_frames"] == N and c["worst"] < -0.005


def test_a_foot_has_three_frames_to_leave_and_to_take_the_floor():
    frames = [swept(0.35 * i) for i in range(N)]
    held = on_left(N, Contact("sole.R", "floor", "none", [(0, 5), (10, N - 1)]))       # four frames in the air
    c = judged(frames, held)["free.foot.R"]
    assert c["status"] == "PASS" and [x is not None for x in c["per_frame"]].count(True) == 4
    late = on_left(N, Contact("sole.R", "floor", "none", [(0, 3)]))
    assert judged(frames, late)["free.foot.R"]["fail_frames"][0][0] == 7


def test_a_free_foot_inside_a_box_fails_and_over_it_does_not():
    from titere_motion.motion import compose
    props = {"box": {"kind": "box", "height_m": 0.3, "width_m": 0.4, "length_m": 0.4}}
    pose = both(hip_flex=0.0) | {"hip_flex.R": 60.0, "knee_flex.R": 60.0}
    for y, want in ((-0.45, "FAIL"), (-1.2, "PASS")):
        from titere_motion.model import build_model
        m = build_model("male", props)
        root = compose.feet_anchor(m, {**compose.zero_joints(), **pose})
        place = {"box": (np.array([-0.1, y, 0.3]), np.array([1.0, 0.0, 0.0, 0.0]))}
        c = judged([(pose, root, place)] * 4, on_left(4), props=props)["free.foot.R"]
        assert c["status"] == want, (y, c["worst"])


@pytest.mark.parametrize("motion", [standing, squat])
def test_limbs_far_from_any_surface_or_in_contact_are_left_alone(motion):
    checks = contact_gate.run(Context(motion()))["checks"]
    assert "free.foot.L" not in checks and "free.foot.R" not in checks
    assert all(c["status"] == "PASS" for k, c in checks.items() if k.startswith("free."))
