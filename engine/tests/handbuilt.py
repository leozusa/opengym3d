"""Hand-built compiled motions for the gate tests: one PASS motion and designed FAIL
variants per gate family. Joint angles are anatomical degrees; the left foot is
anchored where it stands at rest unless a motion places the root itself."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from titere_motion.model import build_model
from titere_motion.motion import compose
from titere_motion.motion.format import Contact, Phase

SIDES = ("L", "R")


def both(**dofs) -> dict:
    return {f"{k}.{s}": v for k, v in dofs.items() for s in SIDES}


def squat_pose(k: float, hip=105.0, knee=100.0, ankle=30.0, lumbar=10.0, arms=60.0) -> dict:
    """A bodyweight squat at depth fraction k (0 standing, 1 bottom), arms reaching forward."""
    j = both(hip_flex=hip * k, knee_flex=knee * k, ankle_dorsi=ankle * k, gh_plane_of_elevation=90.0,
             gh_axial_rot=-90.0, gh_elevation=arms * k * 2 / 3, scap_upward_rot=arms * k / 3)
    j["lumbar_flex"] = lumbar * k
    return j


@lru_cache(maxsize=None)
def standing(prof="male", n=15):
    m = build_model(prof)
    b = compose.Builder(m)
    for _ in range(n):
        b.add({})
    return b.motion(contacts=compose.feet_contacts(n), symmetric=True, slug="standing",
                    families=["stance.standing"], phases=[Phase("hold", "top", (0, n - 1))])


@lru_cache(maxsize=None)
def squat(prof="male", n=91, families=("squat.barbell_back", "stance.standing"), **kw):
    m = build_model(prof)
    b = compose.Builder(m)
    ks = compose.cosine(0.0, 1.0, n)
    for k in ks:
        b.add(squat_pose(k, **kw))
    mid = int(np.argmax(ks))
    return b.motion(contacts=compose.feet_contacts(n), symmetric=True, slug="squat", families=list(families),
                    phases=[Phase("hold", "top", (0, 0)), Phase("to", "bottom", (1, mid)),
                            Phase("to", "top", (mid + 1, n - 1))])


def custom(prof, frames, contacts=None, props=None, **kw):
    """frames: list of joint dicts (or (joints, root) pairs); feet contacts on every frame."""
    m = build_model(prof, props)
    b = compose.Builder(m)
    for f in frames:
        if isinstance(f, tuple):
            j, root, pp = (f + (None,))[:3]
            b.add(j, root=root, props=pp)
        else:
            b.add(f)
    n = len(frames)
    return b.motion(contacts=compose.feet_contacts(n) if contacts is None else contacts, **kw)


# ------------------------------------------------------------------ barbell hang

# arms 12 deg forward in the sagittal plane, hands pronated (forearm 75 deg, humerus 15 deg
# internal), palms facing back: the grip axis runs left-right
HANG = both(gh_plane_of_elevation=90.0, gh_axial_rot=-75.0, gh_elevation=12.0, forearm_pro=75.0)
BAR60 = {"bar": {"kind": "barbell", "mass_kg": 60}}


def bar_frames(m, n, joints, offset=(0.0, 0.0, 0.0), tilt_deg=0.0):
    frames = []
    for _ in range(n):
        root = compose.feet_anchor(m, {**compose.zero_joints(), **joints})
        q = m.qpos(*root, {**compose.zero_joints(), **joints})
        pos, quat = compose.bar_between_palms(m, q, offset)
        if tilt_deg:   # about the world's antero-posterior axis: the bar's left end goes up
            quat = _mulq(compose.axis_angle_quat((0, 1, 0), tilt_deg), quat)
        frames.append((joints, root, {"bar": (pos, quat)}))
    return frames


def _mulq(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def grip_contacts(n, prop="bar", part="shaft"):
    return compose.feet_contacts(n) + [Contact(f"palm_center.{s}", f"prop.{prop}.{part}", "full", [(0, n - 1)])
                                       for s in SIDES]


@lru_cache(maxsize=None)
def hang(prof="male", n=10, offset=(0.0, 0.0, 0.0), tilt_deg=0.0, joints=None, bar_path=None):
    m = build_model(prof, BAR60)
    j = HANG if joints is None else dict(joints)
    return custom(prof, bar_frames(m, n, j, offset, tilt_deg), contacts=grip_contacts(n), props=BAR60,
                  symmetric=True, slug="hang", families=["hinge.barbell_floor", "stance.standing"],
                  bar_path=None if bar_path is None else dict(bar_path))


@lru_cache(maxsize=None)
def hang_slip(prof="male", n=61, slide=0.0, roll_deg=0.0):
    """Barbell hang with the palms still while the bar moves in them, out and back over the rep
    (smooth cosine): up to ``slide`` metres along its axis and ``roll_deg`` degrees about it."""
    m = build_model(prof, BAR60)
    j = {**compose.zero_joints(), **HANG}
    root = compose.feet_anchor(m, j)
    pos, quat = compose.bar_between_palms(m, m.qpos(*root, j))
    axis = quat2mat(quat)[:, 0]
    frames = [(HANG, root, {"bar": (pos + float(s) * axis, _mulq(quat, compose.axis_angle_quat((1, 0, 0), float(r)))
                                    )})
              for s, r in zip(compose.cosine(0.0, slide, n), compose.cosine(0.0, roll_deg, n))]
    return custom(prof, frames, contacts=grip_contacts(n), props=BAR60, symmetric=True, slug="hang_slip",
                  families=["hinge.barbell_floor", "stance.standing"])


def quat2mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


PROP_GEOMETRY = {"barbell": BAR60["bar"], "dumbbell": {"kind": "dumbbell", "mass_kg": 10}}


@lru_cache(maxsize=None)
def loose_prop(prof="male", kind="barbell", pos=(0.0, -0.5, 1.5), n=5):
    """A standing body and a prop (named "bar", a 60 kg barbell or a 10 kg dumbbell) that no
    contact touches, at ``pos`` with its axis along X on every frame."""
    props = {"bar": PROP_GEOMETRY[kind]}
    m = build_model(prof, props)
    frames = [({}, compose.feet_anchor(m, compose.zero_joints()), {"bar": (np.asarray(pos, float), compose.IDENTITY)})
              for _ in range(n)]
    return custom(prof, frames, props=props, symmetric=True, slug="loose_prop", families=["stance.standing"])


def floor_rest_height(kind="barbell") -> float:
    """Axis height of a barbell or dumbbell lying on the floor on its plates or heads."""
    from titere_motion import tables
    g = tables.load("model_geometry")["props"][kind]
    return g["plate_radius_m"] if kind == "barbell" else g["head_radius_m"]


@lru_cache(maxsize=None)
def released_hang(prof="male", n=10, release=5):
    """Barbell hang whose grips end at frame ``release``: the bar stays where the palms held it."""
    m = build_model(prof, BAR60)
    contacts = compose.feet_contacts(n) + [Contact(f"palm_center.{s}", "prop.bar.shaft", "full", [(0, release - 1)])
                                           for s in SIDES]
    return custom(prof, bar_frames(m, n, HANG), contacts=contacts, props=BAR60, symmetric=True,
                  slug="released_hang", families=["hinge.barbell_floor", "stance.standing"])


@lru_cache(maxsize=None)
def bar_through_knees(prof="male", n=5):
    """The bar is not held: it sits at knee height, centred between the legs."""
    m = build_model(prof, BAR60)
    knee = m.anth.landmarks["kjc"]
    frames = [({}, compose.feet_anchor(m, compose.zero_joints()),
               {"bar": (np.array([0.0, 0.0, knee[2]]), compose.IDENTITY)}) for _ in range(n)]
    return custom(prof, frames, props=BAR60, symmetric=True, slug="bar_through_knees")


# ------------------------------------------------------------------ dumbbell curl

def curl(prof="male", mass=10.0, n=61, elbow=110.0):
    props = {"db_l": {"kind": "dumbbell", "mass_kg": mass}, "db_r": {"kind": "dumbbell", "mass_kg": mass}}
    m = build_model(prof, props)
    frames = []
    for e in compose.cosine(0.0, elbow, n):
        # arms 15 deg abducted so the dumbbell heads clear the thighs, palms forward
        j = both(elbow_flex=float(e), forearm_pro=-75.0, gh_elevation=15.0)
        root = compose.feet_anchor(m, {**compose.zero_joints(), **j})
        q = m.qpos(*root, {**compose.zero_joints(), **j})
        frames.append((j, root, {"db_l": compose.dumbbell_in_palm(m, q, "L"),
                                 "db_r": compose.dumbbell_in_palm(m, q, "R")}))
    contacts = compose.feet_contacts(n) + [Contact("palm_center.L", "prop.db_l.handle", "full", [(0, n - 1)]),
                                           Contact("palm_center.R", "prop.db_r.handle", "full", [(0, n - 1)])]
    return custom(prof, frames, contacts=contacts, props=props, symmetric=True, slug=f"curl_{mass:g}kg",
                  families=["curl.standing", "stance.standing"])


# ------------------------------------------------------------------ rigid lean

def lean(prof="male", ankle=15.0, n=8):
    """Straight body leaning on the ankles: the centre of mass passes the toes."""
    return custom(prof, [both(ankle_dorsi=ankle) for _ in range(n)], symmetric=True, slug="lean")


# ------------------------------------------------------------------ plank (palms and toes on the floor)

# arms vertical under the shoulders (90 deg flexion, 15 deg internal rotation), forearms
# pronated 75 deg, wrists extended 90 deg: palms flat, fingers forward
PLANK = {**both(gh_plane_of_elevation=90.0, gh_axial_rot=-75.0, gh_elevation=60.0, scap_upward_rot=30.0,
                forearm_pro=75.0, wrist_flex=-90.0)}


def plank_root(m, joints, incline_deg: float = 0.0):
    """Prone root rotation (head toward -Y) and a translation that puts the palm and toe
    patches on the floor: the body pivots about X until palm and toe tips are level."""
    j = {**compose.zero_joints(), **joints}

    def z_gap(beta):
        quat = compose.axis_angle_quat((1, 0, 0), 90.0 - beta)
        q = m.qpos(np.zeros(3), quat, j)
        d = m.forward(q)
        palm = min(m.world(d, b, p)[2] for b, p in m.patch("palm_center.L"))
        toe = d.site_xpos[m.sites["toe_tip.L"]][2]
        return palm - toe, quat, d, palm

    lo, hi = -10.0, 40.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if z_gap(lo)[0] * z_gap(mid)[0] <= 0:
            hi = mid
        else:
            lo = mid
    _, quat, d, palm = z_gap(0.5 * (lo + hi))
    return np.array([0.0, 0.0, -palm]), quat


@lru_cache(maxsize=None)
def plank(prof="male", n=8, palm_contacts=True):
    m = build_model(prof)
    root = plank_root(m, PLANK)
    contacts = [Contact(f"toe_tip.{s}", "floor", "full", [(0, n - 1)]) for s in SIDES]
    if palm_contacts:
        contacts += [Contact(f"palm_center.{s}", "floor", "full", [(0, n - 1)]) for s in SIDES]
    return custom(prof, [(PLANK, root) for _ in range(n)], contacts=contacts, symmetric=True, slug="plank",
                  posture=None, families=["pushup.floor"])


# ------------------------------------------------------------------ lying on a bench

BENCH = {"bench": {"kind": "bench"}}
SUPINE = both(hip_flex=90.0, knee_flex=90.0)


@lru_cache(maxsize=None)
def supine_on_bench(prof="male", n=6, gap=0.0, shift=0.0):
    """Supine on a flat bench, hips and knees at 90 deg (legs in the air); the bench is
    raised by ``gap`` above where the back rests and moved ``shift`` metres sideways (+X)."""
    m = build_model(prof, BENCH)
    quat = compose.axis_angle_quat((1, 0, 0), -90.0)
    j = {**compose.zero_joints(), **SUPINE}
    d = m.forward(m.qpos(np.zeros(3), quat, j))
    sites = [d.site_xpos[m.sites[s]] for s in ("upper_back", "sacrum")]
    pad = m.props["bench"].data["pad_height_m"]
    z_mean = np.mean([min(m.world(d, b, p)[2] for b, p in m.patch(s)) for s in ("upper_back", "sacrum")])
    root = (np.array([0.0, 0.0, pad - z_mean]), quat)
    centre_y = float(np.mean([s[1] for s in sites]))
    bench_pose = (np.array([shift, centre_y, pad + gap]), compose.IDENTITY)
    contacts = [Contact(s, "prop.bench.pad", "full", [(0, n - 1)]) for s in ("upper_back", "sacrum")]
    return custom(prof, [(SUPINE, root, {"bench": bench_pose}) for _ in range(n)], contacts=contacts,
                  props=BENCH, symmetric=True, slug="supine", posture=None, families=["press.bench"])


# ------------------------------------------------------------------ barbell on the upper back

# trunk leaned 20 deg at the hips so the bar sits over the midfoot; arms from a least-squares
# fit that puts each palm centre on the bar axis 0.40 m (male) from its centre, elbows back
# and down. The palms' grip axes are not aligned with the bar and the shoulders rotate
# externally beyond their limit: a fixture for the load sharing, not for the grip or ROM gates
BACK_LEAN = both(hip_flex=20.0)
BACK_ARMS = both(gh_plane_of_elevation=-60.88, gh_elevation=13.47, gh_axial_rot=-60.27, elbow_flex=132.61,
                 forearm_pro=-5.75, scap_upward_rot=6.735)


def bar_on_back_pose(m, joints, lift=0.0, slide=0.0):
    """Bar pose resting across the top row of the upper-back patch (axis along X), raised by
    ``lift`` and moved ``slide`` along its axis."""
    j = {**compose.zero_joints(), **joints}
    root = compose.feet_anchor(m, j)
    d = m.forward(m.qpos(*root, j))
    top = max((m.world(d, b, p) for b, p in m.patch("upper_back")), key=lambda p: p[2])
    r = m.props["bar"].data["geoms"][0][3]
    return root, (np.array([slide, top[1], top[2] + r + lift]), compose.IDENTITY)


@lru_cache(maxsize=None)
def bar_on_back(prof="male", n=5, lift=0.0, slide=0.0, hands=False, back=True):
    """Standing, trunk leaned 20 deg, a 60 kg bar resting on the upper back. ``lift`` raises the
    bar off the back; ``slide`` moves it along its axis from 0 to ``slide`` over the frames;
    ``hands`` adds both palms on the bar (male arms only); ``back`` schedules the back contact."""
    m = build_model(prof, BAR60)
    joints = {**BACK_LEAN, **(BACK_ARMS if hands else {})}
    frames = []
    for s in np.linspace(0.0, slide, n):
        root, bar = bar_on_back_pose(m, joints, lift, float(s))
        frames.append((joints, root, {"bar": bar}))
    contacts = compose.feet_contacts(n)
    if back:
        contacts.append(Contact("upper_back", "prop.bar.shaft", "full", [(0, n - 1)]))
    if hands:
        contacts += [Contact(f"palm_center.{s}", "prop.bar.shaft", "full", [(0, n - 1)]) for s in SIDES]
    return custom(prof, frames, contacts=contacts, props=BAR60, symmetric=True, slug="bar_on_back",
                  families=["squat.barbell_back", "stance.standing"])
