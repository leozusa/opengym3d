"""Canonical skeleton: ISB joint conventions, world frame, DOFs, contact sites, measures.

World frame (shared with pipeline/motion.py, skeleton ``opengym3d_v1``):
+Z up, the subject faces -Y, the subject's left is +X. Joint coordinate
systems follow the ISB recommendations (Wu et al. 2002 lower limb, pelvis and
spine; Wu et al. 2005 upper limb); the scapulothoracic joint is the 4-DOF
ellipsoid of Seth et al. 2016; knee translations are coupled to flexion
(Delp et al. 1990), not independent DOFs.

Positions are not stored here: segment lengths come from a subject profile
(male/female) when the compiler scales the skeleton. This module is the
vocabulary every spec, gate and exporter shares.
"""

import re
from dataclasses import dataclass

WORLD = {"left": (1.0, 0.0, 0.0), "forward": (0.0, -1.0, 0.0), "up": (0.0, 0.0, 1.0)}
SIDES = ("L", "R")

# Exact copy of pipeline/motion.py CANONICAL (rest pose, metres, left side; right is
# x-mirrored). tests/test_skeleton.py fails if the two drift apart.
OPENGYM3D_V1_REST = {
    "pelvis":      ((0.00, 0.0, 0.95), (0.00, 0.0, 1.06)),
    "spine":       ((0.00, 0.0, 1.06), (0.00, 0.0, 1.30)),
    "chest":       ((0.00, 0.0, 1.30), (0.00, 0.0, 1.50)),
    "neck":        ((0.00, 0.0, 1.50), (0.00, 0.0, 1.58)),
    "head":        ((0.00, 0.0, 1.58), (0.00, 0.0, 1.76)),
    "upper_arm.L": ((0.18, 0.0, 1.46), (0.42, 0.0, 1.46)),
    "forearm.L":   ((0.42, 0.0, 1.46), (0.66, 0.0, 1.46)),
    "hand.L":      ((0.66, 0.0, 1.46), (0.78, 0.0, 1.46)),
    "thigh.L":     ((0.10, 0.0, 0.95), (0.10, 0.0, 0.52)),
    "shin.L":      ((0.10, 0.0, 0.52), (0.10, 0.0, 0.09)),
    "foot.L":      ((0.10, 0.0, 0.09), (0.10, -0.18, 0.02)),
}

_CENTRAL = ("pelvis", "lumbar", "thorax", "head")
_SIDED = ("scapula", "humerus", "ulna", "radius", "hand", "femur", "tibia", "talus", "calcaneus", "toes")
SEGMENTS = _CENTRAL + tuple(f"{s}.{side}" for s in _SIDED for side in SIDES)

OPENGYM3D_V1_TO_SEGMENT = {
    "pelvis": "pelvis", "spine": "lumbar", "chest": "thorax", "neck": "head", "head": "head",
    **{f"{bone}.{side}": f"{seg}.{side}" for side in SIDES for bone, seg in (
        ("upper_arm", "humerus"), ("forearm", "radius"), ("hand", "hand"),
        ("thigh", "femur"), ("shin", "tibia"), ("foot", "calcaneus"))},
}


@dataclass(frozen=True)
class Dof:
    name: str
    joint: str
    parent: str
    segment: str
    kind: str            # rotation | translation
    axis: str            # ISB axis / sequence position, in words
    source: str
    coupled_translations: bool = False


def _central():
    out = []
    for n, axis in (("pelvis_tx", "global X"), ("pelvis_ty", "global Y"), ("pelvis_tz", "global Z")):
        out.append(Dof(n, "pelvis", "ground", "pelvis", "translation", axis, "Wu et al. 2002"))
    for n, axis in (("pelvis_tilt", "1st rotation, medio-lateral axis"),
                    ("pelvis_list", "2nd rotation, floating axis"),
                    ("pelvis_rotation", "3rd rotation, longitudinal axis")):
        out.append(Dof(n, "pelvis", "ground", "pelvis", "rotation", axis, "Wu et al. 2002"))
    for joint, parent, seg in (("lumbar", "pelvis", "lumbar"), ("thoracic", "lumbar", "thorax"),
                               ("cervical", "thorax", "head")):
        for n, axis in (("flex", "flexion(+)/extension, medio-lateral axis"),
                        ("lat_bend", "lateral bending, floating axis"),
                        ("axial_rot", "axial rotation, longitudinal axis")):
            out.append(Dof(f"{joint}_{n}", joint, parent, seg, "rotation", axis, "Wu et al. 2002"))
    return out


def _sided(side):
    s = f".{side}"
    rows = [
        ("scapulothoracic", "thorax", "scapula", [
            ("scap_abduction", "protraction(+) on the thorax ellipsoid"),
            ("scap_elevation", "elevation(+) on the thorax ellipsoid"),
            ("scap_upward_rot", "upward rotation(+) of the scapula"),
            ("scap_winging", "winging (internal rotation) of the scapula")], "Seth et al. 2016"),
        ("glenohumeral", "scapula", "humerus", [
            ("gh_plane_of_elevation", "Y-X-Y sequence, 1st: plane of elevation"),
            ("gh_elevation", "Y-X-Y sequence, 2nd: elevation"),
            ("gh_axial_rot", "Y-X-Y sequence, 3rd: axial rotation, internal(+)")], "Wu et al. 2005"),
        ("elbow", "humerus", "ulna", [("elbow_flex", "flexion(+), humero-ulnar axis")], "Wu et al. 2005"),
        ("radioulnar", "ulna", "radius", [("forearm_pro", "pronation(+)/supination, radio-ulnar axis")],
         "Wu et al. 2005"),
        ("wrist", "radius", "hand", [("wrist_flex", "flexion(+)/extension"),
                                     ("wrist_dev", "ulnar(+)/radial deviation")], "Wu et al. 2005"),
        ("hip", "pelvis", "femur", [("hip_flex", "flexion(+)/extension, medio-lateral axis"),
                                    ("hip_add", "adduction(+)/abduction, floating axis"),
                                    ("hip_rot", "internal(+)/external rotation, femoral axis")], "Wu et al. 2002"),
        ("knee", "femur", "tibia", [("knee_flex", "flexion(+); translations coupled to flexion")],
         "Delp et al. 1990"),
        ("ankle", "tibia", "talus", [("ankle_dorsi", "dorsiflexion(+)/plantarflexion")], "Wu et al. 2002"),
        ("subtalar", "talus", "calcaneus", [("subtalar_inv", "inversion(+)/eversion")], "Wu et al. 2002"),
        ("mtp", "calcaneus", "toes", [("mtp_ext", "extension(+) of the metatarsophalangeal joints")],
         "Wu et al. 2002"),
    ]
    out = []
    for joint, parent, seg, dofs, src in rows:
        for n, axis in dofs:
            out.append(Dof(n + s, joint + s, parent + s if parent not in _CENTRAL else parent, seg + s,
                           "rotation", axis, src, coupled_translations=(joint == "knee")))
    return out


DOFS = tuple(_central() + _sided("L") + _sided("R"))
DOF_NAMES = frozenset(d.name for d in DOFS)


@dataclass(frozen=True)
class Site:
    name: str
    segment: str
    description: str


def _sites():
    out = [
        Site("sacrum", "pelvis", "posterior sacrum; contact on a bench or the floor"),
        Site("upper_back", "thorax", "posterior thorax at the scapular spines; bench / floor contact"),
        Site("mid_back", "thorax", "posterior thorax below the shoulder blades, one line across; the edge of a bench it pivots on"),
        Site("occiput", "head", "back of the head; floor contact when supine"),
        Site("ischia", "pelvis", "sitting bones (both ischial tuberosities); contact on a seat"),
        # where a barbell rests (table bar_places); on the upper back it is the high bar
        Site("front_shoulders", "thorax", "front of both shoulders, by the throat; a bar in a front rack"),
        Site("rear_shoulders", "thorax", "back of both shoulders, under the scapular spines; a low bar"),
        Site("hip_crease", "pelvis", "front of the pelvis, in the crease of the hips; a bar in a bridge or hip thrust"),
    ]
    for side in SIDES:
        out += [
            Site(f"palm_center.{side}", f"hand.{side}", "centre of the palm; what touches a grip or the floor"),
            Site(f"grip_axis.{side}", f"hand.{side}", "axis of a closed power grip, through palm_center"),
            Site(f"sole.{side}", f"calcaneus.{side}", "centre of the plantar surface of the foot"),
            Site(f"heel.{side}", f"calcaneus.{side}", "plantar point under the calcaneus"),
            Site(f"mt1_head.{side}", f"calcaneus.{side}", "plantar point under the 1st metatarsal head"),
            Site(f"mt5_head.{side}", f"calcaneus.{side}", "plantar point under the 5th metatarsal head"),
            Site(f"toe_tip.{side}", f"toes.{side}", "tip of the toes; pivot in a plank"),
            Site(f"elbow_crook.{side}", f"ulna.{side}", "crook of the elbow; a bar in a Zercher hold"),
        ]
    # sites defined by data (model_geometry contact_sites: knees, forearms, front, sides and back of the
    # body, the forefoot)
    for name, e in contact_sites().items():
        for suffix in ([f".{s}" for s in SIDES] if e["sided"] else [""]):
            out.append(Site(name + suffix, e["segment"] + suffix, e["description"]))
    for name, e in special_sites().items():
        for suffix in ([f".{s}" for s in SIDES] if e["sided"] else [""]):
            out.append(Site(name + suffix, e["segment"] + ("" if e["segment"] in _CENTRAL else suffix), e["description"]))
    # the sites an arm rests on (table arm_supports)
    for name, e in arm_sites().items():
        out += [Site(f"{name}.{side}", f"{e['segment']}.{side}", e["description"]) for side in SIDES if name not in contact_sites()]
    return {s.name: s for s in out}


def special_sites() -> dict:
    """The contact sites only machines (table machines) and the supports of table supports need: name (no side) -> entry. A
    site both use, the lower leg's front and back, is defined once, in supports."""
    from titere_motion import tables
    return {**tables.load("machines")["sites"]["sites"], **tables.load("supports")["sites"]["sites"]}


def arm_sites() -> dict:
    """The sites an arm rests on (table arm_supports)."""
    from titere_motion import tables
    return tables.load("arm_supports")["contact_sites"]["sites"]


def contact_sites() -> dict:
    """The contact sites model_geometry defines by landmarks: name (no side) -> entry."""
    from titere_motion import tables
    return tables.load("model_geometry")["contact_sites"]["sites"]


SITES = _sites()


def is_site(name: str) -> bool:
    return name in SITES


# Keypose target vocabulary. Angles in anatomical degrees, distances as a fraction of
# stature H. A name may carry a side suffix (.L / .R); without one it applies to both.
MEASURES = {
    "trunk_incl": {"unit": "deg", "description": "thorax long axis vs vertical, sagittal; + leaning forward"},
    "shin_incl": {"unit": "deg", "description": "tibia vs vertical, sagittal; + knee ahead of ankle"},
    "body_incl": {"unit": "deg", "description": "ankle-shoulder line vs horizontal (planks, bridges)"},
    "forearm_incl": {"unit": "deg", "description": "forearm (elbow to wrist) vs the upward vertical, 3-D; 0 pointing up, 180 down",
                     "range": [0, 180]},
    "pelvis_tilt": {"unit": "deg", "description": "pelvis anterior(+) tilt vs standing neutral"},
    "lumbar_flex": {"unit": "deg", "description": "lumbar flexion(+)/extension vs standing neutral"},
    "thoracic_flex": {"unit": "deg", "description": "thoracic flexion(+)/extension vs standing neutral"},
    "cervical_flex": {"unit": "deg", "description": "cervical flexion(+)/extension vs neutral"},
    "hip_flex": {"unit": "deg", "description": "hip flexion(+)/extension"},
    "hip_ext": {"unit": "deg", "description": "hip extension(+)/flexion; the negation of hip_flex"},
    "hip_abd": {"unit": "deg", "description": "hip abduction(+)/adduction"},
    "knee_flex": {"unit": "deg", "description": "knee flexion(+); negative is hyperextension"},
    "knee_valgus": {"unit": "deg", "description": "frontal-plane knee valgus(+) angle"},
    "knee_over_foot": {"unit": "deg", "description": "shank out of the vertical plane through the foot's direction; "
                                                     "+ knee medial"},
    "ankle_dorsi": {"unit": "deg", "description": "ankle dorsiflexion(+)/plantarflexion"},
    "mtp_ext": {"unit": "deg", "description": "toe extension(+) at the MTP joints"},
    "shoulder_flex": {"unit": "deg", "description": "humerothoracic elevation in the sagittal plane(+)"},
    "shoulder_ext": {"unit": "deg", "description": "humerothoracic extension(+); the negation of shoulder_flex"},
    "shoulder_abd": {"unit": "deg", "description": "humerothoracic elevation angle in its plane of elevation"},
    "shoulder_plane": {"unit": "deg", "description": "plane of elevation: 0 frontal (abduction), 90 sagittal (flexion)"},
    "shoulder_rot": {"unit": "deg", "description": "humeral external(+)/internal rotation"},
    "scap_elev": {"unit": "deg", "description": "scapular elevation(+) vs rest"},
    "scap_retract": {"unit": "deg", "description": "scapular retraction(+) vs rest"},
    "elbow_flex": {"unit": "deg", "description": "elbow flexion(+); negative is hyperextension"},
    "forearm_pro": {"unit": "deg", "description": "pronation(+)/supination(-) from thumb-up neutral"},
    "wrist_flex": {"unit": "deg", "description": "wrist flexion(+)/extension(-)"},
    "wrist_ext": {"unit": "deg", "description": "wrist extension(+); the negation of wrist_flex"},
    "wrist_ulnar_dev": {"unit": "deg", "description": "ulnar(+)/radial(-) deviation"},
    "hip_rot": {"unit": "deg", "description": "hip internal(+)/external rotation about the femoral axis"},
    "lumbar_lat_bend": {"unit": "deg", "description": "lumbar lateral bending, + toward the subject's left"},
    "lumbar_axial_rot": {"unit": "deg", "description": "lumbar axial rotation, + toward the subject's left"},
    "subtalar_inv": {"unit": "deg", "description": "foot inversion(+)/eversion about the antero-posterior axis"},
    "thoracic_lat_bend": {"unit": "deg", "description": "thoracic lateral bending, + toward the subject's left"},
    "thoracic_axial_rot": {"unit": "deg", "description": "thoracic axial rotation, + toward the subject's left"},
    "cervical_lat_bend": {"unit": "deg", "description": "neck lateral bending, + toward the subject's left"},
    "cervical_axial_rot": {"unit": "deg", "description": "neck axial rotation, + toward the subject's left"},
    "hip_height": {"unit": "H", "description": "hip joint centre height above the support surface"},
    "chest_clearance": {"unit": "H", "description": "gap between sternum and floor"},
}

# Measures judged only when a spec's targets name them (the Estudio's editable joints that no
# older target used, and the upper back). They equal the model's own DOFs, so the gates' range for them is the model's
# end stop (model_geometry joint_ranges); the tables, and with them every motion_key, stay as they
# were, and a motion that never targets them is measured, judged and exported exactly as before.
def flexed_only(names) -> tuple:
    """The sides ("L", "R") whose arm the target names give a shoulder flexion (or extension) and neither its
    elevation nor its plane: that angle lies in the sagittal plane of the trunk and does not see how far out to
    the side the arm goes."""
    out = []
    for s in ("L", "R"):
        own = {measure_of(n) for n in names if n[-2:] not in (".L", ".R") or n[-1] == s}
        if own & {"shoulder_flex", "shoulder_ext"} and not own & {"shoulder_abd", "shoulder_plane"}:
            out.append(s)
    return tuple(out)


def flexed_between(targets: dict, a: str, b: str) -> tuple:
    """The sides whose arm is given by its flexion alone from keypose ``a`` to ``b`` (the same one for a hold):
    ``targets`` (keypose -> its target names) say no more of it in either of the two, or in any keypose at all."""
    whole = flexed_only({n for t in targets.values() for n in t})
    here = set(flexed_only(set(targets.get(a, ())))) & set(flexed_only(set(targets.get(b, ()))))
    return tuple(s for s in ("L", "R") if s in whole or s in here)


SPINE_TURNS = ("lumbar_lat_bend", "lumbar_axial_rot", "thoracic_lat_bend", "thoracic_axial_rot",
               "cervical_lat_bend", "cervical_axial_rot")

# Where a contact site is, as a measure in H: <site>_height above the floor, <site>_forward (-Y) of the
# world origin and <site>_lateral, away from the midline toward the site's own side (toward the
# subject's left for a central site): sole_height.L, palm_center_forward.R, upper_back_height. Opt-in.
SITE_AXES = {"height": "above the floor", "forward": "ahead of the world origin (-Y)",
             "lateral": "from the midline toward its own side (a central site: toward the left)"}
SITE_MEASURES = {f"{name}_{axis}": (name, axis) for name in dict.fromkeys(s.split(".")[0] for s in SITES)
                 for axis in SITE_AXES}
MEASURES.update({k: {"unit": "H", "description": f"{name} {SITE_AXES[axis]}"}
                 for k, (name, axis) in SITE_MEASURES.items()})

OPT_IN_MEASURES = frozenset({"hip_rot", "subtalar_inv", "thoracic_flex", *SPINE_TURNS, *SITE_MEASURES})
UNSIDED_MEASURES = frozenset({"trunk_incl", "pelvis_tilt", "lumbar_flex", "cervical_flex", "body_incl",
                              "thoracic_flex", *SPINE_TURNS,
                              *(k for k, (name, _) in SITE_MEASURES.items() if name in SITES)})

PROP_TARGET = re.compile(r"^prop\.([a-z][a-z0-9_]*)\.(x|y|z|tilt)$")
_SIDED_MEASURE = re.compile(r"^([a-z][a-z0-9_]*)\.(L|R)$")


def measure_of(target: str):
    """'knee_flex.L' -> 'knee_flex'; unknown names -> None (prop targets handled separately)."""
    m = _SIDED_MEASURE.match(target)
    base = m.group(1) if m else target
    return base if base in MEASURES else None


def targeted_opt_in(targets_by_keypose) -> frozenset:
    """The opt-in measures named by keypose targets ({kp: {name: ...}})."""
    out = set()
    for tg in targets_by_keypose.values():
        for name in tg:
            base = measure_of(name)
            if base in OPT_IN_MEASURES:
                out.add(base)
    return frozenset(out)


# The shoulder-blade set: a transition whose two keyposes both bound one of these measures (a
# min or a max) keeps every scapulothoracic DOF within the envelope of its two keyposes' values on
# its frames (solver rows and the targets gate), so the blades stay where the keyposes set them
# instead of swinging to a joint limit mid-transition and back.
SCAPULA_SET_MEASURES = ("scap_retract", "scap_elev")
SCAPULA_DOFS = ("scap_abduction", "scap_elevation", "scap_upward_rot", "scap_winging")


def sets_blades(targets: dict) -> bool:
    """Whether a keypose's targets ({name: Target or {min, max, ...}}) bound the shoulder-blade set."""
    for name in SCAPULA_SET_MEASURES:
        for key in (name, f"{name}.L", f"{name}.R"):
            t = targets.get(key)
            if t is None:
                continue
            lo, hi = (t.get("min"), t.get("max")) if isinstance(t, dict) else (t.lo, t.hi)
            if lo is not None or hi is not None:
                return True
    return False
