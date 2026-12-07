"""Write the public example compiled motions (hand-built, not solved):

    uv run python examples/make_motions.py [out_dir]

squat_male.json    bodyweight squat, 3 s rep at 30 fps, feet flat; passes every gate
hang_female.json   60 kg barbell held at the thighs, pronated grip; passes every gate
lean_male.json     rigid lean past the toes; fails balance and is INFEASIBLE
"""

import sys
from pathlib import Path

import numpy as np

from titere_motion.model import build_model
from titere_motion.motion import Contact, Phase, compose, save

OUT = Path(__file__).resolve().parent / "motions"
SIDES = ("L", "R")


def both(**dofs):
    return {f"{k}.{s}": v for k, v in dofs.items() for s in SIDES}


def squat(prof="male", n=91):
    b = compose.Builder(build_model(prof))
    ks = compose.cosine(0.0, 1.0, n)
    for k in ks:
        j = both(hip_flex=105 * k, knee_flex=100 * k, ankle_dorsi=30 * k, gh_plane_of_elevation=90.0,
                 gh_axial_rot=-90.0, gh_elevation=40 * k, scap_upward_rot=20 * k)
        j["lumbar_flex"] = 10 * k
        b.add(j)
    mid = int(np.argmax(ks))
    return b.motion(contacts=compose.feet_contacts(n), symmetric=True, slug="example_squat",
                    families=["squat.barbell_back", "stance.standing"],
                    phases=[Phase("hold", "top", (0, 0)), Phase("to", "bottom", (1, mid)),
                            Phase("to", "top", (mid + 1, n - 1))])


def hang(prof="female", n=15):
    props = {"bar": {"kind": "barbell", "mass_kg": 60}}
    m = build_model(prof, props)
    b = compose.Builder(m)
    j = both(gh_plane_of_elevation=90.0, gh_axial_rot=-75.0, gh_elevation=12.0, forearm_pro=75.0)
    for _ in range(n):
        b.add(j, props={"bar": compose.bar_between_palms})
    contacts = compose.feet_contacts(n) + [Contact(f"palm_center.{s}", "prop.bar.shaft", "full", [(0, n - 1)])
                                           for s in SIDES]
    return b.motion(contacts=contacts, symmetric=True, slug="example_hang",
                    families=["hinge.barbell_floor", "stance.standing"],
                    bar_path={"kind": "vertical", "over": "midfoot"},
                    phases=[Phase("hold", "lockout", (0, n - 1))])


def lean(prof="male", n=10):
    b = compose.Builder(build_model(prof))
    for _ in range(n):
        b.add(both(ankle_dorsi=15.0))
    return b.motion(contacts=compose.feet_contacts(n), symmetric=True, slug="example_lean",
                    families=["stance.standing"])


def main(out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, mo in (("squat_male", squat()), ("hang_female", hang()), ("lean_male", lean())):
        save(mo, out / f"{name}.json")
        print(out / f"{name}.json")


if __name__ == "__main__":
    main(*sys.argv[1:])
