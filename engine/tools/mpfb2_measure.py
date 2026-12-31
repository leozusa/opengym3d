"""Measure an MPFB2 human for the canonical skeleton's calibration (run inside Blender).

    Blender --background --factory-startup --threads 6 \\
        --python engine/tools/mpfb2_measure.py -- --subject male \\
        --out engine/titere_motion/data/calibration/mpfb2_athlete.male.json

Builds the human with the MPFB2 add-on (enabled from the user's extensions, as installed by
Blender's extension manager: ``bl_ext.user_default.mpfb``): the base mesh with the macro
values of the subject (``SUBJECTS``), the default rig, the helper geometry (clothes cages,
joint cubes, eyes) removed and one level of Catmull-Clark subdivision, which is how the
renderer shows the skin. Then it measures the rest pose with
``titere_motion.calibration.landmarks`` (numpy only) and writes the JSON. The same Blender,
MPFB2 and macros give the same bytes.

Blender is not needed to rebuild the tables: ``python -m titere_motion.calibration fit``
reads the JSON this writes. This tool writes format 1 (the superseded set mpfb2@1). The format-2
measurement (anatomical facts, cross-section radii) is built without Blender from MPFB2's data
files (``python -m titere_motion.calibration measure``), and reproduces this tool's format-1
content to 0.01 mm (``tests/test_calibration_mesh.py``); ``SUBJECTS`` must stay the engine's
``calibration.mpfb2_mesh.SUBJECTS`` (tested).
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ENGINE = Path(__file__).resolve().parents[1]
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from titere_motion.calibration import landmarks  # noqa: E402

FORMAT = "titere.mpfb2-measurement/1"
ADDON = "bl_ext.user_default.mpfb"
HELPER_GROUPS = ("HelperGeometry", "JointCubes", "eye.L", "eye.R")
MACROS = ("gender", "age", "muscle", "weight", "height", "proportions", "cupsize", "firmness",
          "african", "asian", "caucasian")
# The athletic subjects the renderer draws: MPFB2 macro values (0..1); macros not listed keep
# MPFB2's defaults (recorded in the output).
SUBJECTS = {
    "male": {"gender": 1.0, "muscle": 0.95, "weight": 0.43, "proportions": 0.88},
    "female": {"gender": 0.0, "muscle": 0.80, "weight": 0.41, "proportions": 0.82},
}


def mpfb(suffix: str, attr: str):
    for name in list(sys.modules):
        if name.endswith(suffix):
            return getattr(importlib.import_module(name), attr)
    raise ImportError(f"MPFB2 module ending with {suffix} is not loaded (is the add-on installed?)")


def build(subject: str):
    bpy.ops.preferences.addon_enable(module=ADDON)
    human_service = mpfb("mpfb.services.humanservice", "HumanService")
    props = mpfb("mpfb.entities.objectproperties", "HumanObjectProperties")
    target_service = mpfb("mpfb.services.targetservice", "TargetService")
    mesh = human_service.create_human()
    for k, val in SUBJECTS[subject].items():
        props.set_value(k, val, entity_reference=mesh)
    target_service.reapply_macro_details(mesh)
    rig = human_service.add_builtin_rig(mesh, "default")
    bpy.context.view_layer.update()
    macros = {k: round(float(props.get_value(k, entity_reference=mesh)), 6) for k in MACROS}

    import bmesh
    kill = {g.index for g in mesh.vertex_groups if g.name in HELPER_GROUPS}
    doomed = [v.index for v in mesh.data.vertices if any(ge.group in kill for ge in v.groups)]
    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in doomed], context="VERTS")
    bm.to_mesh(mesh.data)
    bm.free()
    sub = mesh.modifiers.new("Smooth", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    sub.subdivision_type = "CATMULL_CLARK"
    bpy.context.view_layer.update()
    return mesh, rig, macros


def rest_skin(mesh) -> np.ndarray:
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    me = ev.to_mesh()
    mw = np.array(mesh.matrix_world)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    co = co.reshape(-1, 3)
    return co @ mw[:3, :3].T + mw[:3, 3]


def rest_bones(rig) -> dict:
    mw = np.array(rig.matrix_world)
    out = {}
    for b in rig.data.bones:
        h = mw[:3, :3] @ np.array(b.head_local) + mw[:3, 3]
        t = mw[:3, :3] @ np.array(b.tail_local) + mw[:3, 3]
        out[b.name] = (h, t)
    return out


def main(argv):
    ap = argparse.ArgumentParser(prog="mpfb2_measure")
    ap.add_argument("--subject", choices=sorted(SUBJECTS), required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    mesh, rig, macros = build(args.subject)
    skin = rest_skin(mesh)
    bones = rest_bones(rig)
    version = None
    manifest = Path(importlib.import_module(ADDON).__file__).parent / "blender_manifest.toml"
    for line in manifest.read_text().splitlines():
        if line.startswith("version"):
            version = line.split("=", 1)[1].strip().strip('"')
    doc = {
        "format": FORMAT,
        "subject": args.subject,
        "generator": {
            "blender": bpy.app.version_string,
            "mpfb": version,
            "steps": ["HumanService.create_human", "macros set, TargetService.reapply_macro_details",
                      "HumanService.add_builtin_rig default", "helper geometry removed: " + ", ".join(HELPER_GROUPS),
                      "Catmull-Clark subdivision, 1 level", "rest pose, evaluated mesh"],
            "macros_set": SUBJECTS[args.subject],
            "macros": macros,
            "licence": "MPFB2 assets (base mesh, targets, rig) are CC0; this file is own measurement data",
        },
        "frame": "Blender world, metres: +Z up, the subject faces -Y, its left is +X",
        "measurement": landmarks.measure(skin, bones),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="ascii")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
