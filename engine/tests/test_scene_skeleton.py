"""The skeleton block of a scene bundle: a viewer can pose the body from hinge angles alone, and the
editable joints, their ranges and windows come out in the order the Estudio cycles them."""

import copy
import json
import subprocess
import sys

import jsonschema
import numpy as np
import pytest

import handbuilt as hb
from conftest import ENGINE, EXAMPLES
from titere_motion import compile as compile_mod
from titere_motion import scene as scene_mod
from titere_motion import skeleton, tables
from titere_motion.gates import Context, rom, targets
from titere_motion.motion import dumps, format as motion_format, loads
from titere_motion.paths import SCHEMA_DIR
from titere_motion.scene import dumps_scene, export_scene
from test_semantics import errs, full

HANG = EXAMPLES / "motions" / "hang_female.json"


@pytest.fixture(scope="module")
def pushup_male():
    return compile_mod.compile_target("example_pushup", "male").motion


@pytest.fixture(scope="module")
def hang():
    return motion_format.load(HANG)


# ---- a pure-numpy forward kinematics over the bundle's skeleton ------------------------------

def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qrot(q, v):
    w, u = q[0], np.asarray(q[1:])
    v = np.asarray(v, float)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def qaxis(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    h = np.radians(deg) / 2.0
    return np.concatenate([[np.cos(h)], np.sin(h) * a])


def fk(sk, joints_row, root_pos, root_quat):
    """world (position, quaternion) of every body: bodies come parents first, hinges in listed order."""
    hinges = [j for j in sk["joints"] if not j.get("virtual")]
    by_body = {}
    for j, ang in zip(hinges, joints_row):
        by_body.setdefault(j["body"], []).append((j, ang))
    out = {}
    for b in sk["bodies"]:
        if b["parent"] is None:
            pos, quat = np.asarray(root_pos, float), np.asarray(root_quat, float)
            quat = quat / np.linalg.norm(quat)
        else:
            pp, pq = out[b["parent"]]
            pos, quat = pp + qrot(pq, b["pos"]), qmul(pq, b["quat"])
        for j, ang in by_body.get(b["name"], []):
            anchor = pos + qrot(quat, j["pos"])
            quat = qmul(quat, qaxis(j["axis"], ang))
            pos = anchor - qrot(quat, j["pos"])
        out[b["name"]] = (pos, quat)
    return out


@pytest.mark.parametrize("which", ["pushup", "hang"])
def test_fk_from_skeleton_reproduces_frames(which, pushup_male, hang):
    mo = pushup_male if which == "pushup" else hang
    sc = json.loads(dumps_scene(export_scene(mo)))
    sk, fr = sc["skeleton"], sc["frames"]
    assert len(fr["joints"]) == len(fr["root"]["pos"]) == len(fr["root"]["quat"]) == mo.n
    ctx = Context(mo)
    body_geoms = {g["id"]: g for g in sc["skeleton"]["geoms"]}
    assert body_geoms and {g["id"] for g in sc["geoms"] if g["role"] == "body"} == set(body_geoms)
    for i in sorted({int(x) for x in np.linspace(0, mo.n - 1, 10)}):
        world = fk(sk, fr["joints"][i], fr["root"]["pos"][i], fr["root"]["quat"][i])
        d = ctx.data(i)
        for gid, g in body_geoms.items():
            p, q = world[g["body"]]
            got = p + qrot(q, g["pos"])
            assert np.abs(got - d.geom_xpos[gid]).max() < 1e-4, (which, i, g["body"])


def test_skeleton_tree_is_parents_first_and_prop_free(hang):
    sk = export_scene(hang)["skeleton"]
    seen = set()
    for b in sk["bodies"]:
        assert b["parent"] is None or b["parent"] in seen
        seen.add(b["name"])
    assert [b["name"] for b in sk["bodies"] if b["parent"] is None] == ["pelvis"]
    assert not any(n.startswith("prop.") for n in seen)
    hinges = [j["dof"] for j in sk["joints"] if not j.get("virtual")]
    assert len(hinges) == 45 and len(set(hinges)) == 45


# ---- editable joints ------------------------------------------------------------------------

CYCLE = {
    "hip": ["hip_flex", "hip_add", "hip_rot"],
    "knee": ["knee_flex"],
    "ankle": ["ankle_dorsi", "subtalar_inv"],
    "shoulder": ["shoulder_flex", "shoulder_abd", "shoulder_rot"],
    "elbow": ["elbow_flex"],
    "wrist": ["forearm_pro", "wrist_flex", "wrist_dev"],
}


def test_editable_groups_follow_cycle_order(hang):
    ed = export_scene(hang)["skeleton"]["editable"]
    want = {"lumbar": ["lumbar_flex", "lumbar_lat_bend", "lumbar_axial_rot"]}
    for g, dofs in CYCLE.items():
        for s in ("L", "R"):
            want[f"{g}.{s}"] = [f"{d}.{s}" for d in dofs]
    assert ed == want


def test_every_editable_dof_has_measure_range_and_plane(hang):
    sk = export_scene(hang)["skeleton"]
    joints = {j["dof"]: j for j in sk["joints"]}
    planes = {"sag", "fro", "tra"}
    for group, dofs in sk["editable"].items():
        for d in dofs:
            j = joints[d]
            assert j["measure"] in skeleton.MEASURES or skeleton.measure_of(j["measure"]), d
            assert j["plane"] in planes and j["range"][0] < j["range"][1], d
            assert abs(np.linalg.norm(j["axis"]) - 1.0) < 1e-9
    planes_of = {d: joints[d]["plane"] for ds in sk["editable"].values() for d in ds}
    assert planes_of["hip_flex.L"] == "sag" and planes_of["hip_add.L"] == "fro" and planes_of["hip_rot.R"] == "tra"
    assert planes_of["lumbar_lat_bend"] == "fro" and planes_of["subtalar_inv.L"] == "fro"
    assert joints["hip_add.L"]["measure"] == "hip_abd.L" and joints["hip_add.L"]["sign"] == -1
    assert joints["hip_rot.L"]["measure"] == "hip_rot.L" and joints["lumbar_lat_bend"]["measure"] == "lumbar_lat_bend"


def test_the_wrist_is_one_handle_drawn_at_the_wrist(hang):
    """Forearm rotation, flexion and deviation cycle on one handle; each is in one group only (a control of
    two joints has no one name), and the forearm's turn, whose axis runs from the elbow, is drawn at the wrist."""
    sk = export_scene(hang)["skeleton"]
    joints = {j["dof"]: j for j in sk["joints"]}
    all_ = [d for ds in sk["editable"].values() for d in ds]
    assert len(all_) == len(set(all_))
    for s in ("L", "R"):
        pro, flex, dev = (joints[f"{d}.{s}"] for d in CYCLE["wrist"])
        assert pro["at"] == f"wrist_flex.{s}" and "at" not in flex and "at" not in dev
        assert (pro["plane"], flex["plane"], dev["plane"]) == ("tra", "sag", "fro")
        assert (pro["range"], flex["range"], dev["range"]) == ([-80.0, 80.0], [-70.0, 80.0], [-20.0, 30.0])
        assert dev["measure"] == f"wrist_ulnar_dev.{s}" and dev["sign"] == 1


def test_the_wrists_have_windows_by_what_the_palm_does(hang, pushup_male):
    held = export_scene(hang)["skeleton"]["windows"]
    for kp in held.values():
        assert kp["wrist_flex.L"] == [-30, 5] and kp["wrist_ulnar_dev.R"] == [-10, 15] and kp["forearm_pro.L"] == [50, 80]
    flat = export_scene(pushup_male)["skeleton"]["windows"]["top"]
    assert flat["wrist_flex.L"] == [-95, -60] and "forearm_pro.L" not in flat
    ring = {j["dof"]: j["range"] for j in export_scene(pushup_male)["skeleton"]["joints"]}
    assert ring["wrist_flex.L"] == ring["wrist_flex.R"] == [-95.0, 80.0]           # a flat palm bends it further back


def test_no_range_no_edit():
    joints = [{"dof": "hip_flex.L", "measure": "hip_flex.L", "range": [-30, 120]},
              {"dof": "hip_add.L", "measure": "hip_abd.L", "range": None},
              {"dof": "hip_rot.L", "measure": None, "range": [-45, 45]},
              {"dof": "knee_flex.L", "measure": "knee_flex.L", "range": [-5, 150]}]
    ed = scene_mod.editable_groups(joints)
    assert ed["hip.L"] == ["hip_flex.L"] and ed["knee.L"] == ["knee_flex.L"]
    assert "ankle.L" not in ed and "lumbar" not in ed


def test_windows_are_per_keypose_and_measure(pushup_male):
    w = export_scene(pushup_male)["skeleton"]["windows"]
    assert w and all(isinstance(v, list) and len(v) == 2 and v[0] <= v[1]
                     for kp in w.values() for v in kp.values())
    assert w["top"]["elbow_flex"] == [-5, 20]


# ---- new measures ---------------------------------------------------------------------------

NEW = ("hip_rot", "lumbar_lat_bend", "lumbar_axial_rot", "subtalar_inv")


def test_new_measures_are_declared_in_degrees():
    for m in NEW:
        assert skeleton.MEASURES[m]["unit"] == "deg" and m in skeleton.OPT_IN_MEASURES
    assert skeleton.measure_of("hip_rot.L") == "hip_rot" and skeleton.measure_of("lumbar_lat_bend") == "lumbar_lat_bend"


def test_thoracic_flexion_can_be_bounded_and_stays_out_of_motions_that_do_not_ask(hang):
    # a spec can bound the upper back (F1c: the overhead press rounded it to 20 deg, the bridge 24)
    doc = full()
    doc["keyposes"]["bottom"]["targets"]["thoracic_flex"] = {"min": -5, "max": 5}
    assert errs(doc) == []
    doc["keyposes"]["bottom"]["targets"]["thoracic_flex"] = {"v": 60}
    assert "keypose 'bottom': thoracic_flex v 60 is outside the anatomical limit [-25, 45] deg" in errs(doc)
    assert "thoracic_flex" in skeleton.OPT_IN_MEASURES and "thoracic_flex" in skeleton.UNSIDED_MEASURES
    # not an Estudio handle, and the exported scene does not change
    joints = {j["dof"]: j for j in export_scene(hang)["skeleton"]["joints"]}
    assert joints["thoracic_flex"]["measure"] is None


def test_new_measures_accept_targets_and_gate():
    doc = full()
    doc["keyposes"]["bottom"]["targets"].update(
        {"hip_rot": {"v": 20}, "lumbar_lat_bend": {"v": 10}, "subtalar_inv": {"min": 0, "max": 10}})
    assert errs(doc) == []
    doc["keyposes"]["bottom"]["targets"]["hip_rot"] = {"v": 60}
    assert "keypose 'bottom': hip_rot v 60 is outside the anatomical limit [-45, 45] deg" in errs(doc)
    # an unbounded name stays rejected
    doc = full()
    doc["keyposes"]["bottom"]["targets"]["lumbar_twist"] = 3
    assert any("unknown target" in e for e in errs(doc))

    mo = loads(dumps(hb.squat("male")))
    frames = mo.keypose_frames()["bottom"]
    mo.joints = {k: list(v) for k, v in mo.joints.items()}
    for i in range(mo.n):
        mo.joints["hip_rot.L"][i] = 12.0
        mo.joints["lumbar_lat_bend"][i] = -7.0
        mo.joints["subtalar_inv.R"][i] = 5.0
    mo.targets = {"bottom": {"hip_rot": {"unit": "deg", "v": 12.0},
                             "lumbar_lat_bend": {"unit": "deg", "v": -7.0},
                             "subtalar_inv": {"unit": "deg", "max": 8.0}}}
    ctx = Context(mo)
    g = targets.run(ctx)["checks"]
    assert g["bottom.lumbar_lat_bend"]["status"] == "PASS" and g["bottom.subtalar_inv"]["status"] == "PASS"
    # hip_rot is on both sides: L is 12, R is 0, so a value of 12 fails on the right leg
    assert g["bottom.hip_rot"]["status"] == "FAIL"
    mo.targets["bottom"]["hip_rot"] = {"unit": "deg", "v": 12.0, "w": 0.5}
    assert targets.run(Context(mo))["checks"]["bottom.hip_rot"]["status"] == "WARN"
    assert frames


def test_new_measures_are_judged_by_the_rom_gate_only_when_targeted():
    base = hb.standing("male")
    judged = {k.split(".", 1)[1].split(".")[0] for k in rom.run(Context(base))["checks"] if k.startswith("anatomical.")}
    assert not judged & set(NEW)
    mo = loads(dumps(base))
    mo.targets = {mo.phases[0].keypose: {"hip_rot": {"unit": "deg", "v": 0.0}}}
    chk = rom.run(Context(mo))["checks"]
    assert chk["anatomical.hip_rot.L"]["threshold"]["min"] == -45 and chk["anatomical.hip_rot.R"]["threshold"]["max"] == 45
    assert "anatomical.lumbar_lat_bend" not in chk


def test_series_carry_targeted_new_measures(hang):
    mo = loads(dumps(hang))
    mo.targets = {mo.phases[0].keypose: {"hip_rot": {"unit": "deg", "v": 0.0}}}
    assert {"hip_rot.L", "hip_rot.R"} <= set(export_scene(mo)["series"])


def test_the_solver_reaches_a_new_measure_target(tmp_path):
    """hip_rot and subtalar_inv are measured, bounded and met by the solver when a spec targets them."""
    (tmp_path / "specs").mkdir()
    doc = json.loads((EXAMPLES / "specs" / "example_pushup.json").read_text())
    doc["keyposes"] = {"bottom": {"targets": {"hip_rot": {"v": 15}, "subtalar_inv": {"v": 5}}}}
    (tmp_path / "specs" / "example_pushup.json").write_text(json.dumps(doc))
    res = compile_mod.compile_target("example_pushup", "male", specs_dir=tmp_path)
    checks = res.qa["gates"]["targets"]["checks"]
    assert checks["bottom.hip_rot"]["status"] == "PASS" and checks["bottom.subtalar_inv"]["status"] == "PASS"
    sc = export_scene(res.motion)
    assert {"hip_rot.L", "hip_rot.R", "subtalar_inv.L"} <= set(sc["series"])
    assert abs(sc["series"]["hip_rot.L"]["values"][res.motion.keypose_frames()["bottom"][0]] - 15.0) <= 2.0


# ---- schema and determinism -----------------------------------------------------------------

def test_scene_with_skeleton_validates_and_requires_it(hang):
    schema = json.loads((SCHEMA_DIR / "titere.scene-1.schema.json").read_text())
    doc = json.loads(dumps_scene(export_scene(hang)))
    jsonschema.validate(doc, schema)
    bad = copy.deepcopy(doc)
    del bad["skeleton"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)
    bad = copy.deepcopy(doc)
    bad["skeleton"]["editable"]["hip.L"].append(7)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)
    bad = copy.deepcopy(doc)
    bad["frames"].pop("root")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)


CODE = ("import sys; from titere_motion.motion import format as f; from titere_motion.scene import "
        "export_scene, dumps_scene; open(sys.argv[1], 'w').write(dumps_scene(export_scene(f.load(sys.argv[2]))))")


def test_skeleton_bytes_identical_across_processes(tmp_path):
    outs = []
    for k in "ab":
        p = tmp_path / f"{k}.json"
        subprocess.run([sys.executable, "-c", CODE, str(p), str(HANG)], check=True, cwd=ENGINE)
        outs.append(p.read_bytes())
    assert outs[0] == outs[1]
    sk = json.loads(outs[0])["skeleton"]
    assert sk["bodies"][0]["pos"] == [round(v, 5) for v in sk["bodies"][0]["pos"]]


def test_skeleton_patches_place_every_body_contact_in_its_body(pushup_male):
    """skeleton.patches: the points of each contact site that sits on the body (not on a prop), in the
    frame of the body that carries them; forward kinematics of them reproduces the engine's world points."""
    sc = json.loads(dumps_scene(export_scene(pushup_male)))
    sk = sc["skeleton"]
    sites = {c["site"] for c in sc["contacts"]}
    assert sites and set(sk["patches"]) == sites
    assert {b["name"] for b in sk["bodies"]} >= {p["body"] for p in sk["patches"].values()}
    model = compile_mod.compile_target("example_pushup", "male").motion
    ctx = Context(model)
    d = ctx.data(10)
    row = sc["frames"]["joints"][10]
    root = sc["frames"]["root"]
    world = fk(sk, row, root["pos"][10], root["quat"][10])
    for site, p in sk["patches"].items():
        want = np.mean([ctx.model.world(d, b, pt) for b, pt in ctx.model.patch(site)], axis=0)
        pos, quat = world[p["body"]]
        got = np.mean([pos + qrot(quat, pt) for pt in p["points"]], axis=0)
        assert np.abs(got - want).max() < 1e-3, site
