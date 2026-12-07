"""Canonical skeleton: ISB conventions, world axes and DOF/site inventory (design 5.1)."""

import importlib.util
import sys

import pytest

from conftest import REPO
from titere_motion import skeleton


def _upstream_motion():
    sys.path.insert(0, str(REPO / "pipeline"))
    try:
        spec = importlib.util.spec_from_file_location("og3d_motion", REPO / "pipeline" / "motion.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.pop(0)


def test_world_axes_match_upstream_canonical_frame():
    m = _upstream_motion()
    left, forward, up = m.REST_BASIS
    assert skeleton.WORLD["left"] == tuple(left) == (1.0, 0.0, 0.0)
    assert skeleton.WORLD["forward"] == tuple(forward) == (0.0, -1.0, 0.0)
    assert skeleton.WORLD["up"] == tuple(up) == (0.0, 0.0, 1.0)


def test_rest_copy_matches_upstream_canonical_and_left_is_plus_x():
    m = _upstream_motion()
    assert skeleton.OPENGYM3D_V1_REST == m.CANONICAL
    for name, (head, tail) in skeleton.OPENGYM3D_V1_REST.items():
        if name.endswith(".L"):
            assert head[0] > 0 and tail[0] > 0, name


def test_every_upstream_bone_maps_to_a_canonical_segment():
    m = _upstream_motion()
    names = set(m.CANONICAL) | {n[:-2] + ".R" for n in m.CANONICAL if n.endswith(".L")}
    for bone in names:
        assert skeleton.OPENGYM3D_V1_TO_SEGMENT[bone] in skeleton.SEGMENTS, bone


def count(joint):
    return len([d for d in skeleton.DOFS if d.joint == joint])


@pytest.mark.parametrize("joint,n", [
    ("pelvis", 6), ("lumbar", 3), ("thoracic", 3), ("cervical", 3),
    ("scapulothoracic.L", 4), ("scapulothoracic.R", 4), ("glenohumeral.L", 3), ("glenohumeral.R", 3),
    ("elbow.L", 1), ("radioulnar.L", 1), ("wrist.L", 2),
    ("hip.L", 3), ("hip.R", 3), ("knee.L", 1), ("ankle.L", 1), ("subtalar.L", 1), ("mtp.L", 1),
])
def test_dof_counts_follow_section_5_1(joint, n):
    assert count(joint) == n


def test_spine_has_at_least_nine_dofs_and_total_is_51():
    spine = [d for d in skeleton.DOFS if d.joint in ("lumbar", "thoracic", "cervical")]
    assert len(spine) >= 9
    assert len(skeleton.DOFS) == 51


def test_knee_translations_are_coupled_to_flexion():
    knee = [d for d in skeleton.DOFS if d.joint == "knee.L"][0]
    assert knee.name == "knee_flex.L" and knee.coupled_translations


def test_dof_names_are_unique_and_sided_pairs_mirror():
    names = [d.name for d in skeleton.DOFS]
    assert len(names) == len(set(names))
    for n in names:
        if n.endswith(".L"):
            assert n[:-2] + ".R" in names


def test_rotational_dofs_have_isb_axes_and_sources():
    for d in skeleton.DOFS:
        assert d.kind in ("rotation", "translation")
        assert d.source, d.name
        assert d.segment in skeleton.SEGMENTS and d.parent in skeleton.SEGMENTS + ("ground",)


@pytest.mark.parametrize("site", ["palm_center", "grip_axis", "sole", "mt1_head", "mt5_head"])
def test_required_sites_exist_on_both_sides(site):
    for side in ("L", "R"):
        s = skeleton.SITES[f"{site}.{side}"]
        assert s.segment.endswith("." + side)


def test_site_names_parse():
    assert skeleton.is_site("palm_center.L")
    assert skeleton.is_site("sacrum")
    assert not skeleton.is_site("palm_center")      # sided sites need a side
    assert not skeleton.is_site("elbow_tip.L")
