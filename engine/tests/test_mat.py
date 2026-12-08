"""Exercise mat: a static support prop like the floor, raised by its thickness."""

import pytest

import handbuilt as hb
from titere_motion import report
from titere_motion.model import build_model

PROFILES = ("male", "female")


def test_mat_is_a_static_pad_with_its_top_at_the_body_origin():
    m = build_model("male", hb.MAT)
    p = m.props["mat"]
    assert p.kind == "mat" and not p.movable and p.mass_kg == 0.0 and set(p.geoms) == {"surface"}
    assert p.data["pad_width_m"] == 0.82 and p.data["pad_length_m"] == 2.05 and p.data["pad_height_m"] == 0.012
    assert m.mj.geom_size[p.geoms["surface"]].tolist() == pytest.approx([0.41, 1.025, 0.006])
    assert m.mj.geom_pos[p.geoms["surface"]].tolist() == pytest.approx([0.0, 0.0, -0.006])


def test_mat_needs_its_dimensions():
    with pytest.raises(ValueError, match="thickness_m"):
        build_model("male", {"mat": {"kind": "mat"}})


@pytest.mark.parametrize("prof", PROFILES)
def test_plank_on_a_mat_passes_every_gate_like_on_the_floor(prof):
    rep = report.evaluate(hb.plank_on_mat(prof))
    bad = {g: [k for k, c in r["checks"].items() if c["status"] == "FAIL"] for g, r in rep["gates"].items()}
    assert rep["qa_green"], bad
    rom = rep["gates"]["rom"]["checks"]
    assert rom["anatomical.wrist_ext.L"]["status"] == "PASS"      # the palm on the mat bears weight


def test_mat_three_centimetres_above_the_palms_fails_the_support():
    rep = report.evaluate(hb.plank_on_mat("male", lift=0.03))
    c = rep["gates"]["contact"]["checks"]["support.palm_center.L@prop.mat.surface"]
    assert c["status"] == "FAIL" and c["infeasible"]["priority"] == "P0"
