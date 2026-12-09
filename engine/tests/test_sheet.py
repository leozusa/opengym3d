"""Stick-figure contact sheet: deterministic PNG, eight frames with the keyposes, front and side."""

import os
import struct
import subprocess
import sys
import zlib

import numpy as np

from conftest import ENGINE, EXAMPLES
from titere_motion import sheet
from titere_motion.motion import load

MOTION = EXAMPLES / "motions" / "squat_male.json"


def decode(png: bytes) -> np.ndarray:
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, w, h = 8, b"", None, None
    while pos < len(png):
        n, tag = struct.unpack(">I4s", png[pos:pos + 8])
        data = png[pos + 8:pos + 8 + n]
        assert zlib.crc32(tag + data) & 0xFFFFFFFF == struct.unpack(">I", png[pos + 8 + n:pos + 12 + n])[0]
        if tag == b"IHDR":
            w, h, depth, ctype = struct.unpack(">IIBB", data[:10])
            assert (depth, ctype) == (8, 2)
        elif tag == b"IDAT":
            idat += data
        pos += 12 + n
    raw = zlib.decompress(idat)
    rows = np.frombuffer(raw, np.uint8).reshape(h, 1 + 3 * w)
    assert (rows[:, 0] == 0).all()                       # filter type none on every row
    return rows[:, 1:].reshape(h, w, 3)


def test_frames_are_eight_with_frame_zero_and_every_keypose():
    mo = load(MOTION)
    fr = sheet.select_frames(mo)
    assert len(fr) == 8 and fr == sorted(set(fr)) and fr[0] == 0
    for ph in mo.phases:
        if ph.name != "hold":
            assert ph.frames[1] in fr


def test_the_sheet_is_deterministic_and_draws_both_views():
    mo = load(MOTION)
    a, b = sheet.render(mo), sheet.render(load(MOTION))
    assert a == b
    img = decode(a)
    assert img.shape == (sheet.HEADER_H + 2 * sheet.PANEL_H, sheet.ROW_LABEL_W + 8 * sheet.PANEL_W, 3)
    for row in range(2):
        y0 = sheet.HEADER_H + row * sheet.PANEL_H
        for col in range(8):
            x0 = sheet.ROW_LABEL_W + col * sheet.PANEL_W
            panel = img[y0:y0 + sheet.PANEL_H, x0 + 2:x0 + sheet.PANEL_W - 2]
            # front: both sides; side (camera on the subject's right): the near side may hide the far one
            colours = (sheet.LEFT, sheet.RIGHT) if row == 0 else (sheet.RIGHT,)
            for colour in colours + (sheet.MID, sheet.FLOOR, sheet.CONTACT):
                assert (panel == colour).all(axis=2).any(), (row, col, colour)


def test_cli_writes_the_png_with_chosen_frames(tmp_path):
    out = tmp_path / "s.png"
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    r = subprocess.run([sys.executable, "-m", "titere_motion", "sheet", str(MOTION), "--out", str(out),
                        "--frames", "0,10"], capture_output=True, text=True, cwd=ENGINE, env=env)
    assert r.returncode == 0, r.stderr
    img = decode(out.read_bytes())
    assert img.shape[1] == sheet.ROW_LABEL_W + 2 * sheet.PANEL_W
    r = subprocess.run([sys.executable, "-m", "titere_motion", "sheet", str(tmp_path / "nope.json"), "--out",
                        str(out)], capture_output=True, text=True, cwd=ENGINE, env=env)
    assert r.returncode == 1 and "Traceback" not in r.stderr


def test_views_and_panel_size_choose_the_layout():
    mo = load(MOTION)
    one = decode(sheet.render(mo, [0, 10, 20], views=["side"], panel=300))
    assert one.shape == (sheet.HEADER_H + 300, sheet.ROW_LABEL_W + 3 * 300, 3)
    both = decode(sheet.render(mo, [5], views=["front", "side"], panel=200))
    assert both.shape == (sheet.HEADER_H + 2 * 200, sheet.ROW_LABEL_W + 200, 3)
    # the default layout is unchanged
    assert sheet.render(mo, [0, 10]) == sheet.render(mo, [0, 10], views=["front", "side"], panel=None)


def test_bad_frames_views_and_panel_are_rejected():
    import pytest
    mo = load(MOTION)
    with pytest.raises(ValueError, match="frames outside"):
        sheet.render(mo, [mo.n])
    with pytest.raises(ValueError, match="views"):
        sheet.render(mo, [0], views=["top"])
    with pytest.raises(ValueError, match="views"):
        sheet.render(mo, [0], views=[])
    with pytest.raises(ValueError, match="panel"):
        sheet.render(mo, [0], panel=5000)


def test_cli_views_and_panel(tmp_path):
    out = tmp_path / "v.png"
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    r = subprocess.run([sys.executable, "-m", "titere_motion", "sheet", str(MOTION), "--out", str(out),
                        "--frames", "3", "--views", "front", "--panel", "256"],
                       capture_output=True, text=True, cwd=ENGINE, env=env)
    assert r.returncode == 0, r.stderr
    assert decode(out.read_bytes()).shape == (sheet.HEADER_H + 256, sheet.ROW_LABEL_W + 256, 3)
    r = subprocess.run([sys.executable, "-m", "titere_motion", "sheet", str(MOTION), "--out", str(out),
                        "--views", "top"], capture_output=True, text=True, cwd=ENGINE, env=env)
    assert r.returncode == 1 and "Traceback" not in r.stderr
