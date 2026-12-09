"""``python -m titere_motion edit``: structural edits as a JSON request/answer, for callers outside Python.

stdin: {"action": "add"|"remove"|"retime"|"dependents", "slug": ..., ...}
  add        {"frame": int, "fps": 30}                      -> ops that split a movement phase at that frame
  remove     {"keypose": name, "confirm": bool}              -> ops that drop an edit point
  retime     {"phases": [{"name", "dur"}], "base_phases": [{"name", "dur"}]}
                                                              -> ops for the new phase durations (seconds)
  dependents {"cids": [...]}                                  -> cids a revert of those would orphan
stdout: {"ops": [...], "keypose": name?, "warnings": [...]} | {"dependents": [...]}
        | {"error": message, "code": "invalid"|"stale"|"confirm"} (exit 1)

The ops are the partial ops of ``edit_ops`` ({"op", "path", "value"}); the caller adds base_rev,
source, author, ts and cid. ``base_phases`` is what the caller saw: when the resolved phases differ
(another correction landed first) the answer is "stale".
"""

import json
import re

from titere_motion import edit_ops, overlay, paths, resolve
from titere_motion.errors import MotionError, OverlayError

ROUND_S = 0.01
_SLUG = re.compile(r"^[a-z0-9_]+$")


def _fail(out, message, code="invalid"):
    json.dump({"error": message, "code": code}, out)
    out.write("\n")
    return 1


def _seconds(doc: dict) -> list[tuple[str, float]]:
    rep = float(doc["params"]["rep_duration"]["v"])
    return [(edit_ops._key(p), round(p["dur"] * rep, 2)) for p in doc["phases"]]


def _same(doc: dict, seen) -> bool:
    now = _seconds(doc)
    try:
        got = [(p["name"], round(float(p["dur"]), 2)) for p in seen]
    except (TypeError, KeyError, ValueError):
        return False
    return len(now) == len(got) and all(a[0] == b[0] and abs(a[1] - b[1]) <= 0.011 for a, b in zip(now, got))


def _next_name(doc: dict) -> str:
    n = 1
    while f"edit_{n}" in doc["keyposes"]:
        n += 1
    return f"edit_{n}"


def retime_to(doc: dict, phases) -> list[dict]:
    """Ops that move the boundaries so that phase durations (seconds, rounded to 0.01) become `phases`."""
    now = edit_ops._bounds(doc)
    rep = edit_ops._rep(doc)
    if not isinstance(phases, list) or len(phases) != len(doc["phases"]):
        raise OverlayError(f"expected {len(doc['phases'])} phases, got {len(phases) if isinstance(phases, list) else 'none'}")
    durs = []
    for want, have in zip(phases, doc["phases"]):
        if not isinstance(want, dict) or want.get("name") != edit_ops._key(have):
            raise OverlayError("the phases must keep their order and names")
        d = want.get("dur")
        if isinstance(d, bool) or not isinstance(d, (int, float)) or d <= 0:
            raise OverlayError("every phase needs a positive duration in seconds")
        durs.append(round(float(d), 2))
    total = round(sum(durs), 3)
    if abs(total - rep) > edit_ops.SUM_TOL_S:
        raise OverlayError(f"phase durations add up to {total:g} s, the rep lasts {rep:g} s")
    work, out, t = doc, [], 0.0
    for i in range(len(durs) - 1):
        t = round(t + durs[i], 2)
        if abs(t - now[i][1]) > 0.0049:
            ops = edit_ops.retime(work, i, t)
            work = edit_ops.apply_to_doc(work, ops)
            out = ops          # each retime writes the whole /phases list: the last one carries every move
    if not out:
        raise OverlayError("the timing did not change")
    return out


def run(specs_dir, raw: str, out) -> int:
    try:
        req = json.loads(raw)
    except json.JSONDecodeError:
        return _fail(out, "the request is not valid JSON")
    if not isinstance(req, dict) or not isinstance(req.get("slug"), str) or not _SLUG.match(req["slug"]):
        return _fail(out, "the request needs a slug")
    action = req.get("action")
    try:
        roots = paths.discover(specs_dir)
        res = resolve.resolve_slug(req["slug"], roots)
        doc = res.doc
        if action == "dependents":
            cids = req.get("cids")
            if not isinstance(cids, list) or not all(isinstance(c, str) for c in cids):
                return _fail(out, "cids must be a list of strings")
            root = res.root or roots[0]
            ops = overlay.load(root.overlay_file(req["slug"])) if root.overlay_file(req["slug"]).is_file() else []
            json.dump({"dependents": edit_ops.dependent_cids(ops, cids)}, out)
            out.write("\n")
            return 0
        seen = req.get("base_phases")
        if seen is not None and not _same(doc, seen):
            return _fail(out, "the timing changed since it was loaded", "stale")
        answer = {}
        if action == "add":
            frame, fps = req.get("frame"), req.get("fps", 30)
            if isinstance(frame, bool) or not isinstance(frame, int):
                return _fail(out, "frame must be an integer")
            name = _next_name(doc)
            ops = edit_ops.insert_keypose(doc, frame / float(fps), name)
            answer["keypose"] = name
        elif action == "remove":
            name = req.get("keypose")
            confirm = req.get("confirm") is True
            ops = edit_ops.remove_keypose(doc, name, confirm, res.provenance)
            answer["keypose"] = name
        elif action == "retime":
            ops = retime_to(doc, req.get("phases"))
        else:
            return _fail(out, f"unknown action {action!r}")
        rep = edit_ops.check_ops(doc, ops)
        if rep.errors:
            return _fail(out, "; ".join(str(e) for e in rep.errors[:3]))
        answer["ops"] = ops
        answer["warnings"] = edit_ops.tempo_warnings(doc, ops)
        json.dump(answer, out)
        out.write("\n")
        return 0
    except (MotionError, FileNotFoundError) as e:
        return _fail(out, str(e), "confirm" if str(e).endswith("needs confirm") else "invalid")
