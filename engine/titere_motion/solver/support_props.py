"""The spec fields of the supports of model.supports, as the model's prop configs.

    foot_hold      radius, length (m). Contacts on ``prop.<name>.roller``: instep, shin, shank_back or heel_back

A roller is there when a contact is on it, both sides alike; the first keypose that uses it sets its place
(solver.support_rows). It holds the legs down for the whole rep. Its contacts are locked ``position`` (the limb stays where it is under it and may turn) or
``none`` (it may slide): nothing flat rests on a roller.
"""

from __future__ import annotations

from titere_motion.model import supports

LENGTHS = {"foot_hold": ("radius", "length")}
SITES = {("foot_hold", "roller"): ("instep", "shin", "shank_back", "heel_back")}


def _sites(c) -> list:
    return list(c["site"]) if isinstance(c["site"], list) else [c["site"]]


def _on(doc: dict, name: str) -> dict:
    """part -> [(site, contact)] of the contacts on a prop."""
    out: dict = {}
    for c in doc.get("contacts", []):
        bits = c["on"].split(".", 2)
        if bits[0] == "prop" and len(bits) > 1 and bits[1] == name:
            out.setdefault(bits[2] if len(bits) > 2 else None, []).extend((s, c) for s in _sites(c))
    return out


def problems(doc: dict) -> list:
    """Why the supports of a spec cannot be built or used as it asks."""
    out = []
    for name, p in sorted((doc.get("props") or {}).items()):
        kind = p.get("kind")
        if kind not in supports.KINDS:
            continue
        where = f"props.{name}"
        known = LENGTHS[kind]
        extra = sorted(set(p) - {"kind"} - set(known))
        if extra:
            out.append(f"{where}: field(s) {', '.join(extra)} of a {kind} are not applied by the solver (it takes {', '.join(known)})")
        on, parts = _on(doc, name), supports.ROUND_PARTS[kind]
        for part, held in sorted(on.items(), key=str):
            if part not in parts:
                out.append(f"{where}: a {kind} has no part {part!r} (parts: {', '.join(parts)})")
                continue
            for site, c in held:
                base = site.split(".")[0]
                if base not in SITES[(kind, part)]:
                    out.append(f"contact {site} on {c['on']}: takes {', '.join(SITES[(kind, part)])}")
                if c.get("lock", "full") == "full":
                    out.append(f"contact {site} on {c['on']}: a roller is round: lock 'position' (the limb stays where it is "
                               "under it) or 'none' (it may slide)")
                if c.get("phase", "all") != "all" and (kind, part) in supports.HOLDS:
                    out.append(f"contact {site} on {c['on']}: what holds the legs down holds them the whole rep: phase all")
                if "at" in c:
                    out.append(f"contact {site} on {c['on']}: the roller goes where the first keypose puts the legs; drop at")
            sites = sorted(s for s, _ in held)
            if len(sites) != 2 or {s[-2:] for s in sites} != {".L", ".R"} or sites[0][:-2] != sites[1][:-2]:
                out.append(f"{where}.{part}: one roller lies across both legs: the same site of each, got {', '.join(sites)}")
        if kind == "foot_hold" and not on:
            out.append(f"{where}: a foot_hold with no contact on prop.{name}.roller holds nothing")
    return out


def config(doc: dict, name: str, p: dict, q, scale: dict, error) -> dict:
    """Model config of one of these props; ``q`` and ``error`` as equipment_props.config."""
    mine = [m for m in problems({"props": {name: p}, "contacts": doc.get("contacts", [])})]
    if mine:
        raise error("; ".join(mine))
    kind = p["kind"]
    cfg = {"kind": kind, **{f"{k}_m": q(p[k], {"m": 1.0}, f"props.{name}.{k}") for k in LENGTHS[kind] if k in p}}
    return cfg
