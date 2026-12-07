"""Upstream provenance of MyoFullBody (myo-sim 0.2.5) and what each licence allows.

Recorded 2026-12-07 from the myo_sim model READMEs (which name each source) and
the download pages of each SimTK project, where the use agreement shown next to
every download is the operative text. ``quote`` is verbatim from that page.
This is a technical record, not legal advice.
"""

from __future__ import annotations

UPSTREAM: list[dict] = [
    {
        "name": "myo_sim (MyoHub)",
        "parts": ["torso", "legs", "arms", "hands", "head"],
        "url": "https://pypi.org/project/myo-sim/0.2.5/",
        "licence": "Apache-2.0",
        "quote": "License: Apache 2.0 (package metadata; Apache headers in the model XML files)",
        "commercial_use": True,
        "verified": True,
    },
    {
        "name": "Musculoskeletal Model of the Lumbar Spine (Constrained Lumbar Spine Model)",
        "parts": ["torso"],
        "url": "https://simtk.org/frs/?group_id=567",
        "licence": "MIT Use Agreement",
        "quote": "Copyright (c) 2010, University of California at Berkeley Permission is hereby granted, "
                 "free of charge, to any person obtaining a copy of this software and associated "
                 "documentation files (the \"Software\"), to deal in the Software without restriction, "
                 "including without limitation the rights to use, copy, modify, merge, publish, distribute, "
                 "sublicense, and/or sell copies of the Software",
        "commercial_use": True,
        "verified": True,
    },
    {
        "name": "Full Body Model for use in Dynamic Simulations of Human Gait (Rajagopal 2016)",
        "parts": ["legs"],
        "url": "https://simtk.org/frs/?group_id=773",
        "licence": "MIT Use Agreement",
        "quote": "Copyright (c) 2015, Stanford University Permission is hereby granted, free of charge, "
                 "to any person obtaining a copy of this software and associated documentation files",
        "commercial_use": True,
        "verified": True,
    },
    {
        "name": "MoBL-ARMS Upper Extremity Dynamic Model",
        "parts": ["arms", "hands"],
        "url": "https://simtk.org/frs/?group_id=657",
        "licence": "Creative Commons ANC Use Agreement (BSD-3-Clause text restricted to non-commercial use)",
        "quote": "The MoBL-ARMS upper limb model has been open sourced solely for non-commercial purposes "
                 "(including research, academic, evaluation and personal uses) under the BSD 3-Clause "
                 "License below. By downloading or using this software, (1) you accept the terms and "
                 "conditions of the aforementioned open source license, (2) acknowledge that your use of "
                 "this software is non-commercial and commercial use requires a commercial license",
        "commercial_use": False,
        "verified": True,
    },
    {
        "name": "Human hand muscle attachments for an OpenSim upper-extremity model (2nd-Hand)",
        "parts": ["hands"],
        "url": "https://simtk.org/frs/?group_id=1010",
        "licence": "MIT Use Agreement",
        "quote": "Copyright (c) 2015, Stanford University Permission is hereby granted, free of charge, "
                 "to any person obtaining a copy of this software and associated documentation files",
        "commercial_use": True,
        "verified": True,
    },
    {
        "name": "OpenSim full-body HAT segment geometry (head and neck)",
        "parts": ["head"],
        "url": "https://simtk.org/frs/?group_id=773",
        "licence": "unnamed in the myo_sim README; most likely the Rajagopal model (MIT)",
        "quote": "A simplified rigid kinematic head-and-neck model (no muscle actuators) derived from the "
                 "HAT (Head-Arms-Trunk) body segment geometry used in OpenSim full-body models.",
        "commercial_use": True,
        "verified": False,
    },
]

# Candidate replacement for the shoulder girdle, checked the same day.
CANDIDATES: list[dict] = [
    {
        "name": "Thoracoscapular shoulder model (Seth et al. 2019)",
        "url": "https://simtk.org/frs/?group_id=1708",
        "licence": "CC BY 4.0 Use Agreement",
        "quote": "Adapt — remix, transform, and build upon the material for any purpose, even commercially.",
        "commercial_use": True,
    },
    {
        "name": "Model of the Scapulothoracic Joint",
        "url": "https://simtk.org/frs/?group_id=986",
        "licence": "Creative Commons ANC Use Agreement (CC BY-NC 3.0)",
        "quote": "Noncommercial - You may not use this work for commercial purposes.",
        "commercial_use": False,
    },
]

MODEL_PARTS = {"myofullbody": {"torso", "legs", "arms", "hands", "head"}}


def commercial_verdict(model: str | None = None, parts: set[str] | None = None) -> dict:
    wanted = MODEL_PARTS[model] if model else set(parts or ())
    used = [u for u in UPSTREAM if wanted & set(u["parts"])]
    blockers = [u for u in used if not u["commercial_use"]]
    return {
        "parts": sorted(wanted),
        "blocked": bool(blockers),
        "blockers": blockers,
        "unverified": [u["name"] for u in used if not u["verified"]],
    }
