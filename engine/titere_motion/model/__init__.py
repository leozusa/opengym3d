"""Physical model of the canonical skeleton (F1): profiles, MJCF, props, collision proxies.

    from titere_motion.model import build_model
    m = build_model("male", {"bar": {"kind": "barbell", "mass_kg": 60}})
    m.xml        # deterministic MJCF text
    m.key        # sha256 of the text
    m.mj         # compiled mujoco.MjModel
"""

from titere_motion.model.anthropometry import Profile, anthropometry, profile
from titere_motion.model.build import Model, build_model, hinge_dofs

__all__ = ["Profile", "anthropometry", "profile", "Model", "build_model", "hinge_dofs"]
