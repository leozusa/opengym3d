"""Load MyoFullBody, make sure its root floats, and give coupling-aware kinematics.

World axes are the engine's (pipeline/motion.py): +Z up, the figure faces -Y,
its left is +X. MyoFullBody already uses them: its body frames are OpenSim
frames (X anterior, Y superior, Z to the right of the body) rotated so that
anterior is world -Y and superior is world +Z.
"""

from __future__ import annotations

import dataclasses
import time

import mujoco
import myo_sim
import numpy as np
from myo_sim.physics.joint_coupling import JointCouplings, project_joint_couplings

MODEL_NAME = "myofullbody"
COUPLING_TOL = 1e-9


def build_spec() -> mujoco.MjSpec:
    """The editable MyoFullBody spec, with its posture keyframes."""
    return myo_sim.load_spec(MODEL_NAME, build_kwargs={"postures": True})


def ensure_floating_root(spec: mujoco.MjSpec) -> bool:
    """Give the top body of ``spec`` a free joint if it has none.

    Returns True when a free joint was added, False when the root already had one.
    Raises ValueError when the root carries another kind of joint (it would be
    welded or hinged to the world, which a whole-body inverse dynamics cannot use).
    """
    roots = list(spec.worldbody.bodies)
    if len(roots) != 1:
        raise ValueError(f"expected one body under the world, found {len(roots)}")
    root = roots[0]
    joints = list(root.joints)
    if any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in joints):
        return False
    if joints:
        raise ValueError(f"root body {root.name!r} has a non-free joint; refusing to float it")
    root.add_freejoint(name="root")
    return True


def root_body(m: mujoco.MjModel) -> int:
    """Id of the floating body: the world child that carries a free joint (props such as
    a mocap barbell are other world children and are ignored)."""
    ids = [b for b in range(1, m.nbody)
           if m.body_parentid[b] == 0 and m.body_jntnum[b] > 0
           and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE]
    if len(ids) != 1:
        raise ValueError(f"expected one floating root body, found {ids}")
    return ids[0]


def is_ancestor(m: mujoco.MjModel, anc: int, body: int) -> bool:
    while body > 0:
        if body == anc:
            return True
        body = int(m.body_parentid[body])
    return False


@dataclasses.dataclass
class Body:
    """A compiled model plus the coupling data every pose must respect."""

    model: mujoco.MjModel
    data: mujoco.MjData
    couplings: JointCouplings
    compile_s: float
    added_free_joint: bool
    build_s: float = 0.0

    # ------------------------------------------------------------ poses
    def standing_qpos(self) -> np.ndarray:
        m = self.model
        k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "standing")
        q = (m.key_qpos[k] if k >= 0 else m.qpos0).copy()
        project_joint_couplings(self.couplings, q)
        return q

    def qadr(self, joint: str) -> int:
        return int(self.model.jnt_qposadr[self.model.joint(joint).id])

    def dofadr(self, joint: str) -> int:
        return int(self.model.jnt_dofadr[self.model.joint(joint).id])

    def project(self, qpos: np.ndarray, qvel: np.ndarray | None = None) -> None:
        project_joint_couplings(self.couplings, qpos, qvel)

    def coupling_error(self, qpos: np.ndarray) -> float:
        """Largest distance of a dependent joint from its coupling polynomial (rad or m)."""
        q = qpos.copy()
        project_joint_couplings(self.couplings, q)
        return float(np.max(np.abs(q - qpos)))

    def check_couplings(self, qpos: np.ndarray) -> None:
        err = self.coupling_error(qpos)
        if err > COUPLING_TOL:
            raise ValueError(f"pose is off its joint couplings by {err:.3g}; project it first")

    def range_violations(self, qpos: np.ndarray, margin_deg: float = 0.0, margin_m: float = 0.0) -> list[dict]:
        """Independent limited joints (hinge or slide) closer than the margin to, or past, a range end.

        Coupled and locked joints are left out: their ranges are the image of their
        master's range through the coupling polynomial, not end stops of their own.
        """
        m = self.model
        dependent = set(self.couplings.dep_qpos.tolist()) | set(self.couplings.locked_qpos.tolist())
        out = []
        for j in range(m.njnt):
            t = m.jnt_type[j]
            if not m.jnt_limited[j] or t not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                continue
            if int(m.jnt_qposadr[j]) in dependent:
                continue
            hinge = t == mujoco.mjtJoint.mjJNT_HINGE
            mg = np.radians(margin_deg) if hinge else margin_m
            lo, hi = m.jnt_range[j]
            v = float(qpos[m.jnt_qposadr[j]])
            if v < lo + mg or v > hi - mg:
                k = np.degrees if hinge else (lambda x: x)
                out.append({"joint": m.joint(j).name, "value": float(k(v)), "range": [float(k(lo)), float(k(hi))],
                            "unit": "deg" if hinge else "m"})
        return out

    # ------------------------------------------------------- kinematics
    def kinematics(self, qpos: np.ndarray, check: bool = True) -> mujoco.MjData:
        """Forward kinematics (body/geom poses, CoM, com-based jacobian data) of ``qpos``."""
        if check:
            self.check_couplings(qpos)
        d = self.data
        d.qpos[:] = qpos
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        return d

    def point(self, qpos: np.ndarray, body: str, local=(0.0, 0.0, 0.0), check: bool = True) -> np.ndarray:
        d = self.kinematics(qpos, check)
        b = self.model.body(body).id
        return d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(local, float)

    def frame(self, qpos: np.ndarray, body: str, check: bool = True) -> np.ndarray:
        d = self.kinematics(qpos, check)
        return d.xmat[self.model.body(body).id].reshape(3, 3).copy()

    def com(self, qpos: np.ndarray, check: bool = True) -> np.ndarray:
        d = self.kinematics(qpos, check)
        return d.subtree_com[root_body(self.model)].copy()


def load(edit=None) -> Body:
    """Build, float and compile MyoFullBody; ``edit(spec)`` may add props first."""
    t0 = time.perf_counter()
    spec = build_spec()
    added = ensure_floating_root(spec)
    if edit is not None:
        edit(spec)
    t1 = time.perf_counter()
    m = spec.compile()
    t2 = time.perf_counter()
    return Body(m, mujoco.MjData(m), JointCouplings.from_model(m), t2 - t1, added, build_s=t1 - t0)


def inventory(body: Body) -> dict:
    m = body.model
    q = body.standing_qpos()
    d = body.kinematics(q)
    head_top = max(
        d.geom_xpos[g][2] + _geom_top(m, d, g)
        for g in range(m.ngeom)
        if m.geom_bodyid[g] == m.body("head").id and (m.geom_contype[g] or m.geom_conaffinity[g])
    )
    eq = m.eq_type == mujoco.mjtEq.mjEQ_JOINT
    return {
        "model": MODEL_NAME,
        "myo_sim": myo_sim.__version__,
        "mujoco": mujoco.__version__,
        "nq": int(m.nq),
        "nv": int(m.nv),
        "njnt": int(m.njnt),
        "nu": int(m.nu),
        "nbody": int(m.nbody),
        "ngeom": int(m.ngeom),
        "ntendon": int(m.ntendon),
        "n_joint_equalities": int(eq.sum()),
        "n_coupled_joints": int(len(body.couplings.dep_qpos)),
        "n_locked_joints": int(len(body.couplings.locked_qpos)),
        "n_independent_dof": int(m.nv - len(body.couplings.dep_dof) - len(body.couplings.locked_dof)),
        "total_mass_kg": float(m.body_mass.sum()),
        "standing_com_height_m": float(body.com(q)[2]),
        "standing_head_top_m": float(head_top),
        "compile_s": float(body.compile_s),
        "spec_build_s": float(body.build_s),
        "free_joint_added": bool(body.added_free_joint),
        "root_body": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, root_body(m)),
    }


def _geom_top(m: mujoco.MjModel, d: mujoco.MjData, g: int) -> float:
    """Height of the top of a box/ellipsoid/capsule/sphere above its centre (world Z)."""
    R = d.geom_xmat[g].reshape(3, 3)
    s = m.geom_size[g]
    t = m.geom_type[g]
    if t in (mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_BOX):
        # support function along +Z
        r = R.T @ np.array([0.0, 0.0, 1.0])
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            return float(np.abs(r) @ s)
        return float(np.sqrt(np.sum((s * r) ** 2)))
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return float(abs(R[2, 2]) * s[1] + s[0])
    return float(s[0])
