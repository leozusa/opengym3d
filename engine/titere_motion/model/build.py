"""The compiled MuJoCo model of a profile with its props, and the lookups the gates use."""

from __future__ import annotations

import dataclasses
import hashlib
from functools import lru_cache

import mujoco
import numpy as np

from titere_motion import skeleton, tables
from titere_motion.model import arm_supports, bar_places, equipment, machines, mjcf, supports
from titere_motion.model.anthropometry import Profile, anthropometry, mirror, profile as make_profile

ROOT = "root"
SUPPORT_SITES = ("sole", "heel", "mt1_head", "mt5_head", "palm_center", "toe_tip", "sacrum", "upper_back", "mid_back",
                 "occiput", "ischia")


def _freeze(props: dict | None) -> tuple:
    props = props or {}
    return tuple(sorted((k, tuple(sorted(v.items()))) for k, v in props.items()))


@dataclasses.dataclass
class PropInfo:
    name: str
    kind: str
    mass_kg: float
    movable: bool
    body: int
    mocap: int
    geoms: dict              # part -> geom id
    data: dict               # prop_geometry output


class Model:
    """MuJoCo model of the canonical skeleton for one profile, with props as mocap bodies.

    qpos layout: the free root (pelvis origin = mid-hip, then quaternion w x y z), then one
    hinge per skeleton DOF (45; names as in titere_motion.skeleton.DOFS, without the six
    pelvis DOFs, which the free root replaces).
    """

    def __init__(self, prof: Profile, props: dict | None = None):
        from titere_motion.calibration import switch
        self.profile = prof
        # the calibration set the tables were read under (None: the default tables); a compiled
        # motion records it and is judged only on a model built under the same set
        self.calibration = switch.active()
        self.props_config = {k: dict(v) for k, v in sorted((props or {}).items())}
        self.anth = anthropometry(prof)
        self.xml = mjcf.build_xml(self.anth, self.props_config)
        self.key = hashlib.sha256(self.xml.encode()).hexdigest()
        self.mj = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.mj)
        m = self.mj

        self.dof_names = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.qadr = {n: int(m.jnt_qposadr[m.joint(n).id]) for n in self.dof_names}
        self.dadr = {n: int(m.jnt_dofadr[m.joint(n).id]) for n in self.dof_names}
        # end stops in degrees, exactly as the table gives them (the XML holds radians)
        self.range_deg = {n: mjcf.joint_range(n.rsplit(".", 1)[0] if n[-2:] in (".L", ".R") else n)
                          for n in self.dof_names}
        self._behind = tables.load("model_geometry").get("sagittal_extension")
        self.root_dofs = np.arange(int(m.jnt_dofadr[m.joint(ROOT).id]), int(m.jnt_dofadr[m.joint(ROOT).id]) + 6)

        self.segments = {}
        for b in range(1, m.nbody):
            n = m.body(b).name
            if not n.startswith("prop."):
                self.segments[n] = b
        self.body_geoms = []   # (geom id, segment)
        for g in range(m.ngeom):
            n = m.geom(g).name
            if ":" in n:
                self.body_geoms.append((g, n.split(":")[0]))
        self.floor_geom = m.geom("floor").id
        self.sites = {m.site(i).name: i for i in range(m.nsite)}

        self.props = {}
        for pname, cfg in self.props_config.items():
            pg = mjcf.prop_geometry(pname, cfg)
            b = m.body(f"prop.{pname}").id
            geoms = {part: m.geom(f"prop.{pname}.{part}").id for part, *_ in pg["geoms"]}
            self.props[pname] = PropInfo(pname, pg["kind"], pg["mass_kg"], pg["movable"], b,
                                         int(m.body_mocapid[b]), geoms, pg)

        self._patches = self._build_patches()
        self._outward = self._build_outward()
        self.standing_com_height = float(self.com(self.rest_qpos())[2])

    # ------------------------------------------------------------ poses

    def rest_qpos(self) -> np.ndarray:
        q = np.zeros(self.mj.nq)
        q[0:3] = self.anth.landmarks["midh"]
        q[3] = 1.0
        return q

    def qpos(self, root_pos, root_quat, joints_deg: dict) -> np.ndarray:
        q = np.zeros(self.mj.nq)
        q[0:3] = root_pos
        qt = np.asarray(root_quat, float)
        q[3:7] = qt / np.linalg.norm(qt)
        for n, v in joints_deg.items():
            q[self.qadr[n]] = np.radians(v)
        return q

    def forward(self, qpos, prop_poses: dict | None = None, d: mujoco.MjData | None = None) -> mujoco.MjData:
        """Kinematics (positions, frames, subtree centres of mass) of one pose; props placed."""
        d = self.data if d is None else d
        d.qpos[:] = qpos
        for name, (pos, quat) in (prop_poses or {}).items():
            p = self.props[name]
            d.mocap_pos[p.mocap] = pos
            d.mocap_quat[p.mocap] = quat
        mujoco.mj_kinematics(self.mj, d)
        mujoco.mj_comPos(self.mj, d)
        return d

    def com(self, qpos) -> np.ndarray:
        d = self.forward(qpos)
        return d.subtree_com[self.segments["pelvis"]].copy()

    @property
    def body_mass(self) -> float:
        return float(self.mj.body_subtreemass[self.segments["pelvis"]])

    # ------------------------------------------------------------ sites and patches

    def site_segment(self, site: str) -> str:
        return self.mj.body(self.mj.site_bodyid[self.sites[site]]).name

    def _build_patches(self) -> dict:
        """site -> [(body id, local point)] carrying a support contact."""
        m = self.mj
        H = self.profile.stature_m
        cp = tables.load("model_geometry")["contact_patches"]
        out = {}

        def local(site):
            return m.site_pos[self.sites[site]].copy()

        for side in ("L", "R"):
            cal = self.segments[f"calcaneus.{side}"]
            sole = [(cal, local(f"{k}.{side}")) for k in ("heel_med", "heel_lat", "mt1_head", "mt5_head")]
            out[f"sole.{side}"] = sole
            out[f"heel.{side}"] = sole[:2]
            out[f"mt1_head.{side}"] = [sole[2]]
            out[f"mt5_head.{side}"] = [sole[3]]
            hand = self.segments[f"hand.{side}"]
            patch = self.anth.hand["patch"] if side == "L" else [mirror(p) for p in self.anth.hand["patch"]]
            origin = mjcf.body_origin(self.anth, "hand", side)
            out[f"palm_center.{side}"] = [(hand, p - origin) for p in patch]
            toe = self.sites[f"toe_tip.{side}"]
            sgn = 1.0 if side == "L" else -1.0
            out[f"toe_tip.{side}"] = [(int(m.site_bodyid[toe]), m.site_pos[toe] + np.asarray(o) * H * [sgn, 1, 1])
                                      for o in cp["toe_tip"]["points"]]
        for site in ("sacrum", "upper_back", "occiput", "ischia"):
            sid = self.sites[site]
            out[site] = [(int(m.site_bodyid[sid]), m.site_pos[sid] + np.asarray(o, float) * H)
                         for o in cp[site]["points"]]
        # the sites model_geometry defines by landmarks (contact_sites), with their own patches
        for name, e in tables.load("model_geometry")["contact_sites"]["sites"].items():
            for side in ("L", "R") if e["sided"] else (None,):
                body = e["segment"] + (f".{side}" if side else "")
                origin = mjcf.body_origin(self.anth, e["segment"], side)
                out[name + (f".{side}" if side else "")] = [
                    (self.segments[body], mjcf.contact_site_point(self.anth, p, side) - origin) for p in e["points"]]
        # below the shoulder blades the back bears on a pad's edge along one line: the trunk pivots on it both ways
        sid, half = self.sites["mid_back"], max(abs(float(o[0])) for o in cp["upper_back"]["points"]) * H
        out["mid_back"] = [(int(m.site_bodyid[sid]), m.site_pos[sid] + np.array([x, 0.0, 0.0])) for x in (-half, half)]
        # the sites an arm rests on, and their points against the lifter's own body (arm_supports.body_points)
        self.body_rest = {s: ([(int(m.site_bodyid[self.sites[s]]), local(s))], None) for s in ("palm_center.L", "palm_center.R")}
        for name, e in arm_supports.contact_sites().items():
            for side in ("L", "R"):
                origin, body = mjcf.body_origin(self.anth, e["segment"], side), self.segments[f"{e['segment']}.{side}"]
                patch, own = ([(body, mjcf.contact_site_point(self.anth, p, side) - origin) for p in pts]
                              for pts in (e["points"], e["on_body"]["points"]))
                out.setdefault(f"{name}.{side}", patch)          # a site model_geometry has too keeps its patch
                self.body_rest[f"{name}.{side}"] = (own, e["on_body"].get("others_within_m"))
        for name, e in cp.items():
            # where a movable prop rests on a site without a grip (the bar on the upper back)
            if isinstance(e, dict) and "of_site" in e:
                sid = self.sites[e["of_site"]]
                out[f"{e['of_site']}:bearing"] = [(int(m.site_bodyid[sid]), m.site_pos[sid] + np.asarray(o, float) * H)
                                                 for o in e["points"]]
        # a calibrated anthropometry places the bar patch at the skin (geometry.sites.upper_back_bar)
        bar = tables.load("anthropometry")["geometry"].get("sites", {}).get("upper_back_bar")
        if bar is not None:
            sid = self.sites["upper_back"]
            site_world = mjcf.site_table(self.anth)["upper_back"][1]
            sjc = self.anth.landmarks["sjc"]
            pts = []
            for sgn in (-1.0, 1.0):
                w = np.array([sgn * bar["half_x_H"] * H, sjc[1] + bar["behind_shoulder_H"][self.profile.sex] * H,
                              sjc[2] + bar["above_shoulder_H"] * H])
                pts.append((int(m.site_bodyid[sid]), m.site_pos[sid] + (w - site_world)))
            out["upper_back:bearing"] = pts
        self._bar_normals = {}
        for site, (seg, pts, normal) in bar_places.rest_points(self.anth).items():
            origin = mjcf.body_origin(self.anth, *(seg.split(".") + [None])[:2])
            out[f"{site}:bearing"] = [(self.segments[seg], p - origin) for p in pts]
            self._bar_normals[site] = normal
        for site, (seg, _, pts, _) in {**machines.site_points(self.anth), **supports.site_points(self.anth)}.items():
            origin = mjcf.body_origin(self.anth, *(seg.split(".") + [None])[:2])
            out[site] = [(self.segments[seg], p - origin) for p in pts]
        return out

    def low_stop(self, name: str, deg, plane_deg):
        """Lower end stop (deg) of a DOF where it stands at ``deg``: range_deg's, or, for an arm already behind
        the body in the sagittal plane (model_geometry sagittal_extension), how far back it goes."""
        lo = self.range_deg[name][0]
        e = self._behind
        if e is None or not name.startswith(e["dof"] + "."):
            return np.full(np.shape(deg), lo)
        there = (np.asarray(deg) < lo) & (np.asarray(plane_deg) >= e["plane"][0]) & (np.asarray(plane_deg) <= e["plane"][1])
        return np.where(there, float(e["min"]), lo)

    def low_stops(self, deg_of) -> dict:
        """low_stop of every DOF; ``deg_of(name)``: its angle (deg, or an array of them)."""
        return {n: self.low_stop(n, deg_of(n), deg_of(f"gh_plane_of_elevation.{n[-1]}") if n.startswith("gh_") else 0.0)
                for n in self.dof_names}

    def _build_outward(self) -> dict:
        """site -> (body id, unit direction in its frame): the side of the body a contact site is on
        (model_geometry contact_outward and contact_sites ``outward``; the palm's anatomical normal)."""
        g = tables.load("model_geometry")
        table = {**{k: e["outward"] for k, e in arm_supports.contact_sites().items()}, **g["contact_outward"]["sites"], **{k: e["outward"] for k, e in g["contact_sites"]["sites"].items()}}
        table["mid_back"] = table["upper_back"]                 # lower on the same side of the trunk (bar_places)
        rest = self.forward(self.rest_qpos())
        out = {}
        for name, (seg, _, _, way) in {**machines.site_points(self.anth), **supports.site_points(self.anth)}.items():
            body = self.segments[seg]
            out[name] = (body, rest.xmat[body].reshape(3, 3).T @ (way / np.linalg.norm(way)))
        for name in self.sites:
            base, _, side = name.partition(".")
            if base == "palm_center":
                d = np.asarray(self.anth.hand["palm_normal"], float)
            elif base in table:
                d = np.asarray(table[base], float)
            elif name in self._bar_normals:                 # where a bar lies: out of the body toward its axis
                n = np.asarray(self._bar_normals[name], float)
                out[name] = (int(self.mj.site_bodyid[self.sites[name]]), n / np.linalg.norm(n))
                continue
            else:
                continue
            if side == "R":
                d = mirror(d)
            body = int(self.mj.site_bodyid[self.sites[name]])
            out[name] = (body, rest.xmat[body].reshape(3, 3).T @ (d / np.linalg.norm(d)))
        return out

    def outward(self, site: str):
        """(body id, unit direction in the body's frame) out of the body at a contact site."""
        return self._outward[site]

    def skull(self) -> tuple[int, float]:
        """(geom id, radius) of the head's widest proxy."""
        g = max((g for g, seg in self.body_geoms if seg == "head"), key=lambda g: float(self.mj.geom_size[g][0]))
        return g, float(self.mj.geom_size[g][0])

    def bar_normal(self, site: str) -> np.ndarray:
        """Unit direction, in the segment's frame, from the skin of a bar place to the axis of the bar resting on
        it; the segment's long axis on the upper back."""
        return self._bar_normals.get(site, np.array([0.0, 0.0, 1.0])).copy()

    def patch(self, site: str, bearing: bool = False) -> list:
        """[(body id, local point)] of a site's contact patch. ``bearing``: the patch on which a
        movable prop rests on that site without a grip (model_geometry contact_patches with
        of_site, e.g. the bar on the upper trapezius for upper_back), when the table has one."""
        if bearing and f"{site}:bearing" in self._patches:
            return self._patches[f"{site}:bearing"]
        if site not in self._patches:
            sid = self.sites[site]
            return [(int(self.mj.site_bodyid[sid]), self.mj.site_pos[sid].copy())]
        return self._patches[site]

    def grip_patch(self, site: str) -> list:
        """[(body id, local point)] where a palm closed on a static bar bears on it: the palm centre a
        hand's half width either side along the hand's grip axis (equipment.fixed_bar.grip_half_m)."""
        sid, gid = self.sites[site], self.sites[site.replace("palm_center", "grip_axis")]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.mj.site_quat[gid])
        ax, h = R.reshape(3, 3)[:, 2], equipment.table()["fixed_bar"]["grip_half_m"]
        return [(int(self.mj.site_bodyid[sid]), self.mj.site_pos[sid] + sg * h * ax) for sg in (-1.0, 1.0)]

    @staticmethod
    def world(d: mujoco.MjData, body: int, local) -> np.ndarray:
        return d.xpos[body] + d.xmat[body].reshape(3, 3) @ np.asarray(local, float)

    def grip_axis_world(self, d, side: str) -> np.ndarray:
        sid = self.sites[f"grip_axis.{side}"]
        return d.site_xmat[sid].reshape(3, 3)[:, 2].copy()

    # ------------------------------------------------------------ identity

    def identity(self) -> dict:
        return {"model_key": self.key, "profile": self.profile.as_dict(), "props": self.props_config,
                "mujoco": mujoco.__version__, "tables": tables.identity(tables.MODEL_TABLES)}


def hinge_dofs() -> list[str]:
    """Skeleton DOFs the model carries as hinges (all but the six pelvis DOFs)."""
    return [d.name for d in skeleton.DOFS if d.joint != "pelvis"]


@lru_cache(maxsize=32)
def _cached(prof: Profile, frozen_props: tuple, calibration: str | None) -> Model:
    return Model(prof, {k: dict(v) for k, v in frozen_props})


def build_model(prof: Profile | str = "male", props: dict | None = None) -> Model:
    """Model for a profile (name or Profile) and props; cached per (profile, props, calibration
    switch)."""
    from titere_motion.calibration import switch
    if isinstance(prof, str):
        prof = make_profile(prof)
    return _cached(prof, _freeze(props), switch.active())
