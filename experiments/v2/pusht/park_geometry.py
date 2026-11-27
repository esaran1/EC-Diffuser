"""Panda collision geometry vs the PushT goal region (goalArmPark round 2, gates_goalfix2.json). CPU, numpy only.

* collision_hulls(): per Panda link, the collision vertices in the link frame, from
  assets/urdf/franka_description/robots/franka_panda_gripper.urdf (mesh .obj vertices incl. the <collision> origin,
  fingertip boxes as their 8 corners). PhysX collides the convex hull of each mesh, and every hull is the convex hull
  of these vertices.
* T_REGION: an axis-aligned box that contains EVERY goal T the env can sample (origin |x| <= 0.15, |y| <= 0.20 from
  _reset_init_cube_state; the T reaches 0.0757 m from its origin; z from the table surface 1.025 to the top of a T
  spawned at z = 1.0425 with height 0.03 -> 1.0575).
* clearance(link_poses): for each link, the largest separation of its whole vertex set from T_REGION along one of the
  box's six face planes. A positive value s guarantees that the link's convex hull is at least s away from every
  possible goal T (a sufficient, conservative test: separating plane among the box face normals).
* fk(q): forward kinematics from the URDF (used only to choose candidate parking configurations; the validation
  uses the rigid-body poses read from the simulator).
"""
import os
import re
import xml.etree.ElementTree as ET

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
URDF = os.path.join(ROOT, "assets/urdf/franka_description/robots/franka_panda_gripper.urdf")
MESH_DIR = os.path.join(ROOT, "assets/urdf/franka_description")
TABLE_Z = 1.025
T_REACH = float(np.hypot(0.075, 0.01))
T_REGION = np.array([[-0.15 - T_REACH, 0.15 + T_REACH], [-0.20 - T_REACH, 0.20 + T_REACH], [TABLE_Z, 1.0425 + 0.015]])
BASE_POS = np.array([-0.46, 0.0, 0.945])          # isaac_panda_push_env franka_start_pose (no position noise)


def rpy_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(el):
    o = el.find("origin")
    xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
    rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
    T = np.eye(4); T[:3, :3] = rpy_mat(*rpy); T[:3, 3] = xyz
    return T


def _obj_vertices(path):
    return np.array([[float(x) for x in l.split()[1:4]] for l in open(path) if l.startswith("v ")])


def collision_hulls():
    root = ET.parse(URDF).getroot(); out = {}
    for link in root.findall("link"):
        pts = []
        for c in link.findall("collision"):
            T = _origin(c); g = c.find("geometry")
            if g.find("mesh") is not None:
                fn = re.sub(r"^package://franka_description/", "", g.find("mesh").get("filename"))
                v = _obj_vertices(os.path.join(MESH_DIR, fn))
            elif g.find("box") is not None:
                s = np.array([float(x) for x in g.find("box").get("size").split()]) / 2
                v = np.array([[a, b, c_] for a in (-s[0], s[0]) for b in (-s[1], s[1]) for c_ in (-s[2], s[2])])
            elif g.find("sphere") is not None:
                r = float(g.find("sphere").get("radius"))
                v = np.array([[a, b, c_] for a in (-r, r) for b in (-r, r) for c_ in (-r, r)])
            else:
                continue
            pts.append(v @ T[:3, :3].T + T[:3, 3])
        if pts:
            out[link.get("name")] = np.concatenate(pts)
    return out


def quat_xyzw_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def link_separation(world_pts, region=T_REGION):
    """Largest separation of a point set from the region box along the box face planes (> 0: separated)."""
    lo, hi = region[:, 0], region[:, 1]
    return float(np.max(np.concatenate([lo - world_pts.max(0), world_pts.min(0) - hi])))


def clearance(link_poses, hulls=None, region=T_REGION):
    """link_poses: {name: (pos (3,), quat xyzw (4,))} -> {name: separation (m)}."""
    hulls = collision_hulls() if hulls is None else hulls
    out = {}
    for n, (p, q) in link_poses.items():
        if n in hulls:
            out[n] = link_separation(hulls[n] @ quat_xyzw_mat(q).T + np.asarray(p), region)
    return out


def fk(q, fingers=0.0):
    """World poses {link: (pos, R)} for arm joints q (7,) with the base at BASE_POS (identity orientation)."""
    root = ET.parse(URDF).getroot()
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    qmap = {f"panda_joint{i + 1}": q[i] for i in range(7)}
    qmap.update(panda_finger_joint1=fingers, panda_finger_joint2=fingers)
    cache = {"panda_link0": np.eye(4)}; cache["panda_link0"][:3, 3] = BASE_POS

    def T_of(link):
        if link in cache:
            return cache[link]
        j = joints[link]; T = T_of(j.find("parent").get("link")) @ _origin(j)
        a = j.find("axis"); ax = np.array([float(v) for v in a.get("xyz").split()]) if a is not None else np.zeros(3)
        v = qmap.get(j.get("name"), 0.0)
        M = np.eye(4)
        if j.get("type") == "revolute":
            ax = ax / np.linalg.norm(ax); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            M[:3, :3] = np.eye(3) + np.sin(v) * K + (1 - np.cos(v)) * K @ K
        elif j.get("type") == "prismatic":
            M[:3, 3] = ax * v
        cache[link] = T @ M
        return cache[link]
    return {l.get("name"): (T_of(l.get("name"))[:3, 3], T_of(l.get("name"))[:3, :3]) for l in root.findall("link")}


def fk_clearance(q, hulls=None, region=T_REGION):
    hulls = collision_hulls() if hulls is None else hulls
    P = fk(q)
    return {n: link_separation(hulls[n] @ R.T + p, region) for n, (p, R) in P.items() if n in hulls}
