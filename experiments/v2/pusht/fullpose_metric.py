"""Full-pose (x, y, yaw) success metric for the Isaac Gym PandaPush PushT task.

Pure numpy, CPU only. Conventions verified against the repo (see audit.json):
  * Isaac Gym root-state quaternions are (x, y, z, w)  [isaac_panda_push_env.py:63,93].
  * The env exposes orientation only as scaled axis-angle via quat2axisangle
    [isaac_panda_push_env.py:88-111,608]; the wrapper keeps only the z component as the
    third state feature [isaac_env_wrappers.py:489-490] -> state = [x, y, aa_z, one-hot].
  * obs are clamped to +-clipObservations = 3.15 [isaac_panda_push_env.py:675,1003;
    env_config/push_n_t/IsaacPandaPushConfig.yaml:13].  When PhysX carries the body
    quaternion into w < 0 (rotation angle 2*acos(w) > pi), |aa_z| lies in (pi, 2pi) and
    is clamped to 3.15, so the yaw is NOT recoverable -> such samples are censored.
  * T footprint from assets/urdf/t_block.urdf (link-frame origin = centre of the bar's
    middle cube; bar along body y, stem along body +x).
"""
import os
import xml.etree.ElementTree as ET

import numpy as np

CLIP_OBS = 3.15
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
T_URDF = os.path.join(_REPO, "assets", "urdf", "t_block.urdf")


# ----------------------------------------------------------------------------- angles
def wrap_angle(a):
    """Wrap to [-pi, pi)."""
    a = np.asarray(a, dtype=np.float64)
    return (a + np.pi) % (2 * np.pi) - np.pi


def yaw_from_quat_xyzw(q):
    """Yaw (rotation about world z) from (x, y, z, w) quaternions, any sign (double cover safe)."""
    q = np.asarray(q, dtype=np.float64)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_xyzw_from_yaw(yaw):
    yaw = np.asarray(yaw, dtype=np.float64)
    z = np.zeros_like(yaw)
    return np.stack([z, z, np.sin(yaw / 2), np.cos(yaw / 2)], axis=-1)


def quat2axisangle_np(quat):
    """numpy port of isaac_panda_push_env.quat2axisangle (same clamp / eps semantics)."""
    q = np.array(quat, dtype=np.float64).reshape(-1, 4)
    q[:, 3] = np.clip(q[:, 3], -1.0, 1.0)
    den = np.sqrt(1.0 - q[:, 3] * q[:, 3])
    ret = np.zeros((q.shape[0], 3))
    idx = den > 1e-6  # torch.nonzero(den.reshape(-1) > eps)
    ret[idx] = q[idx, :3] * 2.0 * np.arccos(q[idx, 3])[:, None] / den[idx, None]
    return ret.reshape(np.shape(quat)[:-1] + (3,))


def yaw_from_state_aa_z(aa_z, clip=CLIP_OBS, tol=1e-3):
    """Yaw from the dataset/wrapper state feature (clamped axis-angle z).

    Returns (yaw in [-pi, pi), valid mask).  valid=False where the value sits on the clamp
    (|aa_z| >= clip - tol): the true yaw is then unknown (anything in (-pi, 0) or (0, pi)).
    Assumes the T stays flat (rotation axis ~ +-z), which the env does not enforce.
    """
    aa_z = np.asarray(aa_z, dtype=np.float64)
    valid = np.abs(aa_z) < (clip - tol)
    return wrap_angle(aa_z), valid


def yaw_error(yaw_a, yaw_b, symmetry_order=1):
    """|wrapped yaw difference| respecting an n-fold rotational symmetry (period 2pi/n)."""
    period = 2 * np.pi / int(symmetry_order)
    d = (np.asarray(yaw_a, np.float64) - np.asarray(yaw_b, np.float64)) % period
    return np.minimum(d, period - d)


def position_error(xy_a, xy_b):
    return np.linalg.norm(np.asarray(xy_a, np.float64)[..., :2] - np.asarray(xy_b, np.float64)[..., :2], axis=-1)


# ----------------------------------------------------------------------------- T geometry
_FALLBACK_BOXES = [  # (cx, cy, sx, sy) in metres, from assets/urdf/t_block.urdf
    (0.0, 0.0, 0.03, 0.03), (0.0, 0.03, 0.03, 0.03), (0.0, -0.03, 0.03, 0.03),
    (0.03, 0.0, 0.03, 0.02), (0.06, 0.0, 0.03, 0.02)]


def t_boxes(urdf_path=T_URDF):
    """Collision boxes (cx, cy, sx, sy) of the T, parsed from the URDF."""
    try:
        root = ET.parse(urdf_path).getroot()
        out = []
        for c in root.iter("collision"):
            o = [float(v) for v in c.find("origin").get("xyz").split()]
            s = [float(v) for v in c.find("geometry/box").get("size").split()]
            out.append((o[0], o[1], s[0], s[1]))
        return out if out else list(_FALLBACK_BOXES)
    except (OSError, ET.ParseError, AttributeError):
        return list(_FALLBACK_BOXES)


def t_convex_parts(urdf_path=T_URDF):
    """Interior-disjoint convex decomposition of the T footprint: [bar, stem] rectangles (CCW)."""
    b = np.array(t_boxes(urdf_path))
    x0, x1 = b[:, 0] - b[:, 2] / 2, b[:, 0] + b[:, 2] / 2
    y0, y1 = b[:, 1] - b[:, 3] / 2, b[:, 1] + b[:, 3] / 2
    bar = np.isclose(b[:, 0], 0.0)
    parts = []
    for m in (bar, ~bar):
        X0, X1, Y0, Y1 = x0[m].min(), x1[m].max(), y0[m].min(), y1[m].max()
        parts.append(np.array([[X0, Y0], [X1, Y0], [X1, Y1], [X0, Y1]]))
    return parts


def t_outline(urdf_path=T_URDF):
    """8-vertex CCW outline of the T (for plotting / reporting)."""
    bar, stem = t_convex_parts(urdf_path)
    (bx0, by0), (bx1, by1) = bar[0], bar[2]
    (sx0, sy0), (sx1, sy1) = stem[0], stem[2]
    return np.array([[bx0, by0], [bx1, by0], [bx1, sy0], [sx1, sy0], [sx1, sy1], [bx1, sy1], [bx1, by1], [bx0, by1]])


def polygon_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _clip_convex(subject, clip):
    """Sutherland-Hodgman: subject polygon clipped by convex CCW polygon `clip`."""
    out = [tuple(v) for v in subject]
    n = len(clip)
    for i in range(n):
        a, b = clip[i], clip[(i + 1) % n]
        inp, out = out, []
        if not inp:
            break
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return np.array(out) if len(out) >= 3 else None


def _transform(poly, x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return poly @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def t_iou(pose_a, pose_b, urdf_path=T_URDF):
    """Exact footprint IoU of two T poses (x, y, yaw) (scalar).  Uses the disjoint convex
    decomposition: area(A n B) = sum_ij area(A_i n B_j)."""
    parts = t_convex_parts(urdf_path)
    A = [_transform(p, *pose_a) for p in parts]
    B = [_transform(p, *pose_b) for p in parts]
    inter = 0.0
    for a in A:
        for b in B:
            c = _clip_convex(a, b)
            if c is not None:
                inter += abs(polygon_area(c))
    area = sum(abs(polygon_area(p)) for p in parts)
    return inter / (2 * area - inter)


def t_iou_batch(poses_a, poses_b, urdf_path=T_URDF):
    pa = np.asarray(poses_a, np.float64).reshape(-1, 3)
    pb = np.asarray(poses_b, np.float64).reshape(-1, 3)
    out = np.array([t_iou(a, b, urdf_path) for a, b in zip(pa, pb)])
    return out.reshape(np.shape(poses_a)[:-1])


def rotational_symmetry_order(urdf_path=T_URDF, n_max=8, tol=1e-6):
    """Largest n <= n_max with IoU(T, rot(T, 2pi/n)) == 1 about any centre.  A rotation
    symmetry must fix the area centroid, so rotating about the centroid suffices."""
    parts = t_convex_parts(urdf_path)
    areas = np.array([abs(polygon_area(p)) for p in parts])
    cen = sum(a * p.mean(0) for a, p in zip(areas, parts)) / areas.sum()
    best = 1
    for n in range(2, n_max + 1):
        th = 2 * np.pi / n
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s], [s, c]])
        rot_xy = cen - R @ cen  # origin pose that rotates about the centroid
        if t_iou((0, 0, 0), (rot_xy[0], rot_xy[1], th), urdf_path) > 1 - tol:
            best = n
    return best


# ----------------------------------------------------------------------------- success
# Proposed thresholds (rationale in audit.json):
POS_THRESHOLD_M = 0.02      # = stem width (0.02 m), 2/3 of a cube edge (0.03 m)
YAW_THRESHOLD_RAD = 0.3     # = existing PushT ori_threshold (env_config/push_*_t/Config.yaml)
IOU_THRESHOLD = 0.8         # optional shape-overlap criterion


def fullpose_success(xy, yaw, goal_xy, goal_yaw, pos_thr=POS_THRESHOLD_M, yaw_thr=YAW_THRESHOLD_RAD,
                     valid=None, symmetry_order=1):
    """Per-object full-pose success.  Arrays [..., n_obj, 2] / [..., n_obj].
    Returns dict with per-object pos_err, yaw_err, obj_success, episode success (all objects),
    success_frac.  If `valid` (yaw observable) is given, invalid objects count as failure."""
    pe = position_error(xy, goal_xy)
    ye = yaw_error(yaw, goal_yaw, symmetry_order)
    ok = (pe <= pos_thr) & (ye <= yaw_thr)
    if valid is not None:
        ok = ok & np.asarray(valid, bool)
    return {"pos_err": pe, "yaw_err": ye, "obj_success": ok,
            "success": ok.all(axis=-1), "success_frac": ok.mean(axis=-1)}


def success_from_state(state_obs, state_goal, n_obj, pos_thr=POS_THRESHOLD_M, yaw_thr=YAW_THRESHOLD_RAD):
    """Full-pose success directly from wrapper/dataset state rows [..., n_obj+1, 3+n_obj+1]
    (entity 0 = eef).  Clamped (unobservable) yaw counts as failure."""
    a, g = np.asarray(state_obs)[..., 1:n_obj + 1, :3], np.asarray(state_goal)[..., 1:n_obj + 1, :3]
    ya, va = yaw_from_state_aa_z(a[..., 2])
    yg, vg = yaw_from_state_aa_z(g[..., 2])
    return fullpose_success(a[..., :2], ya, g[..., :2], yg, pos_thr, yaw_thr, valid=va & vg)


def legacy_ori_only_success(a_yaw, d_yaw, ori_threshold=0.3):
    """Exact numpy copy of the current PushT check in isaac_env_wrappers.check_success
    (orientation only, raw aa_z, +-2pi shifts, strict '<')."""
    a_yaw, d_yaw = np.asarray(a_yaw), np.asarray(d_yaw)
    o = np.abs(a_yaw - d_yaw)
    o = np.minimum(o, np.abs((a_yaw + 2 * np.pi) - d_yaw))
    o = np.minimum(o, np.abs((a_yaw - 2 * np.pi) - d_yaw))
    return o < ori_threshold, o
