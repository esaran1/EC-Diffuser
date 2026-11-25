"""CPU tests for fullpose_metric.  Run: CUDA_VISIBLE_DEVICES="" python -m pytest experiments/v2/pusht/test_fullpose_metric.py -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fullpose_metric as fm  # noqa: E402

PI = np.pi


def test_t_geometry_from_urdf():
    boxes = fm.t_boxes()
    assert len(boxes) == 5
    bar, stem = fm.t_convex_parts()
    assert np.allclose(bar[0], [-0.015, -0.045]) and np.allclose(bar[2], [0.015, 0.045])
    assert np.allclose(stem[0], [0.015, -0.01]) and np.allclose(stem[2], [0.075, 0.01])
    assert fm.polygon_area(fm.t_outline()) == pytest.approx(0.0039, abs=1e-9)
    assert fm.polygon_area(fm.t_outline()) > 0  # CCW


def test_wrap_and_yaw_error_identity_and_2pi():
    assert fm.yaw_error(0.3, 0.3) == pytest.approx(0.0)
    assert fm.yaw_error(0.3, 0.3 + 2 * PI) == pytest.approx(0.0, abs=1e-12)
    assert fm.yaw_error(0.3, 0.3 - 4 * PI) == pytest.approx(0.0, abs=1e-12)
    assert fm.yaw_error(PI - 0.05, -PI + 0.05) == pytest.approx(0.1)
    assert fm.yaw_error(0.0, PI) == pytest.approx(PI)
    assert fm.yaw_error(1.0, -0.5) == pytest.approx(1.5)
    assert np.all(fm.wrap_angle(np.linspace(-10, 10, 101)) >= -PI)
    assert np.all(fm.wrap_angle(np.linspace(-10, 10, 101)) < PI)


def test_yaw_error_symmetric_orders():
    assert fm.yaw_error(0.0, PI, symmetry_order=2) == pytest.approx(0.0, abs=1e-12)
    assert fm.yaw_error(0.0, PI / 2, symmetry_order=4) == pytest.approx(0.0, abs=1e-12)
    assert fm.yaw_error(0.0, PI / 2, symmetry_order=2) == pytest.approx(PI / 2)
    assert fm.yaw_error(0.1, PI - 0.1, symmetry_order=2) == pytest.approx(0.2)


def test_T_has_no_rotational_symmetry():
    assert fm.rotational_symmetry_order() == 1
    # no proper rotation maps the T onto itself
    # 180deg about the bar centre: only the bar (0.0027 m^2) overlaps -> IoU = 0.0027/0.0051
    assert fm.t_iou((0, 0, 0), (0, 0, PI)) == pytest.approx(0.0027 / 0.0051)
    # but the mirror (reflection y->-y) maps T onto itself -> footprint vertex set invariant
    o = fm.t_outline()
    refl = o * np.array([1, -1])
    assert {tuple(np.round(v, 9)) for v in o} == {tuple(np.round(v, 9)) for v in refl}


def test_quat_conventions_match_env_axis_angle():
    yaws = np.linspace(-PI + 0.02, PI - 0.02, 37)  # |aa_z| in (pi, 3.15) for |yaw|>pi-0.008 is still unclamped
    q = fm.quat_xyzw_from_yaw(yaws)
    assert np.allclose(fm.yaw_from_quat_xyzw(q), yaws)
    assert np.allclose(fm.yaw_from_quat_xyzw(-q), yaws)  # double cover
    aa = fm.quat2axisangle_np(q)
    assert np.allclose(aa[:, :2], 0) and np.allclose(aa[:, 2], yaws)  # w >= 0: aa_z == yaw
    aa_neg = fm.quat2axisangle_np(-q)  # w < 0: |aa_z| = 2pi - |yaw| > pi
    m = np.abs(yaws) > 1e-2
    assert np.all(np.abs(aa_neg[m, 2]) > PI)
    assert np.allclose(fm.wrap_angle(aa_neg[m, 2]), yaws[m])
    # after the env's +-3.15 obs clamp those become unobservable
    yaw_c, valid = fm.yaw_from_state_aa_z(np.clip(aa_neg[m, 2], -3.15, 3.15))
    assert not valid.any()
    _, valid2 = fm.yaw_from_state_aa_z(np.clip(aa[:, 2], -3.15, 3.15))
    assert valid2.all()


def test_iou_known_offsets():
    assert fm.t_iou((0.1, -0.2, 0.7), (0.1, -0.2, 0.7)) == pytest.approx(1.0)
    assert fm.t_iou((0, 0, 0), (0, 0, 2 * PI)) == pytest.approx(1.0)
    assert fm.t_iou((0, 0, 0), (1.0, 0, 0)) == 0.0
    # pure y-shift d (< 0.02) : bar overlap 0.03*(0.09-d), stem overlap 0.06*(0.02-d)
    d = 0.005
    inter = 0.03 * (0.09 - d) + 0.06 * (0.02 - d)
    assert fm.t_iou((0, 0, 0), (0, d, 0)) == pytest.approx(inter / (2 * 0.0039 - inter))
    # pure x-shift d (< 0.03): bar 0.09*(0.03-d) + stem-stem 0.02*(0.06-d) + stem(B)? bar(A)-stem(B)=0 for d<... compute brute force
    rng = np.random.default_rng(0)
    pts = rng.uniform([-0.1, -0.1], [0.15, 0.1], size=(400000, 2))

    def inside(p, pose):
        x, y, t = pose
        c, s = np.cos(t), np.sin(t)
        q = (p - [x, y]) @ np.array([[c, -s], [s, c]])  # world -> body
        bar = (np.abs(q[:, 0]) <= 0.015) & (np.abs(q[:, 1]) <= 0.045)
        stem = (q[:, 0] >= 0.015) & (q[:, 0] <= 0.075) & (np.abs(q[:, 1]) <= 0.01)
        return bar | stem
    for pa, pb in [((0, 0, 0), (0.01, 0.0, 0.0)), ((0, 0, 0), (0.0, 0.0, 0.3)), ((0.01, -0.005, 0.2), (-0.005, 0.01, -0.4))]:
        ia, ib = inside(pts, pa), inside(pts, pb)
        mc = (ia & ib).sum() / (ia | ib).sum()
        assert fm.t_iou(pa, pb) == pytest.approx(mc, abs=0.01)


def test_fullpose_success_and_state_interface():
    xy = np.array([[0.0, 0.0], [0.1, 0.1]])
    g = np.array([[0.015, 0.0], [0.1, 0.1]])
    r = fm.fullpose_success(xy, np.array([0.0, 3.1]), g, np.array([0.25, -3.1]))
    assert r["obj_success"].tolist() == [True, True] and r["success"]
    r = fm.fullpose_success(xy, np.array([0.0, 3.1]), g, np.array([0.35, -3.1]))
    assert r["obj_success"].tolist() == [False, True] and r["success_frac"] == 0.5
    r = fm.fullpose_success(xy, np.array([0.0, 0.0]), g + [0.03, 0], np.array([0.0, 0.0]))
    assert r["obj_success"].tolist() == [False, False]
    # state rows: [x, y, aa_z, onehot(2)] with eef row 0; clamped yaw -> failure
    s = np.array([[0, 0, 0.2, 1, 0], [0.05, 0.05, 3.15, 0, 1]], dtype=np.float32)
    sg = np.array([[0, 0, 0.2, 1, 0], [0.05, 0.05, 3.1, 0, 1]], dtype=np.float32)
    assert not fm.success_from_state(s, sg, 1)["success"]
    s[1, 2] = 3.1
    assert fm.success_from_state(s, sg, 1)["success"]


def test_legacy_matches_wrapper_formula():
    ok, o = fm.legacy_ori_only_success(np.array([3.0, -3.0, 0.1]), np.array([-3.0, 3.0, 0.45]))
    assert np.allclose(o, [2 * PI - 6.0, 2 * PI - 6.0, 0.35]) and ok.tolist() == [True, True, False]
