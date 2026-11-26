"""CPU tests for the scripted full-pose PushT expert (fullpose_expert.py) in a pure-numpy kinematic / quasi-static
stand-in world, in the spirit of experiments/v2/corrective/test_teacher_v3.py.

World model: the EE executes GAIN_W x the commanded displacement (+ optional N(0, sigma) noise) along a straight line,
clipped to the reach box; the T is a rigid planar body pushed quasi-statically by the EE disc (sim_push). The expert
plans with NOMINAL parameters (uniform pressure, mu = 0.3, gain 0.87); the 'mismatch' worlds change the contact
friction, the pressure distribution (COF shifted, limit-surface ratio changed), the EE gain and add execution noise,
so the expert's internal model is wrong. Episodes mirror the env sampler (isaac_panda_push_env._reset_init_cube_state):
T origin and goal origin ~ U(+-0.15, +-0.20), yaws ~ U(-pi, pi) independent, T origin >= 0.099 m from the EE start
(0, 0) (the measured EE start in the 1T demos). Success = fullpose_metric primary (pos <= 0.02 m, yaw <= 0.3 rad) at
the final step.

WHAT THIS DOES NOT TEST: PhysX contact (two finger pads, not a disc), inertia / sliding after release, tipping, T-T
and table-edge contact, OSC transients, the env's +-3.15 yaw clamp. It validates planning logic and convergence under
a model the expert does not exactly share; the real-simulator acceptance gate is listed in readiness.json.
Run: python experiments/v2/pusht/test_fullpose_expert.py [--n 120] [--json out.json]"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fullpose_expert as fe  # noqa: E402
from fullpose_metric import fullpose_success, wrap_angle  # noqa: E402

WORLDS = {
    "nominal": dict(params=fe.NOMINAL, gain=0.87, noise=0.0),
    "mu0.1_gain0.80": dict(params=dict(fe.NOMINAL, mu=0.1), gain=0.80, noise=0.002),
    "mu0.8_gain0.95": dict(params=dict(fe.NOMINAL, mu=0.8), gain=0.95, noise=0.002),
    "cof_shift_stem": dict(params=dict(fe.friction_params(lambda p: 1 + 12 * p[:, 0]), mu=0.5), gain=0.87, noise=0.003),
    "cof_shift_bar": dict(params=dict(fe.friction_params(lambda p: 1 + 25 * np.abs(p[:, 1])), mu=0.2), gain=0.87,
                          noise=0.003),
}


def sample_episode(rng, n_obj=1):
    while True:
        poses = np.c_[rng.uniform([-0.15, -0.2], [0.15, 0.2], (n_obj, 2)), rng.uniform(-np.pi, np.pi, n_obj)]
        goals = np.c_[rng.uniform([-0.15, -0.2], [0.15, 0.2], (n_obj, 2)), rng.uniform(-np.pi, np.pi, n_obj)]
        if np.min(np.linalg.norm(poses[:, :2], axis=1)) < 0.099:
            continue
        if n_obj > 1 and (min(np.linalg.norm(poses[a, :2] - poses[b, :2]) for a in range(n_obj) for b in range(a)) < 0.17
                          or min(np.linalg.norm(goals[a, :2] - goals[b, :2]) for a in range(n_obj) for b in range(a)) < 0.17):
            continue
        return poses, goals


def run_episode(poses, goals, world, T, rng):
    poses = poses.copy(); ee = np.zeros(2); ex = fe.FullPoseExpert(len(poses)); log = dict(phases=[], transit_moves=0,
                                                                                      off_table=False, t_success=None,
                                                                                      a_ok=True)
    for t in range(T):
        a, ph = ex.act(ee, poses, goals)
        log["a_ok"] &= bool(np.all(np.abs(a) <= 1.0) and a[2] == 0.0)
        d = world["gain"] * fe.M_PER_UNIT * a[:2] + rng.normal(0, world["noise"], 2) * (np.linalg.norm(a[:2]) > 0)
        d = np.clip(ee + d, -fe.REACH, fe.REACH) - ee
        before = poses.copy()
        for j in range(len(poses)):   # every T reacts to the EE disc (T-T contact not modelled)
            poses[j], _, _ = fe.sim_push(poses[j], ee, d, world["params"])
        ee = ee + d
        moved = np.linalg.norm(poses[:, :2] - before[:, :2], axis=1) + 0.03 * np.abs(wrap_angle(poses[:, 2] - before[:, 2]))
        if ph in ("TRANSIT", "ESCAPE") and np.max(moved) > 0.002:
            log["transit_moves"] += 1
        if ph == "PUSH" and len(poses) > 1:
            log.setdefault("push_hit_other", 0)
            log["push_hit_other"] += int(any(moved[k] > 0.002 for k in range(len(poses)) if k != ex.active))
        log["off_table"] |= not all(fe.on_table(p) for p in poses)
        log["phases"].append(ph)
        s = fullpose_success(poses[:, :2], poses[:, 2], goals[:, :2], goals[:, 2])["success"]
        if s and log["t_success"] is None:
            log["t_success"] = t + 1
        log.setdefault("succ_at", {})
        for L in (50, 100, 150, 200):
            if t + 1 == L:
                log["succ_at"][L] = bool(s)
    log["final"] = fullpose_success(poses[:, :2], poses[:, 2], goals[:, :2], goals[:, 2])
    return log


def evaluate(world_name, n, seed, n_obj=1, T=200):
    rng = np.random.RandomState(seed); world = WORLDS[world_name]; L = []
    for _ in range(n):
        p, g = sample_episode(rng, n_obj); L.append(run_episode(p, g, world, T, rng))
    ts = [l["t_success"] for l in L if l["t_success"] is not None]
    steps = sum(len(l["phases"]) for l in L)
    out = dict(world=world_name, n_obj=n_obj, n=n, **{"success@%d" % k: float(np.mean([l["succ_at"].get(k, False) for l in L]))
                                                     for k in (50, 100, 150, 200) if k <= T},
               ever_success=len(ts) / n, steps_to_first_success_median=float(np.median(ts)) if ts else None,
               steps_to_first_success_p90=float(np.percentile(ts, 90)) if ts else None,
               transit_step_disturbance_frac=sum(l["transit_moves"] for l in L) / steps,
               off_table_frac=float(np.mean([l["off_table"] for l in L])), actions_in_bounds=all(l["a_ok"] for l in L),
               final_pos_err_median=float(np.median([l["final"]["pos_err"].max() for l in L])),
               final_yaw_err_median=float(np.median([l["final"]["yaw_err"].max() for l in L])),
               phase_frac={ph: sum(l["phases"].count(ph) for l in L) / steps for ph in fe.PHASES})
    if n_obj > 1:
        out["push_steps_disturbing_other_T"] = sum(l.get("push_hit_other", 0) for l in L) / max(
            1, sum(l["phases"].count("PUSH") for l in L))
    return out


# ----------------------------------------------------------------------------- unit tests
def test_model_pure_translation_at_cof_line():
    """Pushing through the COF along a symmetry-free direction with sticking -> (almost) pure translation."""
    p = fe.NOMINAL; r = np.array([-0.03, 0.0]); V = fe.qs_twist(r, np.array([1.0, 0]), np.array([1.0, 0]), p["mu"], p["c"])
    assert abs(V[2]) < 1e-9 and V[0] > 0 and abs(V[1]) < 1e-9


def test_model_offset_push_rotates_correct_sign():
    p = fe.NOMINAL; V = fe.qs_twist(np.array([-0.02, 0.04]), np.array([1.0, 0]), np.array([1.0, 0]), p["mu"], p["c"])
    assert V[2] < 0 and V[0] > 0   # push +x above the COF -> clockwise


def test_model_frictionless_slides():
    """mu = 0: the T can only be pushed along the contact normal (tangential pusher velocity is lost)."""
    p = fe.NOMINAL; r = np.array([-0.03, 0.0]); V = fe.qs_twist(r, np.array([1.0, 0]), _u([1.0, 1.0]), 0.0, p["c"])
    assert abs(V[1]) < 1e-9 and V[0] > 0


def _u(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def test_sim_no_penetration_and_no_contact_no_motion():
    rng = np.random.RandomState(0)
    for _ in range(200):
        pose = np.r_[rng.uniform(-0.1, 0.1, 2), rng.uniform(-np.pi, np.pi)]
        ee = pose[:2] + _u(rng.normal(size=2)) * 0.12; d = (pose[:2] - ee) * rng.uniform(0.2, 1.2)
        p2, e2, moved = fe.sim_push(pose, ee, d, fe.NOMINAL)
        assert fe.sdf_body(fe.to_body(p2, e2[None]))[0] >= fe.R_EE - 2e-3
        far = ee + _u(ee - pose[:2]) * 0.05; p3, _, m3 = fe.sim_push(pose, ee, far - ee, fe.NOMINAL)
        assert not m3 and np.allclose(p3, pose)


def test_candidates_cover_all_sides():
    n = fe.CAND_N; assert len(fe.CAND_C) >= 20
    for v in ([1, 0], [-1, 0], [0, 1], [0, -1]):
        assert np.any(np.all(np.isclose(n, v), axis=1)), v


def test_transit_never_cuts_through_T():
    rng = np.random.RandomState(1); bad = 0; n = 0
    for _ in range(300):
        pose = np.r_[rng.uniform(-0.1, 0.1, 2), rng.uniform(-np.pi, np.pi)]
        ee = pose[:2] + _u(rng.normal(size=2)) * rng.uniform(0.06, 0.15)
        if fe.sdf_body(fe.to_body(pose, ee[None]))[0] < fe.R_EE + fe.CLR:
            continue
        i = rng.randint(len(fe.CAND_C)); q = fe.to_world(pose, fe.CAND_C[i]) + fe._rot(fe.CAND_N[i], pose[2]) * (fe.R_EE + fe.STANDOFF)
        ex = fe.FullPoseExpert(1); tgt, ph = ex._transit(ee, q, fe._rot(fe.CAND_N[i], pose[2]), 0, [pose]); n += 1
        bad += not fe.seg_clear(ee, tgt, [pose], fe.R_EE + 1e-3)
    assert bad == 0, (bad, n)


def test_closed_loop_nominal_and_mismatch(n=None, seed=7, store=None):  # seed 0 was used while developing
    n = n or 60; res = {}
    for w in WORLDS:
        res[w] = evaluate(w, n, seed); print(json.dumps(res[w]))
    if store is not None:
        store["1T"] = res
    assert all(r["actions_in_bounds"] for r in res.values())
    assert res["nominal"]["success@150"] >= 0.90, res["nominal"]
    assert min(r["success@150"] for r in res.values()) >= 0.70
    assert max(r["transit_step_disturbance_frac"] for r in res.values()) <= 0.05
    assert max(r["off_table_frac"] for r in res.values()) <= 0.02


def test_two_T_sequential(n=None, seed=8, store=None):
    n = n or 20; r = evaluate("nominal", n, seed, n_obj=2, T=300); print(json.dumps(r))
    if store is not None:
        store["2T_nominal"] = r
    assert r["actions_in_bounds"] and r["ever_success"] >= 0.6


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=None); ap.add_argument("--json", default=None)
    a = ap.parse_args(); store = {}; fails = 0; t0 = time.time()
    for nm, f in list(globals().items()):
        if nm.startswith("test_"):
            try:
                if nm in ("test_closed_loop_nominal_and_mismatch", "test_two_T_sequential"):
                    f(n=a.n if nm.startswith("test_closed") else (max(a.n // 4, 10) if a.n else None), store=store)
                else:
                    f()
                print("PASS", nm, flush=True)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", nm, repr(e)[:600], flush=True)
    print("wall_s %.0f" % (time.time() - t0))
    if a.json:
        json.dump(dict(results=store, fails=fails), open(a.json, "w"), indent=1)
    sys.exit(1 if fails else 0)
