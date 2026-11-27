"""CPU tests for fullpose_expert_r1 (gates_expert_r1.json) and the parallel expert pool. No Isaac Gym, no CUDA.

1. escalation: a push that never executes escalates the commanded displacement x2 per step up to ESC_MAX, then bans
   the contact after N_INEFF_AT_MAX more ineffective pushes; |a| <= 1 throughout; an executed push de-escalates.
2. z action: a_z = clip((1.045 - z) / 0.10875, -0.30, 0.05); xy-only input gives a_z = 0.
3. workspace: over random scenes no commanded target has x < X_MIN_MEAS; UNREACHABLE only when candidates were dropped
   by the workspace.
4. closed loop in a CPU stand-in with the two measured PhysX effects (near-T deadband: commands < 10 mm do not move the
   EE when its disc touches the T; -x commands execute 10% for x < -0.19 and 55% in [-0.19, -0.15)): original vs r1
   success on development seeds 501-504 (NOT validation seeds). Report only (no threshold).
5. pool determinism: run_batch serial vs ExpertPool(4 workers) give identical actions / phases / poses / stats.
Run: CUDA_VISIBLE_DEVICES="" python experiments/v2/pusht/test_expert_r1.py"""
import json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import collect_fullpose as cf  # noqa: E402
import fullpose_expert as fe  # noqa: E402
import fullpose_expert_r1 as r1  # noqa: E402


def test_escalation():
    ex = r1.FullPoseExpertR1(1)
    pose = np.array([[0.05, 0.05, 0.3]]); goal = np.array([[0.12, 0.10, 1.2]])
    ee = np.array([0.15, -0.05, 1.05])
    # drive until the first PUSH (teleport the EE to the commanded targets = perfect execution in free space)
    for _ in range(60):                                       # execute perfectly (T static) until the EE touches the T
        a, ph = ex.act(ee, pose, goal)
        if ph == "PUSH" and fe.sdf_body(fe.to_body(pose[0], ee[None, :2]))[0] < fe.R_EE + 0.002:
            break
        step = a[:2] * fe.M_PER_UNIT * fe.GAIN
        if ph == "PUSH":   # stop at contact
            free = fe.sdf_body(fe.to_body(pose[0], ee[None, :2]))[0] - fe.R_EE
            step = step * min(1.0, max(free, 0.0) / max(np.linalg.norm(step), 1e-9))
        ee = ee + np.r_[step, 0]
    assert ph == "PUSH", ph
    mags = [np.linalg.norm(a[:2])]; levels = [ex.esc]; commit0 = ex.commit
    for _ in range(12):                                       # the EE never moves: every push ineffective
        a, ph = ex.act(ee, pose, goal)
        assert np.all(np.abs(a) <= 1.0 + 1e-6)
        mags.append(np.linalg.norm(a[:2])); levels.append(ex.esc)
        if ex.stats["esc_bans"]:
            break
    assert ex.stats["escalations"] == r1.ESC_MAX and ex.stats["esc_bans"] == 1, ex.stats
    assert levels[:r1.ESC_MAX + 1] == list(range(r1.ESC_MAX + 1)), levels
    assert all(mags[k + 1] >= min(1.0, 1.9 * mags[k]) - 1e-6 for k in range(r1.ESC_MAX)), mags
    assert ex.commit != commit0 or ex.commit is None
    # an executed push de-escalates
    ex2 = r1.FullPoseExpertR1(1); ex2.esc = 2
    ex2.prev = (ee[:2].copy(), np.array([0.01, 0.0]), "PUSH", 0)
    ex2.act(ee + np.array([0.01, 0, 0]), pose, goal)
    assert ex2.esc <= 1   # de-escalated (and reset to 0 if the planner picks a new contact)
    print("PASS escalation: levels", levels[:r1.ESC_MAX + 1], "|a|", np.round(mags[:r1.ESC_MAX + 2], 3), "then ban + switch")


def test_z():
    ex = r1.FullPoseExpertR1(1); pose = np.array([[0.05, 0.05, 0.3]]); goal = np.array([[0.12, 0.10, 1.2]])
    for z in (1.03, 1.045, 1.05, 1.06, 1.08, 1.2):
        a, _ = r1.FullPoseExpertR1(1).act(np.array([0.15, -0.05, z]), pose, goal)
        assert abs(a[2] - np.clip((1.045 - z) / 0.10875, -0.30, 0.05)) < 1e-6 and -0.3 - 1e-6 <= a[2] <= 0.05 + 1e-6
    a, _ = ex.act(np.array([0.15, -0.05]), pose, goal)
    assert a[2] == 0.0
    print("PASS z action within [-0.30, 0.05] (demo 1-99%: [-0.374, 0.056])")


def test_workspace():
    rng = np.random.RandomState(0); n_unr = 0; n = 0
    for _ in range(300):
        p = np.array([[rng.uniform(-0.15, 0.15), rng.uniform(-0.2, 0.2), rng.uniform(-np.pi, np.pi)]])
        g = np.array([[rng.uniform(-0.15, 0.15), rng.uniform(-0.2, 0.2), rng.uniform(-np.pi, np.pi)]])
        ee = np.array([rng.uniform(-0.17, 0.25), rng.uniform(-0.3, 0.3), 1.05])
        ex = r1.FullPoseExpertR1(1); a, ph = ex.act(ee, p, g); n += 1
        tgt = ee[:2] + a[:2] * fe.M_PER_UNIT * fe.GAIN
        assert tgt[0] >= r1.X_MIN_MEAS - 1e-6 or a[0] >= -1e-6, (ee, a)
        if ph == "UNREACHABLE":
            n_unr += 1; assert ex._ws_dropped > 0
    print("PASS workspace: no target below x = %.2f; UNREACHABLE %d/%d first-step scenes" % (r1.X_MIN_MEAS, n_unr, n))


class DeadbandMock(cf.MockAdapter):
    """MockAdapter + the two measured PhysX effects (see module doc)."""

    def step(self, a):
        a = np.array(a, np.float64)
        for e in range(self.num_envs):
            d = cf.fe.M_PER_UNIT * a[e, :2] * self.gain
            near = min(fe.sdf_body(fe.to_body(p, self.ee[e][None]))[0] for p in self.poses[e]) < fe.R_EE + 0.003
            if near and np.linalg.norm(d) < 0.010:
                a[e, :2] = 0.0
            x = self.ee[e, 0]
            if a[e, 0] < 0:
                a[e, 0] *= 0.10 if x < -0.19 else (0.55 if x < -0.15 else 1.0)
        return super().step(a)


def closed_loop(expert_cls, seeds, T=150, nE=16):
    succ = []
    for sd in seeds:
        b = cf.run_batch(DeadbandMock(T, nE), T, sd, expert_cls=expert_cls)
        succ.append(b["fp_success_t"][:, -1])
    s = np.concatenate(succ); return float(s.mean()), int(s.sum()), len(s)


def test_closed_loop():
    seeds = (501, 502, 503, 504)
    o = closed_loop(fe.FullPoseExpert, seeds); n = closed_loop(r1.FullPoseExpertR1, seeds)
    print("REPORT closed loop (deadband + workspace stand-in, dev seeds 501-504, T=150): original %.3f (%d/%d), r1 %.3f (%d/%d)" % (o + n))
    return dict(original=o, r1=n)


def test_pool():
    from expert_pool import ExpertPool
    T, nE = 60, 8
    ser = cf.run_batch(DeadbandMock(T, nE), T, 777, expert_cls=r1.FullPoseExpertR1)
    pool = ExpertPool(4, "fullpose_expert_r1", "FullPoseExpertR1")
    try:
        par = cf.run_batch(DeadbandMock(T, nE), T, 777, expert_cls=r1.FullPoseExpertR1, pool=pool)
    finally:
        pool.close()
    for k in ("actions", "phase", "poses", "ee", "fp_success_t", "expert_stats"):
        assert np.array_equal(ser[k], par[k]), k
    print("PASS pool determinism: serial == 4-worker pool (actions, phases, poses, EE, success, expert stats)")


if __name__ == "__main__":
    test_escalation(); test_z(); test_workspace(); test_pool()
    rep = test_closed_loop()
    json.dump(rep, open(os.path.join(HERE, "results", "expert_r1_cpu_closed_loop.json"), "w"), indent=1)
    print("ALL PASS")
