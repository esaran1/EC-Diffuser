"""CPU tests for the opt-in full-pose env patch and collect_fullpose.py (no Isaac Gym, no CUDA).

1. schema: the 1T reference buffer (ecdiffuser-data/push_t/1T/panda_push_replay_buffer_dlp.pkl) matches
   collect_fullpose.schema(50); the collector's writer output (mock env) matches the reference key order, trailing
   shapes and dtypes, satisfies the reference's semantic identities (constant goals, rewards[t] = legacy reward of
   state_observations[t+1], info_goals_reached == (info_goal_success_frac == 1), terminals 0) and loads through
   diffuser/datasets/buffer.ReplayBuffer.
2. expert loop: run_batch with the mock adapter (nominal and a mismatched world) through the action interface.
3. CLI: main(--dry_run) end to end, chunk resume, --keep success, --success legacy.
4. flag-off identity: IsaacPandaPush._update_states / _set_init_states / _reset_init_cube_state and
   IsaacPandaPushGoalSB3Wrapper.reset / step, executed from the git HEAD source and from the working tree on stub
   objects (CPU torch), give identical results with fullPose off; with it on they show the intended P1/P2/P3/P5
   behaviour.
Run: CUDA_VISIBLE_DEVICES="" python experiments/v2/pusht/test_collect_fullpose.py [--skip_ref]"""
import argparse, ast, importlib.util, os, pickle, subprocess, sys, tempfile, types
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import collect_fullpose as cf  # noqa: E402
import fullpose_expert as fe  # noqa: E402
from fullpose_metric import wrap_angle, yaw_from_quat_xyzw  # noqa: E402


def legacy_reward(a, g):  # isaac_env_wrappers.compute_reward, push_t branch, reward_scale 2.0
    a, g = a / np.pi, g / np.pi
    d = np.minimum(np.minimum(np.abs(a - g), np.abs(a - (g + 2))), np.abs((a + 2) - g))
    return -2.0 * d.mean(-1)


# ----------------------------------------------------------------------------- 1. schema
def test_reference_schema():
    d = pickle.load(open(cf.REF_1T, "rb"))
    assert not cf.check_schema(d, 50), cf.check_schema(d, 50)
    ref = {k: (v.shape[1:], str(v.dtype)) for k, v in d.items()}
    del d
    print("PASS reference 1T schema == collect_fullpose.schema(50)")
    return ref


def mock_batches(T, nE=4, seeds=(11, 12), **kw):
    return [cf.run_batch(cf.MockAdapter(T, nE, **kw), T, s) for s in seeds]


def test_writer(ref=None):
    T = 50
    batches = mock_batches(T)
    buf, cat = cf.to_replay_buffer(batches, "fullpose")
    assert not cf.check_schema(buf, T), cf.check_schema(buf, T)
    if ref is not None:
        assert list(buf.keys()) == list(ref.keys())
        for k, (shp, dt) in ref.items():
            assert buf[k].shape[1:] == shp and str(buf[k].dtype) == dt, (k, buf[k].shape, buf[k].dtype, shp, dt)
    so, sg = buf["state_observations"], buf["state_goals"]
    assert np.abs(buf["goals"] - buf["goals"][:, :1]).max() == 0 and np.abs(sg - sg[:, :1]).max() == 0
    assert np.abs(legacy_reward(so[:, 1:, 1:, 2], sg[:, 1:, 1:, 2]) - buf["rewards"][:, :-1, 0]).max() < 1e-5
    assert (buf["info_goals_reached"] == (buf["info_goal_success_frac"] == 1)).all()
    assert (buf["terminals"] == 0).all() and np.allclose(so[:, 0, 0, :2], [-0.002, 0.0])
    assert np.allclose(so[..., 3:], np.eye(2)) and np.allclose(so[..., 1, :2], cat["poses"][:, :T, 0, :2], atol=1e-6)
    assert (buf["info_goals_reached"] == cat["fp_success_t"][:, -1]).all()
    leg, _ = cf.to_replay_buffer(batches, "legacy")
    assert (leg["info_goal_success_frac"] == cat["legacy_frac_t"][:, -1]).all()
    # loads through the training buffer exactly like the original pkl
    spec = importlib.util.spec_from_file_location("ec_buffer", os.path.join(ROOT, "diffuser/diffuser/datasets/buffer.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "b.pkl"); pickle.dump(buf, open(p, "wb"))
        rb = m.ReplayBuffer(5000, T, 0); rb.load_paths_from_pickle(p); rb.finalize()
        assert rb["observations"].shape == buf["observations"].shape and (rb["path_lengths"] == T).all()
        assert len(rb.successful_episode_idxes) == int(buf["info_goals_reached"].sum())
    print("PASS writer: schema/dtypes/key order == reference, semantic identities, ReplayBuffer load")


# ----------------------------------------------------------------------------- 2. expert loop
def test_expert_loop():
    T = 60
    for name, kw in (("nominal", {}), ("mu0.1_gain0.80_noise2mm", dict(gain=0.80, noise=0.002, params=dict(fe.NOMINAL, mu=0.1)))):
        bs = mock_batches(T, nE=8, seeds=(101,), **kw); b = bs[0]
        assert np.all(np.abs(b["actions"]) <= 1.0) and np.all(b["actions"][..., 2] == 0.0)
        assert b["observations"].shape == (8, T, cf.N_PART, cf.N_FEAT) and b["poses"].shape == (8, T + 1, 1, 3)
        assert set(np.unique(b["phase"])) <= set(range(len(fe.PHASES)))
        # observation t is the state BEFORE action t: EE moves between t and t+1 only if the action is non-zero
        moved = np.linalg.norm(np.diff(b["ee"], axis=1), axis=-1) > 1e-9
        assert (moved <= (np.linalg.norm(b["actions"][..., :2], axis=-1) > 0)).all()
        sr = b["fp_success_t"][:, -1].mean()
        assert sr >= 0.85, (name, sr)
        print("PASS expert loop (%s): full-pose success %.2f, actions in bounds, a_z = 0" % (name, sr))


# ----------------------------------------------------------------------------- 3. CLI
def test_cli():
    with tempfile.TemporaryDirectory() as td:
        args = ["--n", "6", "--envs", "4", "--seed", "3", "--T", "40", "--out", td, "--dry_run"]
        assert cf.main(args) == 0
        b1 = pickle.load(open(os.path.join(td, "panda_push_replay_buffer_dlp.pkl"), "rb"))
        mt = {f: os.path.getmtime(os.path.join(td, "chunks", f)) for f in os.listdir(os.path.join(td, "chunks"))}
        assert sorted(mt) == ["b0000.pkl", "b0001.pkl"] and len(b1["observations"]) == 6
        assert cf.main(args) == 0                                       # resume: no chunk recomputed
        assert mt == {f: os.path.getmtime(os.path.join(td, "chunks", f)) for f in mt}
        b2 = pickle.load(open(os.path.join(td, "panda_push_replay_buffer_dlp.pkl"), "rb"))
        assert all(np.array_equal(b1[k], b2[k]) for k in b1)
        assert cf.main(args + ["--keep", "success", "--success", "legacy"]) == 0
        sc = np.load(os.path.join(td, "fullpose_sidecar.npz"))
        b3 = pickle.load(open(os.path.join(td, "panda_push_replay_buffer_dlp.pkl"), "rb"))
        assert len(b3["observations"]) == int(sc["kept"].sum()) and sc["poses"].shape == (6, 41, 1, 3)
        with tempfile.TemporaryDirectory() as td2:                    # same seed -> identical data
            assert cf.main(["--n", "6", "--envs", "4", "--seed", "3", "--T", "40", "--out", td2, "--dry_run"]) == 0
            b4 = pickle.load(open(os.path.join(td2, "panda_push_replay_buffer_dlp.pkl"), "rb"))
            assert all(np.array_equal(b1[k], b4[k]) for k in b1)
    print("PASS CLI dry run: chunks, resume, determinism, --keep success, --success legacy")


# ----------------------------------------------------------------------------- 4. flag-off identity
def load_class(src, cls_name, extra_ns, fn_names=()):
    tree = ast.parse(src); ns = dict(np=np, torch=torch, **extra_ns)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in fn_names]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    cls.bases, cls.keywords = [], []
    exec(compile(ast.Module(body=body + [cls], type_ignores=[]), cls_name, "exec"), ns)
    return ns[cls_name], ns


def sources(fname):
    head = subprocess.run(["git", "-C", ROOT, "show", "HEAD:" + fname], capture_output=True, text=True, check=True).stdout
    return head, open(os.path.join(ROOT, fname)).read()


def flat_quats(n, rng, neg_frac=0.5):
    yaw = rng.uniform(-np.pi, np.pi, n)
    q = np.stack([np.zeros(n), np.zeros(n), np.sin(yaw / 2), np.cos(yaw / 2)], -1)
    q[rng.rand(n) < neg_frac] *= -1          # PhysX double cover
    return torch.tensor(q, dtype=torch.float32), yaw


def env_stub(Cls, full_pose, n=64, n_obj=2, seed=0):
    rng = np.random.RandomState(seed); s = object.__new__(Cls)
    s.full_pose, s.full_pose_min_dist_ee, s.full_pose_min_dist_obj = full_pose, 0.11, 0.17
    s.device, s.num_envs, s.cube_size, s.push_t, s.ordered_push = "cpu", n, 0.035, True, False
    s.goal_reset = s.adjacent_goals = s.sort_push = s.random_obj_num = False
    s.start_rotation_noise, s.table_dims, s._table_surface_pos = 0.0, [0.5, 0.6, 0.05], np.array([0.0, 0.0, 1.025])
    s.enable_camera_sensors = False; s.states = {f"cube{i+1}_size": torch.full((n,), 0.035) for i in range(n_obj)}
    root = torch.zeros(n, n_obj, 13)
    for j in range(n_obj):
        root[:, j, :3] = torch.tensor(rng.uniform(-0.2, 0.2, (n, 3)), dtype=torch.float32)
        root[:, j, 3:7], _ = flat_quats(n, rng)
    s._root = root
    s._obj_state_dict = {f"cube{j+1}": root[:, j] for j in range(n_obj)}
    s._init_obj_state_dict = {f"cube{j+1}": torch.tensor(rng.randn(n, 13), dtype=torch.float32) for j in range(n_obj)}
    s._q = torch.tensor(rng.randn(n, 9), dtype=torch.float32)
    q, _ = flat_quats(n, rng)
    s._eef_state = torch.cat([torch.tensor(rng.randn(n, 3), dtype=torch.float32), q, torch.zeros(n, 6)], -1)
    s._eef_lf_state = s._eef_rf_state = s._eef_state
    s.franka_default_eef_pos = torch.zeros(n, 13); s.franka_default_eef_pos[:, 0] = -0.002
    return s


def test_env_flag_identity():
    head, new = sources("isaac_panda_push_env.py")
    fns = ("axisangle2quat", "quat2axisangle")
    Old, _ = load_class(head, "IsaacPandaPush", {}, fns); New, _ = load_class(new, "IsaacPandaPush", {}, fns)
    assert head != new, "patch not applied?"
    # _update_states
    for fp in (False, True):
        o, w = env_stub(Old, fp), env_stub(New, fp)
        o._update_states(); w._update_states()
        same = all(torch.equal(o.states[k], w.states[k]) for k in o.states) and torch.equal(o._root, w._root)
        if not fp:
            assert same and set(o.states) == set(w.states), "flag off must be identical"
        else:
            for j in range(2):
                k = f"cube{j+1}"; q = w._obj_state_dict[k][:, 3:7].numpy()
                aa_new, aa_old = w.states[f"{k}_ori"][:, 2].numpy(), o.states[f"{k}_ori"][:, 2].numpy()
                assert np.abs(aa_new).max() <= np.pi + 1e-5 and np.abs(aa_old).max() > np.pi  # old: w<0 -> |aa_z| in (pi, 2pi)
                assert np.abs(wrap_angle(aa_new - yaw_from_quat_xyzw(q))).max() < 1e-4
                assert torch.equal(w.states[f"{k}_quat"], o.states[f"{k}_quat"])          # raw quaternion unchanged
            assert torch.equal(o._root, w._root)
    # _set_init_states with (n, 2) xy (the only legacy call shape)
    ids = torch.arange(10, 40)
    xy = {f"cube{j+1}": np.random.RandomState(j).uniform(-0.1, 0.1, (30, 2)).astype(np.float32) for j in range(2)}
    for fp in (False, True):
        o, w = env_stub(Old, fp), env_stub(New, fp)
        o._set_init_states(ids, xy); w._set_init_states(ids, xy)
        assert all(torch.equal(o._init_obj_state_dict[k], w._init_obj_state_dict[k]) for k in xy)
    # flag on: (n, 3) [x, y, yaw]
    w = env_stub(New, True); before = {k: v.clone() for k, v in w._init_obj_state_dict.items()}
    yaw = np.random.RandomState(5).uniform(-np.pi, np.pi, 30)
    w._set_init_states(ids, {k: np.c_[v, yaw].astype(np.float32) for k, v in xy.items()})
    for k in xy:
        s = w._init_obj_state_dict[k]
        assert torch.allclose(s[ids, :2], torch.tensor(xy[k])) and torch.allclose(s[ids, 2], torch.tensor(1.025 + 0.0175))
        assert np.abs(wrap_angle(yaw_from_quat_xyzw(s[ids, 3:7].numpy()) - yaw)).max() < 1e-5 and (s[ids, 7:] == 0).all()
        mask = torch.ones(64, dtype=torch.bool); mask[ids] = False
        assert torch.equal(s[mask], before[k][mask])
    # _reset_init_cube_state: identical RNG stream / samples with the flag off
    for fp in (False, True):
        res = []
        for C in (Old, New):
            s = env_stub(C, fp, n=256); torch.manual_seed(7)
            for k in ("cube1", "cube2"):
                s._reset_init_cube_state(k, torch.arange(256))
            res.append(s)
        same = all(torch.equal(res[0]._init_obj_state_dict[k], res[1]._init_obj_state_dict[k]) for k in ("cube1", "cube2"))
        assert same if not fp else not same
    s = res[1]; c1, c2 = s._init_obj_state_dict["cube1"][:, :2], s._init_obj_state_dict["cube2"][:, :2]
    ee = s.franka_default_eef_pos[:, :2]
    assert (torch.linalg.norm(c1 - ee, dim=-1) >= 0.11).all() and (torch.linalg.norm(c2 - ee, dim=-1) >= 0.11).all()
    assert (torch.linalg.norm(c1 - c2, dim=-1) >= 0.17).all()
    o = res[0]; d_old = torch.linalg.norm(o._init_obj_state_dict["cube1"][:, :2] - ee, dim=-1)
    assert d_old.min() >= 4 * 0.035 * np.sqrt(2) / 2 - 1e-6     # legacy gap 0.099 m
    print("PASS env flag-off identity (_update_states, _set_init_states, _reset_init_cube_state); flag-on P1/P2/P3")


class StubInner:
    """Minimal IsaacPandaPush stand-in for the wrapper: obs_buf layout [eef_pos, eef_ori, T_pos, T_ori] (n, 4, 3)."""

    def __init__(self, n=8, full_pose=False, seed=0):
        self.num_envs, self.num_objects, self.num_goal_objects, self.push_t = n, 1, 1, True
        self.random_obj_num, self.cube_size, self.goal_reset, self.k, self.device = False, 0.035, False, 0, "cpu"
        self.full_pose = full_pose; self.rng = np.random.RandomState(seed)

    def _od(self):
        self.k += 1
        o = torch.tensor(self.rng.uniform(-0.2, 0.2, (self.num_envs, 4, 3)), dtype=torch.float32)
        o[:, 3, 2] = torch.tensor(self.rng.uniform(-3.14, 3.14, self.num_envs), dtype=torch.float32)
        if self.k % 3 == 0:
            o[:, 2, :2] = self.goal_xy; o[:, 3, 2] = self.goal_yaw + 0.05        # some successes
        med = torch.tensor(self.rng.randint(0, 255, (self.num_envs, 2, 3, 8, 8)), dtype=torch.uint8)
        return {"obs": o, "media": med}

    def reset(self, set_init_states=None):
        od = self._od()
        if self.goal_reset:
            self.goal_xy, self.goal_yaw = od["obs"][:, 2, :2].clone(), od["obs"][:, 3, 2].clone()
        return od

    def get_init_obj_state_dict(self):
        return {"cube1": torch.zeros(self.num_envs, 13)}

    def step(self, action):
        return self._od(), torch.zeros(self.num_envs), torch.zeros(self.num_envs, dtype=torch.bool), {}


class StubDLP:
    def encode_all(self, x, deterministic=True):
        b = x.shape[0]; f = x.reshape(b, -1)[:, :20].float()
        return dict(z=torch.stack([f, -f], -1), mu_scale=torch.stack([f, f], -1), mu_depth=f[..., None],
                    mu_features=torch.stack([f] * 4, -1), obj_on=f.sigmoid())

    def to(self, d):
        return self


def wrapper_stub(Cls, full_pose, obs_mode):
    w = object.__new__(Cls); w.env = StubInner(full_pose=full_pose); w.device = "cpu"; w.num_envs = 8
    w.obs_mode, w.n_views, w.smorl, w.collect_images = obs_mode, 2, False, True
    w.reward_scale, w.dist_threshold, w.ori_threshold, w.only_ori_reward = 2.0, np.sqrt(2) * 0.035, 0.3, False
    w.latent_rep_model = StubDLP()
    return w


def run_wrapper(w, steps=4):
    out = [w.reset()]
    for t in range(steps):
        out.append(w.step(np.full((8, 3), 0.1 * t, np.float32)))
    return out


def eq(a, b):
    if isinstance(a, dict):
        return set(a) == set(b) and all(eq(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    return np.array_equal(np.asarray(a), np.asarray(b))


def test_wrapper_flag_identity():
    head, new = sources("isaac_env_wrappers.py")
    gd = {}; t = ast.parse(open(os.path.join(ROOT, "dlp_utils.py")).read())
    exec(compile(ast.Module(body=[n for n in t.body if isinstance(n, ast.FunctionDef) and n.name == "get_dlp_rep"], type_ignores=[]),
                 "dlp_utils", "exec"), dict(torch=torch), gd)
    from copy import deepcopy
    extra = dict(deepcopy=deepcopy, get_dlp_rep=gd["get_dlp_rep"], spaces=None)
    Old, _ = load_class(head, "IsaacPandaPushGoalSB3Wrapper", extra); New, _ = load_class(new, "IsaacPandaPushGoalSB3Wrapper", extra)
    for mode in ("dlp", "state"):
        ro = run_wrapper(wrapper_stub(Old, False, mode)); rn = run_wrapper(wrapper_stub(New, False, mode))
        assert eq(ro, rn), "flag off must be identical (%s)" % mode
        wo, wn = wrapper_stub(Old, False, mode), wrapper_stub(New, False, mode); run_wrapper(wo); run_wrapper(wn)
        assert not hasattr(wn, "goal_state_obs") and set(vars(wo)) == set(vars(wn))
    w = wrapper_stub(New, True, "dlp"); r = run_wrapper(w, steps=6)
    infos = [x[3] for x in r[1:]]
    assert all("fullpose_success_frac" in i and "fullpose_pos_dist" in i for inf in infos for i in inf)
    assert w.goal_state_obs.shape == (8, 2, 5) and np.allclose(w.goal_state_obs[:, 1:, :3], w.goal_pos)
    assert any(i["fullpose_success_frac"] == 1 for inf in infos for i in inf)
    ro = run_wrapper(wrapper_stub(Old, True, "dlp"), steps=6)   # flag on: legacy fields unchanged, keys only added
    for (oo, orr, od, oi), (no, nr, nd, ni) in zip(ro[1:], r[1:]):
        assert eq(oo, no) and eq(orr, nr) and all(eq(a, {k: b[k] for k in a}) for a, b in zip(oi, ni))
    print("PASS wrapper flag-off identity (reset/step, dlp + state modes); flag-on adds fullpose_* info + goal_state_obs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--skip_ref", action="store_true"); a = ap.parse_args()
    assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES=''"
    ref = None if a.skip_ref else test_reference_schema()
    test_writer(ref)
    test_expert_loop()
    test_cli()
    test_env_flag_identity()
    test_wrapper_flag_identity()
    print("ALL PASS")
