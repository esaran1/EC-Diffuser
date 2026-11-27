"""CPU stub tests for the opt-in goalArmPark fix (gates_goalfix.json R2/B2; round 2: gates_goalfix2.json R2_cpu_flag_off_identity). No Isaac Gym, no CUDA.

1. env flag-off identity: IsaacPandaPush.reset_idx and .step, executed from the git HEAD source and from the working
   tree on stub objects with a recording fake gym (every sim call and the tensor contents it was given), give identical
   call logs, tensors and torch RNG state with goalArmPark absent and with it False (goal reset and normal reset).
2. env flag-on behaviour: same sampled _init_obj_state_dict and RNG stream as flag off; the sim root state of the
   on-table goal objects is parked off the table during the goal reset; zeros-state objects are untouched; after
   request_goal_park_placement() the next step writes exactly the sampled states of the parked actors, once, right
   before simulate number n_sub - goalArmParkPlaceSubsteps; later steps are legacy.
3. wrapper: get_random_goal / get_set_goal from HEAD and working tree on a recording stub env: identical with the flag
   absent / False; with it on, request_goal_park_placement is called once between the two move-back steps.
4. goal_capture hook + eval_fullpose.fp_quat_scores: fp_quat scores against the captured goal quaternion,
   fp_quat_presweep_legacy against wrapper.goal_obs_dict.
5. collect_fullpose --dry_run: HEAD and working-tree collectors write byte-identical buffer pkl, identical sidecar
   arrays and identical summary.json (apart from collector_sha256 / wall times).
Run: CUDA_VISIBLE_DEVICES="" python experiments/v2/pusht/test_goalfix.py"""
import ast, json, os, pickle, subprocess, sys, tempfile, types
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from copy import deepcopy
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
from fullpose_metric import yaw_from_quat_xyzw  # noqa: E402
import goal_capture  # noqa: E402


def sources(fname):
    head = subprocess.run(["git", "-C", ROOT, "show", "HEAD:" + fname], capture_output=True, text=True, check=True).stdout
    return head, open(os.path.join(ROOT, fname)).read()


def load_class(src, cls_name, extra_ns, fn_names=()):
    tree = ast.parse(src); ns = dict(np=np, torch=torch, deepcopy=deepcopy, **extra_ns)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in fn_names]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    cls.bases, cls.keywords = [], []
    exec(compile(ast.Module(body=body + [cls], type_ignores=[]), cls_name, "exec"), ns)
    return ns[cls_name]


# ----------------------------------------------------------------------------- recording fake gym
class FakeGym:
    def __init__(self):
        self.log = []

    def __getattr__(self, name):
        def call(*args):
            self.log.append((name, tuple(a.clone() if isinstance(a, torch.Tensor) else a for a in args)))
        return call


fake_gymtorch = types.SimpleNamespace(unwrap_tensor=lambda t: t)


def tensor_clamp(t, lo, hi):  # isaacgym.torch_utils.tensor_clamp
    return torch.max(torch.min(t, hi), lo)


def axisangle2quat(vec, eps=1e-6):  # isaac_panda_push_env (yaw only needed)
    ang = torch.norm(vec, dim=-1, keepdim=True); axis = vec / ang.clamp(min=eps)
    return torch.cat([axis * torch.sin(ang / 2), torch.cos(ang / 2)], -1)


class FakeController:
    def __init__(self):
        self.n = 0

    def compute_control(self, d):
        self.n += 1
        return torch.full((d["q"].shape[0], 7), float(self.n))

    def update_goal(self, d, u):
        pass


NS = dict(gymtorch=fake_gymtorch, tensor_clamp=tensor_clamp, axisangle2quat=axisangle2quat)


def env_stub(Cls, park, n=8, n_obj=3, n_goal=3, seed=0):
    """park: None = key absent (attributes as an old-HEAD object would have), False / True = flag value."""
    rng = np.random.RandomState(seed); s = object.__new__(Cls)
    s.gym, s.sim, s.device, s.num_envs, s.num_objects, s.num_goal_objects = FakeGym(), "SIM", "cpu", n, n_obj, n_goal
    s.cube_size, s.push_t, s.full_pose, s.full_pose_min_dist_ee, s.full_pose_min_dist_obj = 0.035, True, False, 0.11, 0.17
    s.rl_device = "cpu"
    s.goal_reset = s.adjacent_goals = s.ordered_push = s.sort_push = s.random_obj_num = False
    s.start_rotation_noise, s.table_dims, s._table_surface_pos = 0.0, [0.5, 0.6, 0.05], np.array([0.0, 0.0, 1.025])
    s.states = {f"cube{i+1}_size": torch.full((n,), 0.035) for i in range(n_obj)}
    s.num_actors = 3 + n_obj
    s._root_state = torch.tensor(rng.randn(n, s.num_actors, 13), dtype=torch.float32)
    s._obj_id_dict = {f"cube{j+1}": 3 + j for j in range(n_obj)}
    s._obj_state_dict = {k: s._root_state[:, i, :] for k, i in s._obj_id_dict.items()}
    s._init_obj_state_dict = {k: torch.zeros(n, 13) for k in s._obj_id_dict}
    s._global_indices = torch.arange(n * s.num_actors, dtype=torch.int32).view(n, -1)
    s._dof_state = torch.zeros(n, 9, 2); s._q, s._qd = s._dof_state[..., 0], s._dof_state[..., 1]
    s._pos_control = torch.zeros(n, 9); s._effort_control = torch.zeros(n, 9); s._arm_control = s._effort_control[:, :7]
    s.franka_default_dof_pos = torch.linspace(-1, 1, 9); s.franka_dof_noise = 0.25
    s.franka_dof_lower_limits, s.franka_dof_upper_limits = -2 * torch.ones(9), 2 * torch.ones(9)
    s.franka_default_eef_pos = torch.zeros(n, 13); s.franka_default_eef_pos[:, 0] = -0.002
    s.progress_buf, s.reset_buf = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
    s.control_timestep, s.sim_timestep = 1 / 3, 1 / 60          # 20 substeps (int(19.999...) = 19 in the real env)
    s.force_render, s.viewer, s.clip_actions, s.clip_obs, s.num_states = False, None, 1.0, 3.15, 0
    s.dr_randomizations, s.extras, s.max_episode_length = {}, {}, 100
    s.controller, s.obs_dict = FakeController(), {}
    s.obs_buf, s.rew_buf, s.image_buf = torch.zeros(n, 4), torch.zeros(n), torch.zeros(n, 1)
    s._refresh = lambda update_states=False: s.gym.log.append(("refresh", ()))
    s.get_control_dict = lambda: {"q": s._q[:, :7]}
    s.compute_observations = lambda: s.gym.log.append(("obs", (s._root_state.clone(),)))
    s.compute_reward = lambda: None
    cfg_env = {} if park is None else {"goalArmPark": park}
    if hasattr(Cls, "goal_park_hold"):                  # round-2 tree: emulate __init__'s cfg parsing (see test_env)
        _gap = cfg_env.get("goalArmPark", False)
        s.goal_arm_park_mode = "raised" if _gap == "raised" else ("offtable" if _gap else None)
        s.goal_arm_park = s.goal_arm_park_mode == "offtable"
        s.goal_arm_park_q = [float(v) for v in cfg_env.get("goalArmParkQ", [0.0, -1.6, 0.0, -2.5, 0.0, 0.9, 0.7854])]
        s._goal_park_substep_hook = None
        s.goal_arm_park_place_substeps = int(cfg_env.get("goalArmParkPlaceSubsteps", 3))
        s._goal_park_ids, s._goal_park_keys, s._goal_park_armed = None, [], False
    elif hasattr(Cls, "request_goal_park_placement"):   # round-1 tree (git HEAD after 0625923)
        s.goal_arm_park = bool(cfg_env.get("goalArmPark", False))
        s.goal_arm_park_place_substeps = int(cfg_env.get("goalArmParkPlaceSubsteps", 3))
        s._goal_park_ids, s._goal_park_keys, s._goal_park_armed = None, [], False
    return s


def snapshot(s):
    return dict(log=s.gym.log, root=s._root_state.clone(), init={k: v.clone() for k, v in s._init_obj_state_dict.items()},
                q=s._q.clone(), pos=s._pos_control.clone(), eff=s._effort_control.clone(), rng=torch.get_rng_state())


def same(a, b):
    if isinstance(a, dict):
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and torch.equal(a, b)
    return a == b


def run_env(Cls, park, goal_reset, steps=2, request=False, n_goal=3, seed=0):
    torch.manual_seed(123)
    s = env_stub(Cls, park, n_goal=n_goal, seed=seed)
    s.goal_reset = goal_reset
    ids = torch.arange(s.num_envs)
    s.reset_idx(ids)
    s.goal_reset = False
    act = torch.tensor([-1, 0, 0, 0, 0, 0, -1.0]).expand(s.num_envs, -1)
    s.pre_physics_step = lambda a: s.gym.log.append(("pre", (a.clone(),)))
    s.post_physics_step = lambda: s.compute_observations()
    for t in range(steps):
        if request and t == steps - 1:
            s.request_goal_park_placement()
        s.step(act)
    return s


def test_env():
    head, new = sources("isaac_panda_push_env.py")
    Old, New = load_class(head, "IsaacPandaPush", NS), load_class(new, "IsaacPandaPush", NS)
    if head == new:
        print("NOTE isaac_panda_push_env.py identical to git HEAD (identity tests below are then trivially true)")
    for line in ('_gap = self.cfg["env"].get("goalArmPark", False)',
                 'self.goal_arm_park_mode = "raised" if _gap == "raised" else ("offtable" if _gap else None)',
                 'self.goal_arm_park = self.goal_arm_park_mode == "offtable"',
                 'self.goal_arm_park_q = [float(v) for v in self.cfg["env"].get("goalArmParkQ", [0.0, -1.6, 0.0, -2.5, 0.0, 0.9, 0.7854])]',
                 'self._goal_park_substep_hook = None',
                 'self.goal_arm_park_place_substeps = int(self.cfg["env"].get("goalArmParkPlaceSubsteps", 3))',
                 'self._goal_park_ids, self._goal_park_keys, self._goal_park_armed = None, [], False'):
        assert line in new, line                 # the __init__ parsing emulated by env_stub
    for goal_reset in (True, False):
        for n_goal in (3, 1):
            ref = snapshot(run_env(Old, None, goal_reset, n_goal=n_goal))
            for park in (None, False):
                got = snapshot(run_env(New, park, goal_reset, n_goal=n_goal))
                assert same(ref, got), ("flag-off env differs", goal_reset, n_goal, park)
    print("PASS env flag-off identity: reset_idx + step (sim-call log, tensors, RNG), goal and normal resets, key absent/False")
    for goal_reset in (True, False):                    # round-1 mode (True) unchanged vs HEAD, incl. the placement step
        for n_goal in (3, 1):
            ref = snapshot(run_env(Old, True, goal_reset, n_goal=n_goal, request=goal_reset))
            got = snapshot(run_env(New, True, goal_reset, n_goal=n_goal, request=goal_reset))
            assert same(ref, got), ("round-1 offtable mode changed", goal_reset, n_goal)
    print("PASS env round-1 mode (goalArmPark True) identical to HEAD")
    # round-2 'raised'
    qp = torch.tensor([0.0, -1.6, 0.0, -2.5, 0.0, 0.9, 0.7854])
    for n_goal in (3, 1):
        off = run_env(New, False, True, steps=0, n_goal=n_goal); so = snapshot(off)
        on = run_env(New, "raised", True, steps=0, n_goal=n_goal); sn = snapshot(on)
        assert torch.equal(so["rng"], sn["rng"]) and same(off._init_obj_state_dict, on._init_obj_state_dict)
        assert torch.equal(so["root"], sn["root"])              # goal objects at their sampled states (no off-table park)
        assert torch.allclose(on._q[:, :7], qp.expand(on.num_envs, -1)) and torch.equal(on._q[:, 7:], off._q[:, 7:])
        assert torch.equal(on._pos_control, on._q) and (on._effort_control == 0).all() and (on._qd == 0).all()
        assert on._goal_park_keys == []
        n0 = len(on.gym.log); on._effort_control[:] = 5.0; calls = []
        on._goal_park_substep_hook = lambda i: calls.append(i)
        od = on.goal_park_hold(); log = on.gym.log[n0:]
        n_sub = int(on.control_timestep / on.sim_timestep)
        assert [a[0] for a in log] == ["set_dof_actuation_force_tensor"] + ["simulate"] * (2 * n_sub) + ["fetch_results", "step_graphics", "obs"]
        assert (log[0][1][1] == 0).all() and calls == list(range(2 * n_sub)) and od is on.obs_dict and "obs" in od and "media" in od
    assert same(snapshot(run_env(New, False, False)), snapshot(run_env(New, "raised", False)))
    print("PASS env raised mode: same samples/RNG, arm DOFs = q_park (zero vel/effort, targets = q_park), objects at the "
          "sampled states, goal_park_hold = zero-effort substeps + render; normal resets/steps unchanged")

    # flag on
    for n_goal in (3, 1):
        off = run_env(New, False, True, steps=0, n_goal=n_goal); so = snapshot(off)
        on = run_env(New, True, True, steps=0, n_goal=n_goal); sn = snapshot(on)
        assert same(off._init_obj_state_dict, on._init_obj_state_dict)
        assert torch.equal(so["rng"], sn["rng"]) and torch.equal(so["q"], sn["q"])
        keys = list(on._obj_id_dict)
        for j, k in enumerate(keys):
            r = on._obj_state_dict[k]
            if j < n_goal:                       # on-table goal object: parked off the table
                assert torch.allclose(r[:, 0], torch.tensor(0.75)) and torch.allclose(r[:, 1], torch.tensor(-0.3 + 0.2 * j))
                assert torch.allclose(r[:, 2], on._init_obj_state_dict[k][:, 2] - 1.025) and (r[:, 7:] == 0).all()
                assert torch.equal(r[:, 3:7], torch.tensor([0, 0, 0, 1.0]).expand_as(r[:, 3:7]))
            else:                                # zeros-state object: as legacy
                assert torch.equal(r, off._obj_state_dict[k]) and (r == 0).all()
        assert on._goal_park_keys == keys[:n_goal]
        # the sim root state written by reset_idx differs from legacy only in the parked rows
        ro = [a for a in so["log"] if a[0] == "set_actor_root_state_tensor_indexed"][0][1][1]
        rn = [a for a in sn["log"] if a[0] == "set_actor_root_state_tensor_indexed"][0][1][1]
        mask = torch.ones_like(ro, dtype=torch.bool)
        for k in keys[:n_goal]:
            mask[:, on._obj_id_dict[k]] = False
        assert torch.equal(ro[mask], rn[mask]) and not torch.equal(ro, rn)
    # placement during the requested step
    for n_goal in (3, 1):
        off = run_env(New, False, True, steps=2, n_goal=n_goal)
        on = run_env(New, True, True, steps=2, request=True, n_goal=n_goal)
        log = on.gym.log; sims = [i for i, a in enumerate(log) if a[0] == "simulate"]
        sets = [i for i, a in enumerate(log) if a[0] == "set_actor_root_state_tensor_indexed"]
        assert len(sets) == 2                    # reset_idx + one placement
        n_sub = int(on.control_timestep / on.sim_timestep)
        k_place = n_sub + (n_sub - 3)            # index of the simulate call that follows the placement
        assert sims[k_place - 1] < sets[1] < sims[k_place], "placement must be right before simulate n_sub-3 of step 2"
        assert log[sets[1] - 1][0] == "set_dof_actuation_force_tensor"
        _, (_, root, aid, cnt) = log[sets[1]]
        keys = list(on._obj_id_dict)[:n_goal]
        exp_ids = torch.stack([on._global_indices[:, on._obj_id_dict[k]] for k in keys], -1).flatten()
        assert torch.equal(aid, exp_ids.to(torch.int32)) and cnt == len(exp_ids)
        for k in keys:
            assert torch.equal(root[:, on._obj_id_dict[k]], on._init_obj_state_dict[k])
        assert not on._goal_park_armed and on._goal_park_keys == []
        # everything except the placement call is the legacy call sequence (same controller torques, same pre/obs args
        # up to the object rows)
        strip = [a[0] for i, a in enumerate(log) if i != sets[1]]
        assert strip == [a[0] for a in off.gym.log]
        on.step(torch.zeros(on.num_envs, 7))     # next step: no placement
        assert sum(a[0] == "set_actor_root_state_tensor_indexed" for a in on.gym.log) == 2
    # a request without a parked goal is a no-op
    s = run_env(New, True, False, steps=1, request=True)
    assert sum(a[0] == "set_actor_root_state_tensor_indexed" for a in s.gym.log) == 1
    print("PASS env flag-on: same samples/RNG, goal objects parked (zeros objects untouched), one placement right before "
          "simulate n_sub-3 of the requested step with the sampled states, no other sim-call change")


# ----------------------------------------------------------------------------- wrapper
class RecEnv:
    def __init__(self, park=None, n=4, mode=None):
        self.num_envs, self.device, self.goal_reset, self.log, self.k = n, "cpu", False, [], 0
        if park is not None:
            self.goal_arm_park = park
        if mode is not None:
            self.goal_arm_park_mode = mode

    def goal_park_hold(self):
        self.log.append(("hold", self.goal_reset))
        return {"obs": torch.full((self.num_envs, 2), -1.0), "media": torch.zeros(self.num_envs, 1)}

    def reset(self, set_init_states=None):
        self.log.append(("reset", self.goal_reset, None if set_init_states is None else sorted(set_init_states)))
        return {"obs": torch.zeros(self.num_envs, 2)}

    def get_init_obj_state_dict(self):
        self.log.append(("init", self.goal_reset)); return {"cube1": torch.full((self.num_envs, 13), 7.0)}

    def step(self, a):
        self.k += 1; self.log.append(("step", self.goal_reset, a.clone()))
        return {"obs": torch.full((self.num_envs, 2), float(self.k)), "media": torch.zeros(self.num_envs, 1)}, None, None, {}

    def request_goal_park_placement(self):
        self.log.append(("request",))


def test_wrapper():
    head, new = sources("isaac_env_wrappers.py")
    extra = dict(spaces=None, get_dlp_rep=None)
    Old = load_class(head, "IsaacPandaPushGoalSB3Wrapper", extra); New = load_class(new, "IsaacPandaPushGoalSB3Wrapper", extra)

    def run(Cls, park):
        w = object.__new__(Cls); w.env = RecEnv(park); w.device = "cpu"
        g1 = w.get_random_goal(); d1 = deepcopy(w.goal_obs_dict)
        g2 = w.get_set_goal({"cube1": np.zeros((4, 2), np.float32)}); d2 = deepcopy(w.goal_obs_dict)
        return dict(log=w.env.log, g=[g1, g2], d=[d1, d2], vars=sorted(vars(w)))

    ref = run(Old, None)
    for park in (None, False):
        assert same(ref, run(New, park)), ("flag-off wrapper differs", park)
    on = run(New, True); names = [a[0] for a in on["log"]]
    assert names == ["reset", "init", "step", "request", "step"] * 2, names
    assert same([a for a in on["log"] if a[0] != "request"], ref["log"]) and same(on["g"], ref["g"]) and same(on["d"], ref["d"])
    for mode in (None, "offtable"):                    # round-2 tree with the round-1 modes: identical to HEAD
        w = object.__new__(New); w.env = RecEnv(mode == "offtable", mode=mode); w.device = "cpu"
        w.get_random_goal(); w.get_set_goal({"cube1": np.zeros((4, 2), np.float32)})
        assert same(w.env.log, (ref if mode is None else on)["log"])
    w = object.__new__(New); w.env = RecEnv(False, mode="raised"); w.device = "cpu"
    g = w.get_random_goal(); g2 = w.get_set_goal({"cube1": np.zeros((4, 2), np.float32)})
    assert [a[0] for a in w.env.log] == ["reset", "init", "hold"] * 2 and [a[1] for a in w.env.log if a[0] == "hold"] == [False, False]
    assert torch.equal(g["obs"], torch.full((4, 2), -1.0)) and torch.equal(w.goal_obs_dict["cube1"], torch.full((4, 13), 7.0))
    print("PASS wrapper get_random_goal/get_set_goal: flag absent/False identical to HEAD; offtable: one placement request "
          "between the two move-back steps; raised: no move-back steps, capture = goal_park_hold() after goal_reset=False")


# ----------------------------------------------------------------------------- goal_capture + eval_fullpose scoring
def test_fp_quat():
    src = open(os.path.join(HERE, "eval_fullpose.py")).read(); tree = ast.parse(src)
    from fullpose_metric import fullpose_success
    ns = dict(fullpose_success=fullpose_success, yaw_from_quat_xyzw=yaw_from_quat_xyzw, np=np)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fp_quat_scores")
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "eval_fullpose", "exec"), ns)
    assert "goal_capture.goal_quats(env, env.num_goal_objects, \"captured\")" in src
    n = 6; rng = np.random.RandomState(0)

    def q(yaw):
        return np.stack([np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2), np.cos(yaw / 2)], -1)

    y_sampled = rng.uniform(-3, 3, (n, 1)); y_knocked = y_sampled + 0.8          # the sweep turned the goal T by 0.8 rad
    xy = rng.uniform(-0.1, 0.1, (n, 1, 2))

    class Inner:
        _obj_state_dict = {"cube1": None}
        states = {"cube1_quat": torch.tensor(q(y_knocked[:, 0]) * -1.0), "cube1_pos": torch.tensor(np.c_[xy[:, 0], np.ones(n)]),
                  "eef_pos": torch.zeros(n, 3)}                                 # PhysX double cover: sign flipped

    class W:
        env = Inner()

        def get_random_goal(self):
            self.goal_obs_dict = {"cube1": torch.tensor(np.c_[xy[:, 0], np.ones(n), q(y_sampled[:, 0]), np.zeros((n, 6))])}
            return {"obs": "goal"}

        def get_set_goal(self, d):
            return self.get_random_goal()

    w = W(); calls = []
    goal_capture.install(w, after=lambda ww, g: calls.append(g)); goal_capture.install(w)
    assert w.get_random_goal() == {"obs": "goal"} and calls == [{"obs": "goal"}]
    gq, gq_old = goal_capture.goal_quats(w, 1, "captured"), goal_capture.goal_quats(w, 1, "presweep_legacy")
    assert np.allclose(np.abs(yaw_from_quat_xyzw(gq) - np.arctan2(np.sin(y_knocked), np.cos(y_knocked))), 0, atol=1e-6)
    gpos = xy.copy()
    fq, fq_old = ns["fp_quat_scores"](xy, np.arctan2(np.sin(y_knocked), np.cos(y_knocked)), gpos, gq, gq_old)
    assert fq["success"].all() and not fq_old["success"].any()                  # T at the captured goal pose
    fq, fq_old = ns["fp_quat_scores"](xy, y_sampled[:, :] * 1.0, gpos, gq, gq_old)
    assert not fq["success"].any() and fq_old["success"].all()                  # T at the pre-sweep pose
    print("PASS goal_capture + eval_fullpose.fp_quat_scores: fp_quat vs captured goal quaternion, presweep legacy column")


# ----------------------------------------------------------------------------- collector dry-run identity
def test_collector():
    head, new = sources("experiments/v2/pusht/collect_fullpose.py")
    path = os.path.join(HERE, "collect_fullpose.py")
    mods = []
    for src, name in ((head, "cf_head"), (new, "cf_new")):
        m = types.ModuleType(name); m.__file__ = path
        exec(compile(src, path, "exec"), m.__dict__); mods.append(m)
    outs = []
    with tempfile.TemporaryDirectory() as td:
        for m, tag in zip(mods, ("head", "new")):
            out = os.path.join(td, tag)
            assert m.main(["--n", "6", "--envs", "4", "--seed", "5", "--T", "30", "--out", out, "--dry_run"]) == 0
            outs.append(dict(pkl=open(os.path.join(out, "panda_push_replay_buffer_dlp.pkl"), "rb").read(),
                             npz=dict(np.load(os.path.join(out, "fullpose_sidecar.npz"))),
                             summ=json.load(open(os.path.join(out, "summary.json")))))
    a, b = outs
    assert a["pkl"] == b["pkl"], "buffer pkl bytes differ"
    assert set(a["npz"]) == set(b["npz"]) and all(np.array_equal(a["npz"][k], b["npz"][k]) for k in a["npz"])
    for s in (a["summ"], b["summ"]):
        s["config"].pop("collector_sha256"); s.pop("wall_s_chunks"); s.pop("wall_s_this_call"); s.pop("expert_act_ms_mean")
    assert a["summ"] == b["summ"], "summary differs"
    print("PASS collect_fullpose --dry_run flag off: buffer pkl byte-identical, sidecar arrays and summary identical to HEAD")


if __name__ == "__main__":
    assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES=''"
    test_env()
    test_wrapper()
    test_fp_quat()
    test_collector()
    print("ALL PASS")
