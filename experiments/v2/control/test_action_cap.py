"""CPU tests for the inference-time movement cap (no GPU, no simulator).
Unit tests of cap_xy/parse_head + a mocked closed-loop rollout through the REAL sub_eval.rollout
(mock env whose observations do not depend on actions) to check that only the executed action changes.
Run: CUDA_VISIBLE_DEVICES= python experiments/v2/control/test_action_cap.py"""
import os, sys, types
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path[:0] = [HERE]
from action_cap import cap_xy, parse_head, OSC_M_PER_UNIT, medoid_index, consensus_noise_realization  # noqa: E402

R = np.random.RandomState(0)
A = (R.randn(256, 3) * np.array([0.6, 0.6, 0.1])).astype(np.float32); A[200:] *= 0.15; A[:4] = [[1.4, -0.2, 0.0], [0.01, 0.02, -0.1], [-1.0, 1.0, 0.03], [0.0, 0.0, -0.2]]


def dxy(a):
    return OSC_M_PER_UNIT * np.linalg.norm(np.clip(a, -1, 1)[:, :2], axis=-1)


def test_disabled_is_identity():
    assert cap_xy(A, None) is A


def test_small_unchanged():
    small = A[dxy(A) <= 0.03]
    small = small[(np.abs(small) <= 1).all(1)]
    assert len(small) > 3 and np.array_equal(cap_xy(small, 0.03), small)


def test_large_limited_and_direction():
    out = cap_xy(A, 0.03); big = dxy(A) > 0.03
    assert np.allclose(dxy(out)[big], 0.03, atol=1e-6) and (dxy(out) <= 0.03 + 1e-6).all()
    c = np.clip(A, -1, 1)[big, :2]; o = out[big, :2]
    cos = (c * o).sum(1) / np.linalg.norm(c, axis=1) / np.linalg.norm(o, axis=1)
    assert np.allclose(cos, 1, atol=1e-6), "executed planar direction preserved"
    assert np.array_equal(out[:, 2], np.clip(A[:, 2], -1, 1)), "z untouched (only env clamp)"


def test_units():
    out = cap_xy(np.array([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]], np.float32), 0.03)
    assert np.allclose(out[:, 0], 0.03 / 0.125), "1.0 command = 12.5 cm; 3 cm cap -> 0.24; >1 clamped first"


def test_idempotent_no_accumulation():
    o1 = cap_xy(A, 0.05)
    assert np.allclose(cap_xy(o1, 0.05), o1, atol=1e-6), "applying twice == once (to float rounding)"
    Ac = A.copy(); cap_xy(A, 0.05); assert np.array_equal(A, Ac), "input not mutated (no hidden state)"
    assert np.array_equal(cap_xy(A, 0.05), o1), "stateless: same input -> same output"


def test_batch_consistency_and_per_env():
    o = cap_xy(A, 0.04)
    assert all(np.array_equal(o[i:i + 1], cap_xy(A[i:i + 1], 0.04)) for i in range(len(A)))
    d = np.where(np.arange(len(A)) % 2 == 0, 0.02, 0.08).astype(np.float32)
    od = cap_xy(A, d)
    for i in range(len(A)):
        assert np.array_equal(od[i:i + 1], cap_xy(A[i:i + 1], float(d[i])))


def test_parse_head():
    assert parse_head("joint") == dict(tau=1.0, cap_m=None, probe=False, id_head=None, rep=None, med_k=1, cand_k=1)
    assert parse_head("rep1") == dict(tau=1.0, cap_m=None, probe=False, id_head=None, rep=1, med_k=1, cand_k=1)
    assert parse_head("cap3.0")["cap_m"] == 0.03 and parse_head("cap3.0-probe")["probe"]
    assert parse_head("med8")["med_k"] == 8 and parse_head("med8-probe")["probe"]
    assert parse_head("tau0.5")["tau"] == 0.5 and parse_head("id1")["id_head"] == "id1"


def test_medoid():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(2, 12, generator=g)
    plans = base[None] + 0.05 * torch.randn(5, 2, 12, generator=g); plans[3, 0] += 5.0; plans[0, 1] += 5.0   # outliers
    mi = medoid_index(plans)
    assert mi[0] != 3 and mi[1] != 0, "outlier plan never selected"
    for b in range(2):
        tot = torch.stack([sum((plans[k, b] - plans[l, b]).norm() for l in range(5)) for k in range(5)])
        assert int(mi[b]) == int(tot.argmin())
    assert int(medoid_index(plans[:1])[0]) == 0, "K=1 -> the only (baseline) sample"
    assert consensus_noise_realization(2, 0) == 2 and consensus_noise_realization(2, 3) == 3002


# ---------------- mocked closed loop through the real sub_eval.rollout ----------------
def _mock_rollout(hd):
    sys.modules.setdefault("isaacgym", types.ModuleType("isaacgym"))
    gmod = types.ModuleType("isaacgym.gymapi"); gmod.MESH_VISUAL = 0; sys.modules["isaacgym.gymapi"] = gmod
    sys.modules["isaacgym"].gymapi = gmod
    torch.cuda.synchronize = lambda *a, **k: None
    sys.path[:0] = [os.path.join(ROOT, "experiments/submission"), os.path.join(ROOT, "experiments/scripts"), os.path.join(ROOT, "diffuser")]
    for m in ("diffuser.utils", "diffuser.eval_utils", "isaacgym_control"):
        sys.modules.setdefault(m, types.ModuleType(m))
    sys.modules["diffuser.eval_utils"].setup_isaac_env = None
    sys.modules["diffuser.utils"].gpu_guard = None
    ic = sys.modules["isaacgym_control"]; ic.Args = None; ic.array_to_state_dict = lambda a, k, d: a
    nE, n_obj, T, H, D, Adim = 4, 3, 6, 5, 3 + 30, 3
    ic.entity_positions = lambda env: np.zeros((nE, n_obj + 1, 3), np.float32) + env.k
    import importlib
    se = importlib.import_module("sub_eval")
    log = dict(cond=[], noise=[], nsteps=[], exec=[])

    class Env:
        num_envs, horizon, k = nE, T, 0.0
        goal_pos = np.ones((nE, n_obj, 3), np.float32)
        env = types.SimpleNamespace(num_objects=n_obj, random_obj_colors=False)

        def reset(self, **kw):
            return self._obs()

        def _obs(self):
            return dict(achieved_goal=np.full((nE, 10), 0.3), desired_goal=np.full((nE, 10), -0.2))

        def step(self, a):
            log["exec"].append(np.asarray(a).copy()); return self._obs(), 0, 0, 0   # obs independent of action

    class Diff:
        action_dim, transition_dim = Adim, D

        def conditional_sample(self, c, n_steps, noise, solver, verbose):
            log["cond"].append({k: v.clone() for k, v in c.items()}); log["noise"].append(noise.clone()); log["nsteps"].append(n_steps)
            tr = torch.zeros(noise.shape[0], H, D); tr[:, 0, :Adim] = noise[:, 0, :Adim] * 3     # large actions
            return types.SimpleNamespace(trajectories=tr)

    class Norm:
        def normalize(self, x, k):
            return x

        def unnormalize(self, x, k):
            return x
    ep = dict(keys=None, init=np.zeros((nE, n_obj, 2)), goal=np.zeros((nE, n_obj, 2)))
    args = types.SimpleNamespace(horizon=H)
    opt = parse_head(hd)
    out = se.rollout(Diff(), Env(), args, ep, 123, 1, 4, "euler", "cpu", Norm(), None, opt["tau"], opt["cap_m"], None, opt["med_k"], opt["cand_k"])
    return out, log


def test_mock_rollout_only_action_changes():
    o0, l0 = _mock_rollout("joint")
    o1, l1 = _mock_rollout("cap3.0")
    assert all(n == 4 for n in l0["nsteps"] + l1["nsteps"]), "NFE4 in both"
    for a, b in zip(l0["cond"], l1["cond"]):
        assert all(torch.equal(a[k], b[k]) for k in a), "observation/goal conditioning identical"
    assert all(torch.equal(a, b) for a, b in zip(l0["noise"], l1["noise"])), "paired policy noise identical"
    for e0, e1 in zip(l0["exec"], l1["exec"]):
        assert np.array_equal(e1.numpy() if hasattr(e1, "numpy") else e1, cap_xy(e0.numpy() if hasattr(e0, "numpy") else e0, 0.03))
    assert np.array_equal(o1["actions_policy"], o0["actions"]), "policy action recorded pre-cap = uncapped action"
    assert "actions_policy" not in o0 and "ent_xyz" not in o0, "canonical unit output schema unchanged"
    assert (dxy(o1["actions"].reshape(-1, 3)) <= 0.03 + 1e-6).all() and (dxy(o0["actions"].reshape(-1, 3)) > 0.03).any()


def test_mock_rollout_consensus():
    o0, l0 = _mock_rollout("joint")
    o1, l1 = _mock_rollout("med3")
    nE = l0["noise"][0].shape[0]
    for a, b in zip(l0["noise"], l1["noise"]):
        assert b.shape[0] == 3 * nE and torch.equal(b[:nE], a), "sample 0 is the baseline draw"
        assert not torch.equal(b[nE:2 * nE], a)
    for a, b in zip(l0["cond"], l1["cond"]):
        assert all(torch.equal(b[k], a[k].repeat(3, 1)) for k in a), "same conditioning for every sample"
    # mock plan action = 3 * noise[:, 0, :A]; executed action must be the medoid sample's
    for t, (nz, ex) in enumerate(zip(l1["noise"], l1["exec"])):
        tr = torch.zeros(3 * nE, 5, nz.shape[-1]); tr[:, 0, :3] = nz[:, 0, :3] * 3
        mi = medoid_index(tr.view(3, nE, 5, -1)[:, :, :4, :3].reshape(3, nE, -1))
        want = tr.view(3, nE, 5, -1)[mi, torch.arange(nE), 0, :3].numpy()
        assert np.allclose(np.asarray(ex), want) and np.array_equal(o1["medoid_pick"][:, t], mi.numpy().astype(np.int8))
    assert all(n == 4 for n in l1["nsteps"])


def test_mock_rollout_candidate_logging():
    o0, l0 = _mock_rollout("joint")
    o1, l1 = _mock_rollout("cand3")
    nE = l0["noise"][0].shape[0]
    for a, b in zip(l0["noise"], l1["noise"]):
        assert torch.equal(b[:nE], a)
    for e0, e1 in zip(l0["exec"], l1["exec"]):
        assert np.array_equal(np.asarray(e0), np.asarray(e1)), "executes candidate 0 == baseline action"
    assert o1["candidates_norm"].shape[2] == 3 and np.allclose(o1["candidates_norm"][:, :, 0, 0], o0["actions"], rtol=2e-3, atol=1e-3)
    assert np.array_equal(o1["actions"], o0["actions"])


if __name__ == "__main__":
    fails = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try:
                f(); print("PASS", n)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", n, repr(e))
    sys.exit(1 if fails else 0)
