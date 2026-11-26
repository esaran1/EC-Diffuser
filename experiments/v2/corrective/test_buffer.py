"""CPU validation of an augmented corrective buffer through the REAL training dataset class (GoalDataset):
normaliser identical to the original, window count = original + sum(teacher steps) x dup (windows start only at
teacher steps), corrective windows = [teacher/real actions | real observations] + goal row + terminal zero action,
conditions = (current obs, goal).  Usage: test_buffer.py OUTNAME"""
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
ROOT = "/home/jren313/EC-Diffuser-1"; sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser")]; os.chdir(ROOT)
from diffuser.utils.serialization import load_config  # noqa: E402
name = sys.argv[1]; man = json.load(open("experiments/v2/results/corrective/%s_manifest.json" % name))
RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed42"
dsc = load_config("data/panda_push/flow", RUN, "dataset_config.pkl")
orig_cfg = dict(dsc._dict, dataset_path=man["original"])
O = dsc._class(**orig_cfg)
A = dsc._class(**dict(orig_cfg, dataset_path=man["path"], normalizer_dataset_path=man["original"]))
x = np.random.RandomState(0).randn(64, 480).astype(np.float32) * 0.3
assert np.array_equal(O.normalizer.normalize(x, "observations"), A.normalizer.normalize(x, "observations")), "obs normaliser differs"
xa = np.random.RandomState(1).uniform(-1, 1, (64, 3)).astype(np.float32)
assert np.array_equal(O.normalizer.normalize(xa, "actions"), A.normalizer.normalize(xa, "actions")), "action normaliser differs"
n_orig = len(O.indices); assert n_orig == man["n_original_windows"], (n_orig, man["n_original_windows"])
assert len(A.indices) == n_orig + man["teacher_windows"] * man["dup"], (len(A.indices), n_orig, man["teacher_windows"], man["dup"])
assert np.array_equal(A.indices[:n_orig], O.indices), "original windows unchanged"
for k in (0, 1, len(A.indices) - 1):                         # original windows identical
    if k < n_orig:
        a, o = A[k], O[k]
        assert np.allclose(a.trajectories, o.trajectories) and all(np.allclose(a.conditions[c], o.conditions[c]) for c in o.conditions)
N0 = O.n_episodes; raw = A.fields
seg = man["segments"][0]; n_t = seg["t1"] - seg["t0"]
idxs = [k for k, (i, s, e) in enumerate(A.indices) if i == N0]
assert len(idxs) == n_t and [A.indices[k][1] for k in idxs] == list(range(n_t)), "windows start only at teacher steps"
Z = np.load("experiments/v2/results/corrective/%s_%s_teacheron_R1.npz" % (seg.get("src", man["tag"]), seg["set"]))
Ad = A.action_dim
for st in range(n_t):
    b = A[idxs[st]]; tr = b.trajectories
    t = seg["t0"] + st
    obs = A.normalizer.normalize(Z["obs"][seg["ep"], t:t + 4].reshape(4, -1).astype(np.float32), "observations")
    assert np.allclose(tr[:4, Ad:], obs, atol=1e-5), "real future observations"
    assert np.allclose(tr[4, Ad:], A.normalizer.normalize(Z["goal_obs"][seg["ep"]].reshape(1, -1).astype(np.float32), "observations")[0], atol=1e-5), "goal row"
    act = A.normalizer.normalize(Z["actions"][seg["ep"], t:t + 4].astype(np.float32), "actions")
    assert np.allclose(tr[:4, :Ad], act, atol=1e-5), "real executed actions"
    assert Z["mode"][seg["ep"], t] == 1, "first (executed) action is a teacher action"
    assert np.allclose(tr[4, :Ad], A.normalizer.normalize(np.zeros((1, Ad), np.float32), "actions")[0]), "terminal zero action"
    assert np.allclose(b.conditions[0], tr[0, Ad:]) and np.allclose(b.conditions[4], tr[4, Ad:])
print("PASS buffer", name, "windows", len(A.indices), "corrective", len(A.indices) - n_orig)
