"""Can full-pose success be detected from policy-available DLP observations (needed before any stop/retention rule)?
Current-scene transformer probe (orientation_probe_tf_current.pt, trained on fp150_r2_2000 episodes 0-1799 current obs) applied
to the current observation and to the goal image; predicted success = |dpos| <= 0.02 and |dyaw| <= 0.3 between the two
predictions. Evaluated on held-out policy states (seed 9990) and expert states (seed 9870). -> results/diag_success_detect.json"""
import json, os, pickle, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); sys.path[:0] = [HERE, PT]
from orientation_probe_tf import Probe
from fullpose_metric import wrap_angle
torch.set_num_threads(8)
m = Probe(); m.load_state_dict(torch.load(os.path.join(HERE, "orientation_probe_tf_current.pt"))); m.eval()
def P(x):
    with torch.no_grad():
        o = np.concatenate([m(torch.from_numpy(x[i:i + 4096])).numpy() for i in range(0, len(x), 4096)])
    return np.stack([o[:, 2] / 5, o[:, 3] / 5, np.arctan2(o[:, 1], o[:, 0])], 1)
R = {}
for nm, D in (("policy_9990", "data/fp150_eval_final_9990"), ("expert_9870", "data/expert_r2_val128")):
    b = pickle.load(open(os.path.join(PT, D, "panda_push_replay_buffer_dlp.pkl"), "rb")); d = np.load(os.path.join(PT, D, "fullpose_sidecar.npz"))
    N, T = b["actions"].shape[:2]; cur = P(b["observations"].reshape(-1, 40, 10).astype(np.float32)).reshape(N, T, 3)
    g = P(b["goals"][:, 0].astype(np.float32))
    pred = (np.linalg.norm(cur[..., :2] - g[:, None, :2], axis=-1) <= 0.02) & (np.abs(wrap_angle(cur[..., 2] - g[:, None, 2])) <= 0.3)
    true = d["fp_success_t"][:, :T].astype(bool)
    tp = (pred & true).sum(); R[nm] = dict(steps=int(true.size), true_success_steps=int(true.sum()), precision=float(tp / max(pred.sum(), 1)),
                                         recall=float(tp / max(true.sum(), 1)), false_alarm_rate_on_unsolved=float((pred & ~true).sum() / max((~true).sum(), 1)))
    # tolerance-margin variant: require predicted error within 60% of the tolerance (conservative stop)
    pc = (np.linalg.norm(cur[..., :2] - g[:, None, :2], axis=-1) <= 0.012) & (np.abs(wrap_angle(cur[..., 2] - g[:, None, 2])) <= 0.18)
    R[nm]["conservative_60pct"] = dict(precision=float((pc & true).sum() / max(pc.sum(), 1)), recall=float((pc & true).sum() / max(true.sum(), 1)))
json.dump(R, open(os.path.join(PT, "results", "diag_success_detect.json"), "w"), indent=1); print(json.dumps(R, indent=1))
