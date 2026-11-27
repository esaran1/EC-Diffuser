"""Diagnostic 2b: capacity check of the yaw probe with a small particle transformer (closer to the policy's own
particle-transformer denoiser than gradient boosting). CPU only (torch, 16 threads).
Inputs: the 40 DLP particles (10 features each) + a view embedding; output (cos yaw, sin yaw, x, y) of the T.
Train: fp150_r2_2000 current observations (episodes 0-1799, all 150 steps, stride 2), early stopping on episodes 1800-1999.
Test: expert_r2_val128 (seed 9870) and fp150_eval_final_9990 (policy closed-loop states) current observations, and the
GOAL images of all three sets (arm parked out of view): goal-trained head on goal images (train goals 0-1799).
-> results/diag_orientation_probe_tf.json"""
import json, os, pickle, sys, time
import numpy as np
import torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); sys.path.insert(0, PT)
from fullpose_metric import wrap_angle  # noqa: E402
from goalfix_check import ee_to_T  # noqa: E402
torch.set_num_threads(16); torch.manual_seed(0); np.random.seed(0)
OUT = os.path.join(PT, "results", "diag_orientation_probe_tf.json")


class Probe(nn.Module):
    def __init__(s, d=96, L=3):
        super().__init__()
        s.inp = nn.Linear(10, d); s.view = nn.Embedding(2, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, batch_first=True, norm_first=True), L)
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4))
        s.register_buffer("vid", torch.tensor([0] * 20 + [1] * 20))

    def forward(s, x):
        h = s.inp(x) + s.view(s.vid)[None]
        return s.out(s.enc(h).mean(1))


def load(D, stride):
    b = pickle.load(open(os.path.join(D, "panda_push_replay_buffer_dlp.pkl"), "rb")); d = np.load(os.path.join(D, "fullpose_sidecar.npz"))
    T = b["observations"].shape[1]; ts = np.arange(0, T, stride)
    po = d["poses"][:, ts, 0]; ee = d["ee"][:, ts]
    return dict(obs=b["observations"][:, ts].astype(np.float32), goal=b["goals"][:, 0].astype(np.float32), pose=po, gpose=d["goal_pose"][:, 0], ee=ee,
                cdist=np.linalg.norm(ee - po[..., :2], axis=-1))


def tgt(p):
    return np.concatenate([np.cos(p[..., 2:3]), np.sin(p[..., 2:3]), p[..., :2] * 5], -1).astype(np.float32)


def train(X, Y, Xv, Yv, epochs=12, bs=512, lr=1e-3):
    m = Probe(); opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4)
    X, Y, Xv, Yv = map(torch.from_numpy, (X, Y, Xv, Yv)); best, state = 1e9, None
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (len(X) // bs + 1))
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(X))
        for i in range(0, len(X), bs):
            j = perm[i:i + bs]; loss = ((m(X[j]) - Y[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        m.eval()
        with torch.no_grad():
            v = float(((predict(m, Xv) - Yv.numpy()) ** 2).mean())
        print("  epoch", ep, "val mse %.4f" % v, flush=True)
        if v < best:
            best, state = v, {k: t.clone() for k, t in m.state_dict().items()}
    m.load_state_dict(state); return m


def predict(m, X, bs=4096):
    with torch.no_grad():
        return np.concatenate([m(torch.as_tensor(X[i:i + bs])).numpy() for i in range(0, len(X), bs)])


def report(P, pose, mask=None):
    yaw = np.arctan2(P[:, 1], P[:, 0]); e = np.abs(wrap_angle(yaw - pose[:, 2])); pe = np.linalg.norm(P[:, 2:4] / 5 - pose[:, :2], axis=1)
    if mask is not None:
        e, pe = e[mask], pe[mask]
    return dict(n=int(e.size), yaw_median_rad=round(float(np.median(e)), 4), yaw_p90_rad=round(float(np.percentile(e, 90)), 4),
                yaw_frac_lt_0p3=round(float((e < 0.3).mean()), 4), yaw_frac_lt_0p1=round(float((e < 0.1).mean()), 4),
                yaw_frac_near_pi_over_2=round(float(((e > 1.2) & (e < 1.9)).mean()), 4), yaw_frac_flip=round(float((e > 2.6).mean()), 4),
                pos_median_cm=round(float(np.median(pe) * 100), 3), pos_p90_cm=round(float(np.percentile(pe, 90) * 100), 3),
                pos_frac_lt_1cm=round(float((pe < 0.01).mean()), 4))


def main():
    t0 = time.time()
    tr = load(os.path.join(PT, "data/fp150_r2_2000"), 2)
    H = {"val_expert_9870": load(os.path.join(PT, "data/expert_r2_val128"), 1), "eval_policy_9990": load(os.path.join(PT, "data/fp150_eval_final_9990"), 1)}
    a, b = slice(0, 1800), slice(1800, 2000)
    fl = lambda s, k: s[k].reshape(-1, *s[k].shape[2:])  # noqa: E731
    sub = lambda s, sl: {k: v[sl] for k, v in s.items()}  # noqa: E731
    A, B = sub(tr, a), sub(tr, b)
    print("current-scene probe: train", fl(A, "obs").shape, flush=True)
    m = train(fl(A, "obs"), tgt(fl(A, "pose")), fl(B, "obs"), tgt(fl(B, "pose")))
    R = dict(note=__doc__.split("\n")[0], current_scene={}, goal_image={})
    R["current_scene"]["heldout_train_episodes_1800_1999"] = report(predict(m, fl(B, "obs")), fl(B, "pose"))
    for h, s in H.items():
        P = predict(m, fl(s, "obs")); po = fl(s, "pose"); cd = s["cdist"].reshape(-1); bx = po[:, 0] < -0.10
        R["current_scene"][h] = dict(all=report(P, po), arm_away_6cm=report(P, po, cd >= 0.06), arm_near_or_over=report(P, po, cd < 0.06),
                                     near_base=report(P, po, bx))
        R["current_scene"][h + "__applied_to_goal_images"] = report(predict(m, s["goal"]), s["gpose"])
        print(h, R["current_scene"][h]["all"], flush=True)
    # goal-image probe (arm parked): train on goal images of episodes 0-1799 (+ augmentation-free), test others
    print("goal-image probe", flush=True)
    mg = train(A["goal"], tgt(A["gpose"]), B["goal"], tgt(B["gpose"]), epochs=60, bs=128)
    R["goal_image"]["heldout_goals_1800_1999"] = report(predict(mg, B["goal"]), B["gpose"])
    for h, s in H.items():
        R["goal_image"][h] = report(predict(mg, s["goal"]), s["gpose"])
    print(R["goal_image"], flush=True)
    R["wall_s"] = round(time.time() - t0)
    json.dump(R, open(OUT, "w"), indent=1)
    torch.save(m.state_dict(), os.path.join(HERE, "orientation_probe_tf_current.pt"))


if __name__ == "__main__":
    main()
