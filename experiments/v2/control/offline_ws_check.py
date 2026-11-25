"""Offline (CPU) check on EXPERT states: in demonstration windows that start in a wrong-side contact state
(EE within 6 cm of cube j and on its goal side, side > 0.3), how often does the model's sampled first action
drive the EE into cube j (|m| > 1.5 cm, cos(m, cube - EE) > 0.5; m = 0.125*clip(a)_xy) vs the expert's own
action?  Reference: correct-side contact windows (side < -0.3), where driving into the cube is the right push.
Ground-truth states are used only to SELECT windows and score actions; the model sees its normal inputs
(DLP observation + goal). NFE4, 4 keyed samples per window, fp32.
Usage: python offline_ws_check.py PREFIX[:EPOCH] [NAME]   (default flow canonical s42 400000)
-> results/offline_ws_check.json (merged by NAME)"""
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser")]; os.chdir(ROOT); torch.set_num_threads(int(os.environ.get("THREADS", "16")))
from diffuser.utils.serialization import load_config  # noqa: E402
RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed42"
spec = sys.argv[1] if len(sys.argv) > 1 else "flow:400000"; NAME = sys.argv[2] if len(sys.argv) > 2 else "canonical_s42_400k"
pre, ep = spec.split(":") if ":" in spec else (spec, "final")
base = "data/panda_push/" + pre
mc = load_config(base, RUN, "model_config.pkl"); dc = load_config(base, RUN, "diffusion_config.pkl")
w = dc._class(mc._class(**mc._dict), **dc._dict)
sd = torch.load(os.path.join(base, RUN, "state_%s.pt" % ep), map_location="cpu")["ema"]
miss, unexp = w.load_state_dict(sd, strict=False); assert not unexp and not [k for k in miss if "loss_weight" not in k]; w.eval()
dsc = load_config("data/panda_push/flow", RUN, "dataset_config.pkl"); dsc._dict["dataset_path"] = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"
ds = dsc(seed=42); norm = ds.normalizer
import pickle  # noqa: E402
raw = pickle.load(open(dsc._dict["dataset_path"], "rb"))
so = raw["state_observations"][..., :2].astype(np.float64); gg = raw["state_goals"][:, 0, 1:, :2].astype(np.float64); act = raw["actions"].astype(np.float64)
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
idx_of = {(int(i), int(s)): k for k, (i, s, e) in enumerate(ds.indices)}
ws, cs = [], []
for i in range(len(so)):
    for t in range(so.shape[1] - 4):
        ee, cu, g = so[i, t, 0], so[i, t, 1:], gg[i]
        dd = np.linalg.norm(cu - ee, axis=-1); j = int(np.argmin(dd))
        if dd[j] >= 0.06 or (i, t) not in idx_of:
            continue
        side = float(unit(ee - cu[j]) @ unit(g[j] - cu[j]))
        (ws if side > 0.3 else cs if side < -0.3 else []).append((idx_of[(i, t)], i, t, j))
rng = np.random.RandomState(20261124)
N = int(os.environ.get("NWIN", "1024")); K = 4
sel = dict(wrong_side=[ws[k] for k in rng.choice(len(ws), min(N, len(ws)), replace=False)],
           correct_side=[cs[k] for k in rng.choice(len(cs), min(N, len(cs)), replace=False)])


def into(m, ee, c):
    return (np.linalg.norm(m, axis=-1) > 0.015) & ((unit(m) * unit(c - ee)).sum(-1) > 0.5)


res = json.load(open(os.path.join(V2, "results/offline_ws_check.json"))) if os.path.exists(os.path.join(V2, "results/offline_ws_check.json")) else {}
out = dict(model=spec, n_ws_windows_total=len(ws), n_cs_windows_total=len(cs))
for nm, L in sel.items():
    m_into, e_into, l1 = [], [], []
    for b in range(0, len(L), 64):
        chunk = L[b:b + 64]
        items = [ds[k] for k, _, _, _ in chunk]
        C = {kk: torch.stack([torch.as_tensor(x.conditions[kk]) for x in items]).float() for kk in items[0].conditions}
        g = torch.Generator().manual_seed(1000 + b)
        x0 = torch.randn((K * len(chunk), w.horizon, w.transition_dim), generator=g)
        with torch.no_grad():
            tr = w.conditional_sample({kk: v.repeat(K, 1) for kk, v in C.items()}, n_steps=4, noise=x0, solver="euler", verbose=False).trajectories
        a = norm.unnormalize(tr[:, 0, :w.action_dim].numpy(), "actions").reshape(K, len(chunk), -1)
        for r, (_, i, t, j) in enumerate(chunk):
            ee, c = so[i, t, 0], so[i, t, 1 + j]
            m_into.append(into(0.125 * np.clip(a[:, r, :2], -1, 1), ee, c).mean())
            e_into.append(float(into(0.125 * np.clip(act[i, t, None, :2], -1, 1), ee, c)[0]))
            l1.append(float(np.abs(a[:, r] - act[i, t]).mean()))
    out[nm] = dict(n=len(L), p_into_model=float(np.mean(m_into)), p_into_expert=float(np.mean(e_into)), first_action_l1=float(np.mean(l1)))
    print(NAME, nm, out[nm], flush=True)
res[NAME] = out
json.dump(res, open(os.path.join(V2, "results/offline_ws_check.json"), "w"), indent=1)
