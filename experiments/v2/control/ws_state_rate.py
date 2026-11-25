"""Conditional behaviour in WRONG-SIDE CONTACT STATES (EE within 6 cm of a cube and on its goal side,
side > 0.3, at the start of a step): P(the step pushes that cube >= 5 mm away from its goal), expert vs policy.
Also counts the demonstration windows that start in such states (candidate targeted-training set).
-> results/ws_state_rate.json"""
import json, os, pickle
import numpy as np
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); U = os.path.join(V2, "../submission/results/units_v3")
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def rates(ee0, c0, c1, g):
    """ee0 [T,2], c0/c1 [T,n,2] cube at step start/end, g [n,2] -> (n_states, n_wrong_push, per-step mask)"""
    near = np.linalg.norm(c0 - ee0[:, None], axis=-1) < 0.06
    side = (unit(ee0[:, None] - c0) * unit(g[None] - c0)).sum(-1) > 0.3
    st = near & side
    push = (np.linalg.norm(c1 - c0, axis=-1) >= 0.005) & ((unit(c1 - c0) * unit(g[None] - c0)).sum(-1) < -0.3)
    return int(st.sum()), int((st & push).sum()), st.any(-1)


d = pickle.load(open("ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl", "rb"))
so = d["state_observations"][..., :2].astype(np.float64); g = d["state_goals"][:, 0, 1:, :2].astype(np.float64)
ns = nw = 0; win = 0; win_t = []
for i in range(len(so)):
    a, b, m = rates(so[i, :-1, 0], so[i, :-1, 1:], so[i, 1:, 1:], g[i]); ns += a; nw += b
    idx = np.where(m[:-4])[0]; win += len(idx); win_t += idx.tolist()       # windows (H=5) starting in such a state
ps = pw = 0
for R in (1, 2):
    for s in ("E0", "E1s", "E2s"):
        z = np.load(os.path.join(U, "s42_400k_c3_b16_euler4_fp16_probe_R%d_%s.npz" % (R, s)))
        ent = z["ent_xyz"][..., :2].astype(np.float64); cp0 = z["probe_cube_pos"][:, :, 0, :, :2].astype(np.float64)
        ee0 = z["probe_ee_pos"][:, :, 0, :2].astype(np.float64)
        for e in range(len(ent)):
            a, b, _ = rates(ee0[e], cp0[e], ent[e, :, 1:], z["goal_rendered"][e].astype(np.float64)); ps += a; pw += b
res = dict(expert=dict(n_states=ns, p_push_away=nw / ns), policy_s42=dict(n_states=ps, p_push_away=pw / ps),
           demo_windows_starting_in_ws_state=win, demo_windows_total=int(len(so) * (so.shape[1] - 4)),
           frac_windows=win / (len(so) * (so.shape[1] - 4)), window_start_t_quantiles=np.quantile(win_t, [.25, .5, .75]).tolist())
json.dump(res, open(os.path.join(V2, "results/ws_state_rate.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
