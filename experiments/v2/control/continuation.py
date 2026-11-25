"""P(next cube-moving step of the same cube is again a wrong-side push | current step is a wrong-side push),
expert demos vs policy (probe R1+R2, s42). Same definitions as demo_contact.py / escape_geometry.py.
Also the expert's next EE move after a wrong-side push (cos with direction away from the cube).
-> results/continuation.json"""
import json, os, pickle
import numpy as np
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); U = os.path.join(V2, "../submission/results/units_v3")
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def cont(ee, cu, g):
    """ee [T+1,2] positions at step starts (+final), cu [T+1,n,2], g [n,2] -> list of (is_ws, next_is_ws, next_ee_away_cos)."""
    out = []
    T = ee.shape[0] - 1
    for j in range(cu.shape[1]):
        ws, mvd = [], []
        for t in range(T):
            c0, c1, e = cu[t, j], cu[t + 1, j], ee[t]
            moved = np.linalg.norm(c1 - c0) >= 0.005 and np.linalg.norm(c0 - e) < 0.06
            w = moved and unit(e - c0) @ unit(g[j] - c0) > 0.3 and unit(c1 - c0) @ unit(g[j] - c0) < -0.3
            ws.append(w); mvd.append(moved)
        for t in range(T - 1):
            if ws[t]:
                nxt = next((k for k in range(t + 1, T) if mvd[k]), None)
                away = float(unit(ee[t + 2] - ee[t + 1]) @ unit(ee[t + 1] - cu[t + 1, j])) if t + 2 <= T else np.nan
                out.append((True, bool(ws[nxt]) if nxt is not None else False, away, nxt is not None and nxt == t + 1))
    return out


d = pickle.load(open("ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl", "rb"))
so = d["state_observations"][..., :2].astype(np.float64); g = d["state_goals"][:, 0, 1:, :2].astype(np.float64)
ex = [r for i in range(len(so)) for r in cont(so[i, :, 0], so[i, :, 1:], g[i])]
po = []
for R in (1, 2):
    for s in ("E0", "E1s", "E2s"):
        z = np.load(os.path.join(U, "s42_400k_c3_b16_euler4_fp16_probe_R%d_%s.npz" % (R, s)))
        ent = z["ent_xyz"][..., :2].astype(np.float64); cp0 = z["probe_cube_pos"][:, :, 0, :, :2].astype(np.float64)
        ee0 = z["probe_ee_pos"][:, :, 0, :2].astype(np.float64)
        for e in range(len(ent)):
            ee = np.concatenate([ee0[e], ent[e, -1:, 0]], 0); cu = np.concatenate([cp0[e], ent[e, -1:, 1:]], 0)
            po += cont(ee, cu, z["goal_rendered"][e].astype(np.float64))
f = lambda L, i: float(np.nanmean([x[i] for x in L]))
res = dict(expert=dict(n_wrong_side_pushes=len(ex), p_next_push_also_wrong_side=f(ex, 1), next_ee_move_away_from_cube_cos_mean=f(ex, 2),
                       p_cube_pushed_again_immediately=f(ex, 3)),
           policy_s42=dict(n_wrong_side_pushes=len(po), p_next_push_also_wrong_side=f(po, 1), next_ee_move_away_from_cube_cos_mean=f(po, 2),
                           p_cube_pushed_again_immediately=f(po, 3)))
json.dump(res, open(os.path.join(V2, "results/continuation.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
