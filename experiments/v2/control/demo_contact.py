"""Wrong-side contact in the expert demonstrations, with the same definitions as the policy analysis
(escape_geometry.py): EE within 6 cm of a cube, cube moves >= 1 cm (pushes) / >= 5 mm (sequence), side =
cos(EE - cube, goal - cube) > 0.3 -> EE on the goal side. Also: how often an expert push drives a cube within
5 cm of the edge / off the table, and what the expert does next. -> results/demo_contact.json"""
import json, os, pickle
import numpy as np
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pickle.load(open("ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl", "rb"))
so, sg = d["state_observations"][..., :2].astype(np.float64), d["state_goals"][0:1, 0:1, 1:, :2]
so = d["state_observations"][..., :2].astype(np.float64); g = d["state_goals"][:, 0, 1:, :2].astype(np.float64)
ee, cu = so[:, :, 0], so[:, :, 1:]                         # [N,T,2], [N,T,n,2]
N, T, n = cu.shape[:3]
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
c0, c1 = cu[:, :-1], cu[:, 1:]; e0 = ee[:, :-1]
mv = np.linalg.norm(c1 - c0, axis=-1); near = np.linalg.norm(c0 - e0[:, :, None], axis=-1) < 0.06
side = (unit(e0[:, :, None] - c0) * unit(g[:, None] - c0)).sum(-1)
away = (unit(c1 - c0) * unit(g[:, None] - c0)).sum(-1) < -0.3
P = near & (mv >= 0.01)
edge = lambda p: np.minimum(0.25 - np.abs(p[..., 0]), 0.30 - np.abs(p[..., 1]))
res = dict(n_pushes=int(P.sum()), frac_pushes_from_goal_side=float((side[P] > 0.3).mean()),
           frac_pushes_away_from_goal=float(away[P].mean()),
           frac_episodes_with_wrong_side_push=float((P & (side > 0.3)).any((1, 2)).mean()),
           frac_episodes_cube_within_5cm_of_edge=float((edge(cu) < 0.05).any((1, 2)).mean()),
           frac_episodes_cube_off_table=float((edge(cu) < 0).any((1, 2)).mean()),
           policy_reference=dict(successful_pushes_goal_side=0.067, escape_sequence_goal_side=0.36, note="probe R1+R2, s42"))
# consecutive wrong-side pushes of the same cube (the policy's escapes involve ~4-step sequences)
ws = P & (side > 0.3)
runs = []
for i in range(N):
    for j in range(n):
        k = 0
        for t in range(T - 1):
            if ws[i, t, j]:
                k += 1
            elif mv[i, t, j] < 0.005:
                continue
            else:
                if k:
                    runs.append(k)
                k = 0
        if k:
            runs.append(k)
res["wrong_side_run_length_hist"] = np.bincount(runs, minlength=6)[1:8].tolist() if runs else []
json.dump(res, open(os.path.join(V2, "results/demo_contact.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
