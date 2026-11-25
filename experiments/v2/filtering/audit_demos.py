"""Audit of the original 3-cube PandaPush demonstrations (2000 complete 100-step episodes, external ECRL expert).
-> results/demo_audit.json. Definitions:
  success        : stored info_goals_reached == 1 (checked against final max cube-goal distance <= 4 cm)
  off_table      : any cube centre outside the table top |x|>0.25 or |y|>0.30 at any step
  timeout        : not successful at step 100 (episodes have no terminal flags; all run the full horizon)
  wrong_way_push : a step where an unsolved cube (>4 cm from goal) moves >1 cm farther from its goal while the EE is
                   within 6 cm of it on its goal side (cos > 0.3)  [same contact geometry as the policy analysis]
  recovery       : a cube that was within 4 cm of its goal leaves (>6 cm) and later returns within 4 cm, or a
                   wrong-way push followed by episode success
Training semantics: unsuccessful episodes are NOT dropped by the loader; GoalDataset relabels them with a hindsight
goal = their own final observation (diffuser/datasets/sequence.py __getitem__)."""
import json, os, pickle
import numpy as np
ROOT = "/home/jren313/EC-Diffuser-1"; OUT = os.path.join(ROOT, "experiments/v2/results/demo_audit.json")
r = pickle.load(open(os.path.join(ROOT, "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"), "rb"))
so = r["state_observations"][..., :2].astype(np.float64); g = r["state_goals"][:, 0, 1:, :2].astype(np.float64)
ee, cu = so[:, :, 0], so[:, :, 1:]; N, T = ee.shape[:2]
succ = r["info_goals_reached"] == 1
d = np.linalg.norm(cu - g[:, None], axis=-1)                                   # [N,T,3]
off = (np.abs(cu[..., 0]) > 0.25) | (np.abs(cu[..., 1]) > 0.30)               # [N,T,3]
off_ep = off.any((1, 2)); off_first = np.where(off_ep, off.any(2).argmax(1), -1)
rel = ee[:, :, None] - cu; rn = np.linalg.norm(rel, axis=-1)
gdir = g[:, None] - cu; gdir /= np.linalg.norm(gdir, axis=-1, keepdims=True) + 1e-9
cosb = (rel / (rn[..., None] + 1e-9) * gdir).sum(-1)
ws = (d > 0.04) & (rn < 0.06) & (cosb > 0.3)                                   # [N,T,3] wrong-side contact
ww = ws[:, :-1] & (d[:, 1:] - d[:, :-1] > 0.01)                                # wrong-way push at step t
ww_ep = ww.any((1, 2))
solved = d <= 0.04
rec_cube = np.zeros(N, bool)
for i in range(N):
    for j in range(3):
        s = solved[i, :, j]
        if s.any():
            t0 = s.argmax(); lost = np.where((d[i, t0:, j] > 0.06))[0]
            if len(lost) and s[t0 + lost[0]:].any():
                rec_cube[i] = True
fin = d[:, -1].max(1)
res = dict(n_episodes=int(N), horizon=int(T), complete_episodes=True,
           success=float(succ.mean()), n_success=int(succ.sum()), success_flag_vs_final_d_le_4cm_agreement=float((succ == (fin <= 0.04)).mean()),
           timeout_unsuccessful=float((~succ).mean()),
           off_table_episodes=float(off_ep.mean()), n_off_table_episodes=int(off_ep.sum()),
           off_table_and_success=int((off_ep & succ).sum()), off_table_first_step=off_first[off_ep].tolist(),
           unsuccessful_with_off_table=int((off_ep & ~succ).sum()), unsuccessful_without_off_table=int((~off_ep & ~succ).sum()),
           wrong_side_contact_steps_frac=float(ws.any(2).mean()), wrong_way_push_episodes=float(ww_ep.mean()), n_wrong_way_push_episodes=int(ww_ep.sum()),
           wrong_way_push_then_success=int((ww_ep & succ).sum()), solved_lost_recovered_episodes=int(rec_cube.sum()),
           goal_success_frac_unsuccessful=np.round(r["info_goal_success_frac"][~succ], 3).tolist(),
           final_maxd_unsuccessful_cm=np.round(100 * fin[~succ], 1).tolist(),
           training_semantics="unsuccessful episodes kept with hindsight goal = own final observation (sequence.py)",
           windows_total=int(N * (T - 1)), windows_in_off_table_episodes=int(off_ep.sum() * (T - 1)),
           windows_in_unsuccessful_episodes=int((~succ).sum() * (T - 1)))
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=1)); print("off first steps", res["off_table_first_step"])
