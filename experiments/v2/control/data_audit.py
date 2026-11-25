"""Training-data audit (3C replay buffer, ground-truth planar states): action magnitudes, cube jumps,
displaced/off-table states and recovery examples. CPU only -> results/data_audit.json"""
import json, os, pickle
import numpy as np
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pickle.load(open("ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl", "rb"))
so, sg, A = d["state_observations"][..., :2].astype(np.float64), d["state_goals"][..., :2].astype(np.float64), d["actions"].astype(np.float64)
N, T = A.shape[:2]
cube, goal = so[:, :, 1:], sg[:, :, 1:]                                   # [N,T,3,2]
dist = np.linalg.norm(cube - goal, axis=-1)                               # per cube distance to goal
disp = np.linalg.norm(np.diff(cube, axis=1), axis=-1)                     # [N,T-1,3] per-step cube displacement
cmd = 0.125 * np.linalg.norm(np.clip(A, -1, 1)[..., :2], axis=-1)
q = lambda v, p=(.5, .9, .99): [round(float(x), 4) for x in np.quantile(v, p)]
off = (np.abs(cube[..., 0]) > 0.25) | (np.abs(cube[..., 1]) > 0.30)
fin_succ = (dist[:, -1] <= 0.04).all(-1)
# recovery: a cube's goal distance rises by >=4 cm within one step (knocked away) and the episode still ends solved
knock = (np.diff(dist, axis=1) >= 0.04)                                   # [N,T-1,3]
ep_knock = knock.any((1, 2))
res = dict(n_episodes=int(N), horizon=int(T),
           info_goal_success_frac_mean=float(d["info_goal_success_frac"].mean()),
           demo_final_all_cubes_within_4cm=float(fin_succ.mean()),
           action_cmd_m_quantiles_all=q(cmd), action_cmd_m_quantiles_first30=q(cmd[:, :30]), action_cmd_m_quantiles_last20=q(cmd[:, -20:]),
           frac_steps_any_cube_jump_ge4cm=float((disp >= 0.04).any(-1).mean()),
           frac_episodes_with_cube_jump_ge4cm=float((disp >= 0.04).any((1, 2)).mean()),
           cube_step_disp_quantiles_when_moving=q(disp[disp > 0.005], (.5, .9, .99, .999)),
           frac_states_t_ge20_any_cube_gt15cm_from_goal=float((dist[:, 20:] > 0.15).any(-1).mean()),
           frac_episodes_any_cube_gt15cm_after_t20=float((dist[:, 20:] > 0.15).any((1, 2)).mean()),
           frac_states_any_cube_off_table=float(off.any(-1).mean()),
           frac_episodes_any_cube_off_table=float(off.any((1, 2)).mean()),
           frac_episodes_with_knock_away_ge4cm=float(ep_knock.mean()),
           frac_knocked_episodes_ending_solved=float(fin_succ[ep_knock].mean()) if ep_knock.any() else None,
           n_knocked_episodes=int(ep_knock.sum()),
           init_max_dist_quantiles=q(dist[:, 0].max(-1)))
json.dump(res, open(os.path.join(V2, "results/data_audit.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
