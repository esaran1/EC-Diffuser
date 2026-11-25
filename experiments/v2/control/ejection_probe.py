"""Ejection mechanism from probed baseline units (substep EE/cube states). CPU only.
For every control step: commanded planar EE displacement (0.125*|clip(a)_xy|), OSC target displacement
(after table limits), executed EE displacement, peak EE / cube speed within the step, EE-cube planar distance
at step start (contact proxy), per-cube displacement. Events:
  JUMP  = a cube moves >= 4 cm in one control step (ejection-scale; baseline failure median jump ~5 cm)
  PUSH  = a cube moves 0.5-4 cm in one step (ordinary push)
Compares commanded/executed motion at JUMPs vs PUSHes, success vs failure episodes, and checks the
probed rerun reproduces the canonical unit success vector exactly.
Usage: python ejection_probe.py [ckpt] [sets]   -> results/ejection_probe.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
U = os.path.join(V2, "../submission/results/units_v3")
CK = sys.argv[1] if len(sys.argv) > 1 else "s42_400k"
SETS = (sys.argv[2] if len(sys.argv) > 2 else "E0,E1s,E2s").split(",")
TABLE_TOP, HALF = 1.025, (0.25, 0.30)
JUMP, PUSH = 0.04, 0.005


def q(v, ps=(.1, .5, .9, .99)):
    v = np.asarray(v, float)
    return [round(float(x), 4) for x in np.quantile(v, ps)] if len(v) else None


rows, chk, ep_rows = [], {}, []
for s in SETS:
    z = np.load(os.path.join(U, "%s_c3_b16_euler4_fp16_probe_R1_%s.npz" % (CK, s)))
    c = np.load(os.path.join(U, "%s_c3_b16_euler4_fp16_R1_%s.npz" % (CK, s)))
    chk[s] = dict(success_identical=bool(np.array_equal(z["success"], c["success"])),
                  actions_identical=bool(np.array_equal(z["actions"], c["actions"])),
                  max_abs_action_diff=float(np.abs(z["actions"] - c["actions"]).max()))
    a = np.clip(z["actions"], -1, 1); ent = z["ent_xyz"].astype(np.float64)                     # [E,T,1+n,3] after step t
    ee_s = z["probe_ee_pos"].astype(np.float64); cv = z["probe_cube_vel"].astype(np.float64)    # [E,T,K,3], [E,T,K,n,3]
    ev = z["probe_ee_vel"].astype(np.float64); cp0 = z["probe_cube_pos"][:, :, 0].astype(np.float64)   # cubes at step start
    goal = z["probe_goal_pos"].astype(np.float64); succ = z["success"].astype(bool); gr = z["goal_rendered"]
    E, T = a.shape[:2]; n = ent.shape[2] - 1
    ee0 = ee_s[:, :, 0]                                                                          # EE at step start
    cmd = 0.125 * np.linalg.norm(a[..., :2], axis=-1)
    tgt = np.linalg.norm((goal - ee0)[..., :2], axis=-1)
    ee1 = ent[:, :, 0]; exe = np.linalg.norm((ee1 - ee0)[..., :2], axis=-1)
    ee_pk = np.linalg.norm(ev[..., :2], axis=-1).max(2)
    cube_after = ent[:, :, 1:]; disp = np.linalg.norm((cube_after - cp0)[..., :2], axis=-1)      # [E,T,n]
    cpk = np.linalg.norm(cv[..., :2], axis=-1).max(2)                                            # [E,T,n]
    dist0 = np.linalg.norm((cp0 - ee0[:, :, None])[..., :2], axis=-1)                           # EE-cube at step start
    gdist0 = np.linalg.norm(cp0[..., :2] - gr[:, None], axis=-1); gdist1 = np.linalg.norm(cube_after[..., :2] - gr[:, None], axis=-1)
    for e in range(E):
        fin = ent[e, -1, 1:]; off = (np.abs(fin[:, 0]) > HALF[0]) | (np.abs(fin[:, 1]) > HALF[1]) | (fin[:, 2] < TABLE_TOP - 0.02)
        jumps = np.argwhere(disp[e] >= JUMP)
        ep_rows.append(dict(set=s, ep=e, success=bool(succ[e]), n_jumps=len(jumps), first_jump_t=int(jumps[0, 0]) if len(jumps) else -1,
                            cubes_off_table_end=int(off.sum()), final_d=float(z["final_d"][e])))
        for t in range(T):
            for j in range(n):
                if disp[e, t, j] < PUSH:
                    continue
                prev = cmd[e, t - 1] if t > 0 else np.nan
                mv = (cube_after[e, t, j] - cp0[e, t, j])[:2]; emv = (ee1[e, t] - ee0[e, t])[:2]
                rows.append(dict(set=s, ep=e, t=t, cube=j, success=bool(succ[e]), kind="JUMP" if disp[e, t, j] >= JUMP else "PUSH",
                                 disp=disp[e, t, j], cmd=cmd[e, t], cmd_prev=prev, tgt=tgt[e, t], exe=exe[e, t], ee_peak_v=ee_pk[e, t],
                                 cube_peak_v=cpk[e, t, j], ee_cube_dist0=dist0[e, t, j],
                                 cos_ee_cube=float(mv @ emv / (np.linalg.norm(mv) * np.linalg.norm(emv) + 1e-9)),
                                 goal_gain=gdist0[e, t, j] - gdist1[e, t, j],
                                 cube_z_end=cube_after[e, t, j, 2]))
    # whole-step movement distributions for cap selection (all steps, by episode outcome and phase)
    chk[s]["_dist"] = dict(cmd_s=cmd[succ].ravel(), cmd_f=cmd[~succ].ravel(), exe_s=exe[succ].ravel(), exe_f=exe[~succ].ravel(),
                           cmd_early_contact_s=cmd[succ][:, :30][dist0[succ][:, :30].min(-1) < 0.06].ravel(),
                           ratio=(exe / np.maximum(cmd, 1e-6))[cmd > 0.02].ravel(), cmd_gt2=cmd[cmd > 0.02].ravel(),
                           exe_gt2=exe[cmd > 0.02].ravel())

R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
J = R["kind"] == "JUMP"; P = ~J; S = R["success"]
res = dict(ckpt=CK, sets=SETS, n_episodes=len(ep_rows), n_fail=int(sum(not r["success"] for r in ep_rows)),
           reproduces_canonical={s: {k: v for k, v in d.items() if k != "_dist"} for s, d in chk.items()},
           thresholds_m=dict(jump=JUMP, push=PUSH))
D = {k: np.concatenate([chk[s]["_dist"][k] for s in SETS]) for k in chk[SETS[0]]["_dist"]}
res["command_vs_execution"] = dict(
    exe_over_cmd_quantiles_for_cmd_gt_2cm=q(D["ratio"]),
    corr_cmd_exe=float(np.corrcoef(D["cmd_gt2"], D["exe_gt2"])[0, 1]),
    cmd_quantiles_success_eps=q(D["cmd_s"]), cmd_quantiles_fail_eps=q(D["cmd_f"]),
    exe_quantiles_success_eps=q(D["exe_s"]), exe_quantiles_fail_eps=q(D["exe_f"]),
    cmd_quantiles_success_early_near_cube=q(D["cmd_early_contact_s"]))
for nm, m in (("JUMP_all", J), ("JUMP_in_fail_eps", J & ~S), ("JUMP_in_success_eps", J & S), ("PUSH_in_success_eps", P & S), ("PUSH_in_fail_eps", P & ~S)):
    res[nm] = dict(n=int(m.sum()), **{k: q(R[k][m]) for k in ("disp", "cmd", "cmd_prev", "tgt", "exe", "ee_peak_v", "cube_peak_v", "ee_cube_dist0", "cos_ee_cube", "goal_gain", "cube_z_end")})
# does a large command precede the jump?  P(JUMP | contact step, command bin)
bins = [0, 0.03, 0.06, 0.09, 0.125, 0.2]
res["P_jump_given_cmd_bin_among_cube_moving_steps"] = [
    dict(cmd_bin_m=[bins[i], bins[i + 1]], n=int(((R["cmd"] >= bins[i]) & (R["cmd"] < bins[i + 1])).sum()),
         p_jump=float(J[(R["cmd"] >= bins[i]) & (R["cmd"] < bins[i + 1])].mean()) if ((R["cmd"] >= bins[i]) & (R["cmd"] < bins[i + 1])).any() else None)
    for i in range(len(bins) - 1)]
EP = ep_rows; fe = [r for r in EP if not r["success"]]; se_ = [r for r in EP if r["success"]]
res["episodes"] = dict(
    fail_with_jump=float(np.mean([r["n_jumps"] > 0 for r in fe])), success_with_jump=float(np.mean([r["n_jumps"] > 0 for r in se_])),
    fail_first_jump_t_quantiles=q([r["first_jump_t"] for r in fe if r["n_jumps"] > 0], (.25, .5, .75)),
    fail_cube_off_table_end=float(np.mean([r["cubes_off_table_end"] > 0 for r in fe])),
    success_cube_off_table_end=float(np.mean([r["cubes_off_table_end"] > 0 for r in se_])))
json.dump(res, open(os.path.join(V2, "results/ejection_probe.json"), "w"), indent=1)
np.savez_compressed(os.path.join(V2, "results/ejection_probe_events.npz"), **R)
print(json.dumps(res, indent=1))
