"""P1 feasibility, PandaPush stage A (CPU torch; plan_p1_feasibility.json). Difficult held-out states of ctl10k from its own
teacher-off logs dxk_D0-D7 (failed episodes; EE within 6 cm of an unsolved on-table cube; command >= 5 mm; the command did not
execute (ratio < 0.3) or no cube progress over the next 3 steps); up to 300, <= 3 per episode. K = 16 candidate plans per state
from the SAME checkpoint (uwm_ctl_ext s42 final), first action a0 stored. -> consolidation/p1_panda_stageA.npz"""
import json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(V2, "pusht/diag")]
os.environ["EC_LOAD_WEIGHTS_ONLY"] = "1"; torch.set_num_threads(16)
from offline_rot_check import loader  # noqa: E402
CR = os.path.join(V2, "results/corrective"); K = 16; SOLVED = 0.04


def unsolved_on_table(c, g):
    return (np.linalg.norm(c - g, axis=-1) > SOLVED) & (np.abs(c[..., 0]) <= 0.25) & (np.abs(c[..., 1]) <= 0.30)


def main():
    t0 = time.time(); rs = np.random.RandomState(0); pick = []; logs = {}
    for s in range(8):
        z = np.load(os.path.join(CR, f"dxk_D{s}_teacheroff_R1.npz")); logs[s] = z
        st, g, A, ok = z["states"], z["goal_rendered"], z["actions"], z["success"].astype(bool); N, T = A.shape[:2]
        ee, cub = st[:, :, 0], st[:, :, 1:]
        cmd = A[..., :2] * 0.125; cn = np.linalg.norm(cmd, axis=-1); exe = ee[:, 1:T + 1] - ee[:, :T]
        ratio = (exe * cmd).sum(-1) / np.maximum(cn ** 2, 1e-12)
        d = np.linalg.norm(cub - g[:, None], axis=-1)                       # [N, T+1, 3]
        un = unsolved_on_table(cub, g[:, None])
        near = ((np.linalg.norm(cub - ee[:, :, None], axis=-1) < 0.06) & un).any(-1)[:, :T]
        prog3 = np.stack([((d[:, t] - d[:, min(t + 3, T)]) * un[:, t]).sum(-1) for t in range(T)], 1)
        m = (~ok[:, None]) & near & (cn >= 0.005) & ((ratio < 0.3) | (prog3 < 0.002))
        for i, t in np.argwhere(m):
            pick.append((s, int(i), int(t), bool(ratio[i, t] < 0.3)))
    rs.shuffle(pick); per = {}; sel = []
    for s, i, t, ne in pick:
        if per.get((s, i), 0) < 3:
            per[(s, i)] = per.get((s, i), 0) + 1; sel.append((s, i, t, ne))
        if len(sel) >= 300:
            break
    print("available", len(pick), "picked", len(sel), "nonexec", sum(x[3] for x in sel), flush=True)
    diff, nz = loader()("uwm_ctl_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42", "final"); H, ad, Dm = diff.horizon, diff.action_dim, diff.transition_dim
    cand = np.zeros((len(sel), K, 3), np.float32); tl = []
    for j0 in range(0, len(sel), 8):
        ch = sel[j0:j0 + 8]
        o = np.concatenate([np.repeat(logs[s]["obs"][i, t][None], K, 0) for s, i, t, _ in ch]).astype(np.float32)
        g = np.concatenate([np.repeat(logs[s]["goal_obs"][i][None], K, 0) for s, i, t, _ in ch]).astype(np.float32)
        on = nz.normalize(o.reshape(len(o), -1), "observations").astype(np.float32); gn = nz.normalize(g.reshape(len(g), -1), "observations").astype(np.float32)
        noise = torch.from_numpy(rs.randn(len(o), H, Dm).astype(np.float32)); t1 = time.time()
        with torch.no_grad():
            smp = diff.conditional_sample({0: torch.from_numpy(on), H - 1: torch.from_numpy(gn)}, noise=noise, n_steps=4, sort_by_value=False, verbose=False)
        tl.append((time.time() - t1, len(o)))
        cand[j0:j0 + len(ch)] = nz.unnormalize(smp.trajectories.numpy()[:, 0, :ad], "actions").reshape(len(ch), K, ad)
        if j0 % 80 == 0:
            print(j0, "%.0fs" % (time.time() - t0), flush=True)
    np.savez_compressed(os.path.join(HERE, "p1_panda_stageA.npz"), set=np.array([x[0] for x in sel]), ep=np.array([x[1] for x in sel]), t=np.array([x[2] for x in sel]),
                        nonexec=np.array([x[3] for x in sel]), cand=cand, executed=np.stack([logs[s]["actions"][i, t] for s, i, t, _ in sel]),
                        cpu_sample_s_per_256=np.array([s_ / n_ * 256 for s_, n_ in tl]))
    print("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
