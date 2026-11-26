"""Offline hover-state test (gates_corr4.json): held-out states where corr3 hovered in its D0-D7 NEW on-table failures
(diagnostic rollouts dxc; never trained on): failing cube unsolved, EE within 10 cm, cube not moving. Per state: 4 keyed
NFE4 samples -> commanded displacement m; reports mean cos(m, teacher-v3 action), P(into) (|m|>1.5 cm, cos(m, c-e)>0.5),
P(goal-side approach) and move magnitude. Usage: [DEVICE=cuda] offline_hover.py PREFIX:EPOCH NAME -> results/offline_hover.json"""
import json, os, sys
DEV = os.environ.get("DEVICE", "cpu")
if DEV == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser"), HERE]; os.chdir(ROOT); torch.set_num_threads(int(os.environ.get("THREADS", "8")))
from diffuser.utils.serialization import load_config  # noqa: E402
from teacher_v3 import TeacherV3  # noqa: E402
RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed42"; OUT = os.path.join(V2, "results/corrective"); K = 4
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def states():
    D = json.load(open(os.path.join(V2, "results/diag_contact_D.json"))); A, B = D["episodes"]["A"], D["episodes"]["B"]
    S, cache = [], {}
    for a, b in zip(A, B):
        if a["success"] or a["offtable"] or not b["success"]:
            continue
        if a["set"] not in cache:
            cache[a["set"]] = np.load(os.path.join(OUT, "dxc_%s_teacheroff_R1.npz" % a["set"]))
        Z = cache[a["set"]]; i = a["ep"]; st = Z["states"][i].astype(np.float64); gr = Z["goal_rendered"][i].astype(np.float64); j = a["stuck_cube"]
        for t in range(25, 100):
            e, c = st[t, 0], st[t, 1 + j]
            if np.linalg.norm(c - gr[j]) <= 0.04 or np.linalg.norm(e - c) >= 0.10 or np.linalg.norm(st[t + 1, 1 + j] - c) > 0.003:
                continue
            ta, ph = TeacherV3(j).act(e, st[t, 1:], gr)
            S.append(dict(obs=Z["obs"][i, t].reshape(-1).astype(np.float32), goal=Z["goal_obs"][i].reshape(-1).astype(np.float32),
                          ee=e, cube=c, goal_xy=gr[j], t3=0.125 * np.asarray(ta[:2], np.float64), ph=ph))
    return S


def main(spec, name):
    pre, ep = spec.split(":"); base = "data/panda_push/" + pre
    mc = load_config(base, RUN, "model_config.pkl"); dc = load_config(base, RUN, "diffusion_config.pkl")
    w = dc._class(mc._class(**mc._dict), **dc._dict)
    miss, unexp = w.load_state_dict(torch.load(os.path.join(base, RUN, "state_%s.pt" % ep), map_location="cpu")["ema"], strict=False)
    assert not unexp and not [k for k in miss if "loss_weight" not in k]; w.eval(); w.to(DEV)
    dsc = load_config("data/panda_push/flow", RUN, "dataset_config.pkl"); dsc._dict["dataset_path"] = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"
    norm = dsc(seed=42).normalizer
    S = states(); cos, into, gside, mag = [], [], [], []
    for b in range(0, len(S), 64):
        ch = S[b:b + 64]; obs = np.stack([x["obs"] for x in ch]); goal = np.stack([x["goal"] for x in ch])
        C = {0: torch.as_tensor(norm.normalize(obs, "observations")).float().to(DEV), w.horizon - 1: torch.as_tensor(norm.normalize(goal, "observations")).float().to(DEV)}
        g = torch.Generator().manual_seed(4343 + b); x0 = torch.randn((K * len(ch), w.horizon, w.transition_dim), generator=g).to(DEV)
        with torch.no_grad():
            tr = w.conditional_sample({k: v.repeat(K, 1) for k, v in C.items()}, n_steps=4, noise=x0, solver="euler", verbose=False).trajectories
        a = norm.unnormalize(tr[:, 0, :w.action_dim].cpu().numpy(), "actions").reshape(K, len(ch), -1)
        for r, x in enumerate(ch):
            m = 0.125 * np.clip(a[:, r, :2], -1, 1)
            if np.linalg.norm(x["t3"]) > 1e-4:
                cos.append(float(np.mean((unit(m) * unit(x["t3"])).sum(-1))))
            into.append(float(((np.linalg.norm(m, axis=-1) > 0.015) & ((unit(m) * unit(x["cube"] - x["ee"])).sum(-1) > 0.5)).mean()))
            nxt = x["ee"] + m; side = (unit(nxt - x["cube"]) * unit(x["goal_xy"] - x["cube"])[None]).sum(-1)
            gside.append(float(((side > 0.3) & (np.linalg.norm(nxt - x["cube"], axis=-1) < 0.06)).mean())); mag.append(float(np.linalg.norm(m, axis=-1).mean()))
    out = dict(model=spec, n_states=len(S), teacher_v3_cos_mean=float(np.mean(cos)), teacher_v3_cos_median=float(np.median(cos)),
               frac_cos_gt_05=float(np.mean(np.array(cos) > 0.5)), p_into=float(np.mean(into)), p_goal_side_close_next=float(np.mean(gside)),
               move_m=float(np.mean(mag)), device=DEV)
    P = os.path.join(V2, "results/offline_hover.json"); R = json.load(open(P)) if os.path.exists(P) else {}
    R[name] = out; json.dump(R, open(P, "w"), indent=1); print(name, json.dumps(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
