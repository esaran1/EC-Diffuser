"""corr4 post-failure DIAGNOSTIC (not a gate; written after the offline gate failed, thresholds untouched).
Question: did corr4 fail to LEARN its round-2 labels, or learn them on their own states without transfer to the
corr3 hover states? For teacher-mode rows of the round-2 collection (r2c C00-C31, gen r1 teacher on the corr3 student):
  train          rows corr4 trained on (manifest segments, start positions < n_start)
  heldout_ver    rows of segments that passed filter + verify but were beyond the 50% budget (never trained)
  heldout_unver  rows of triggered segments rejected by the filter/verification (never trained; teacher still acted)
  tr3_fill       rows of corr3-verified segments (trained by BOTH corr3 and corr4; reference)
Per state: 4 keyed NFE4 samples -> m = 0.125*clip(a_xy); cos(m, executed teacher displacement), |m - m_teacher|,
P(into) (|m|>1.5 cm, cos(m, cube-EE)>0.5). Breakdowns: target edge distance < 5 cm, EE on the goal side within 6 cm.
Usage: [DEVICE=cpu] offline_fit.py PREFIX:EPOCH NAME -> results/offline_fit.json (merged)"""
import json, os, sys
DEV = os.environ.get("DEVICE", "cpu")
if DEV == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser"), HERE]; os.chdir(ROOT); torch.set_num_threads(int(os.environ.get("THREADS", "16")))
from diffuser.utils.serialization import load_config  # noqa: E402
import build_buffer_short as B  # noqa: E402
from verify_segments import verify  # noqa: E402
RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed42"; OUT = os.path.join(V2, "results/corrective"); K = 4
CAP = dict(train=1600, heldout_ver=10 ** 6, heldout_unver=1600, tr3_fill=800)
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
edge = lambda p: float(np.min(np.array([0.25, 0.30]) - np.abs(p)))


def states():
    man = json.load(open(os.path.join(OUT, "corr4_manifest.json")))
    used = {(s["src"], s["set"], s["ep"], s["t0"]): s["n_start"] for s in man["segments"]}
    k2, _ = B.select("r2c", ["C%02d" % i for i in range(32)], verify); kept = {(k["set"], k["ep"], k["t0"]) for k in k2}
    G = {g: [] for g in CAP}; cache = {}

    def row(tag, s, e, t, j):
        if (tag, s) not in cache:
            Zf = np.load(os.path.join(OUT, "%s_%s_teacheron_R1.npz" % (tag, s)))
            cache[(tag, s)] = {k: Zf[k] for k in ("obs", "goal_obs", "states", "goal_rendered", "actions")}
        Z = cache[(tag, s)]; st = Z["states"][e].astype(np.float64); gr = Z["goal_rendered"][e].astype(np.float64)
        ee, c, g = st[t, 0], st[t, 1 + j], gr[j]
        gs = float(unit(ee - c) @ unit(g - c)) > 0.3 and np.linalg.norm(ee - c) < 0.06
        return dict(obs=Z["obs"][e, t].reshape(-1).astype(np.float32), goal=Z["goal_obs"][e].reshape(-1).astype(np.float32),
                    ee=ee, cube=c, mt=0.125 * np.clip(Z["actions"][e, t, :2].astype(np.float64), -1, 1), near=edge(c) < 0.05, gside=gs)

    for s in ["C%02d" % i for i in range(32)]:
        J = json.load(open(os.path.join(OUT, "r2c_%s_teacheron_R1.json" % s))); M = np.load(os.path.join(OUT, "r2c_%s_teacheron_R1.npz" % s))["mode"]
        for sg in J["segments"]:
            e, j, t0, t1 = sg["set_ep"], sg["cube"], sg["t0"], sg.get("t1", sg["t0"])
            key = ("r2c", s, e, t0)
            if key in used:
                G["train"] += [row("r2c", s, e, t, j) for t in range(t0, t0 + used[key])]
            else:
                g = "heldout_ver" if (s, e, t0) in kept else "heldout_unver"
                G[g] += [row("r2c", s, e, t, j) for t in range(t0, t1) if M[e, t] == 1]
    for sg in man["segments"]:
        if sg["src"] == "tr3":
            G["tr3_fill"] += [row("tr3", sg["set"], sg["ep"], t, sg["cube"]) for t in range(sg["t0"], sg["t0"] + sg["n_start"])]
    rng = np.random.RandomState(20261126)
    for g in G:
        if len(G[g]) > CAP[g]:
            G[g] = [G[g][i] for i in sorted(rng.choice(len(G[g]), CAP[g], replace=False))]
    return G


def main(spec, name):
    pre, ep = spec.split(":"); base = "data/panda_push/" + pre
    mc = load_config(base, RUN, "model_config.pkl"); dc = load_config(base, RUN, "diffusion_config.pkl")
    w = dc._class(mc._class(**mc._dict), **dc._dict)
    miss, unexp = w.load_state_dict(torch.load(os.path.join(base, RUN, "state_%s.pt" % ep), map_location="cpu")["ema"], strict=False)
    assert not unexp and not [k for k in miss if "loss_weight" not in k]; w.eval(); w.to(DEV)
    dsc = load_config("data/panda_push/flow", RUN, "dataset_config.pkl"); dsc._dict["dataset_path"] = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"
    norm = dsc(seed=42).normalizer; out = dict(model=spec, device=DEV)
    for gname, S in states().items():
        cos, err, into = [], [], []
        for b in range(0, len(S), 64):
            ch = S[b:b + 64]; obs = np.stack([x["obs"] for x in ch]); goal = np.stack([x["goal"] for x in ch])
            C = {0: torch.as_tensor(norm.normalize(obs, "observations")).float().to(DEV), w.horizon - 1: torch.as_tensor(norm.normalize(goal, "observations")).float().to(DEV)}
            g = torch.Generator().manual_seed(5353 + b); x0 = torch.randn((K * len(ch), w.horizon, w.transition_dim), generator=g).to(DEV)
            with torch.no_grad():
                tr = w.conditional_sample({k: v.repeat(K, 1) for k, v in C.items()}, n_steps=4, noise=x0, solver="euler", verbose=False).trajectories
            a = norm.unnormalize(tr[:, 0, :w.action_dim].cpu().numpy(), "actions").reshape(K, len(ch), -1)
            for r, x in enumerate(ch):
                m = 0.125 * np.clip(a[:, r, :2], -1, 1)
                cos.append(float(np.mean((unit(m) * unit(x["mt"])).sum(-1))) if np.linalg.norm(x["mt"]) > 1e-4 else np.nan)
                err.append(float(np.linalg.norm(m - x["mt"], axis=-1).mean()))
                into.append(float(((np.linalg.norm(m, axis=-1) > 0.015) & ((unit(m) * unit(x["cube"] - x["ee"])).sum(-1) > 0.5)).mean()))
        cos, err, into = map(np.array, (cos, err, into)); near = np.array([x["near"] for x in S]); gs = np.array([x["gside"] for x in S])
        f = lambda v, msk: (round(float(np.nanmean(v[msk])), 4) if msk.any() else None)
        out[gname] = dict(n=len(S), cos=f(cos, near | ~near), err_m=f(err, near | ~near), p_into=f(into, near | ~near),
                          teacher_p_into=round(float(np.mean([(np.linalg.norm(x["mt"]) > 0.015) and float(unit(x["mt"]) @ unit(x["cube"] - x["ee"])) > 0.5 for x in S])), 4),
                          n_near5=int(near.sum()), cos_near5=f(cos, near), n_goalside=int(gs.sum()), cos_goalside=f(cos, gs), cos_goalside_near5=f(cos, gs & near))
        print(name, gname, json.dumps(out[gname]), flush=True)
    P = os.path.join(V2, "results/offline_fit.json"); R = json.load(open(P)) if os.path.exists(P) else {}
    R[name] = out; json.dump(R, open(P, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
