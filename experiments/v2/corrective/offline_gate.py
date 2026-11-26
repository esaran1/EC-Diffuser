"""Offline gate (CPU) on HELD-OUT policy-visited states (validation rollouts V0-V3; never used for training) and on
expert states. For a model: 4 keyed NFE4 samples per state, first action -> commanded EE displacement
m = 0.125*clip(a)_xy (the deployed action path). Ground truth is used only to select/score states.
  pol_ws_edge : policy-mode states, unsolved cube (> 4 cm), EE within 6 cm on its goal side, cube < 10 cm from edge
  pol_ws_all  : same without the edge condition
  P(into)     : |m| > 1.5 cm and cos(m, cube - EE) > 0.5   (drives into the cube from the goal side)
  teacher_cos : cos(m, teacher v2 first action) at the same state (teacher evaluated fresh from ground truth)
  expert ws / cs windows (offline_ws_check selection, same seed): P(into) on wrong-/correct-side expert states
Usage: [STATES=v3] [DUMP=1] offline_gate.py PREFIX:EPOCH NAME  -> results/offline_gate.json (merged)
  STATES=v3 adds the frozen teacher-v3 validation rollouts W0/W1 (held out from all training) to the policy states"""
import json, os, pickle, sys
DEV = os.environ.get("DEVICE", "cpu")
if DEV == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser"), HERE]; os.chdir(ROOT); torch.set_num_threads(int(os.environ.get("THREADS", "16")))
from diffuser.utils.serialization import load_config  # noqa: E402
from teacher import Teacher, edge_dist  # noqa: E402
from teacher_v3 import TeacherV3  # noqa: E402
RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed42"; OUT = os.path.join(V2, "results/corrective")
spec, NAME = sys.argv[1], sys.argv[2]; pre, ep = spec.split(":")
base = "data/panda_push/" + pre
mc = load_config(base, RUN, "model_config.pkl"); dc = load_config(base, RUN, "diffusion_config.pkl")
w = dc._class(mc._class(**mc._dict), **dc._dict)
miss, unexp = w.load_state_dict(torch.load(os.path.join(base, RUN, "state_%s.pt" % ep), map_location="cpu")["ema"], strict=False)
assert not unexp and not [k for k in miss if "loss_weight" not in k]; w.eval(); w.to(DEV)
dsc = load_config("data/panda_push/flow", RUN, "dataset_config.pkl"); dsc._dict["dataset_path"] = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"
ds = dsc(seed=42); norm = ds.normalizer
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
K = 4


def sample(obs, goal):
    """obs/goal: [B, 480] raw DLP -> unnormalised first actions [K, B, 3]."""
    C = {0: torch.as_tensor(norm.normalize(obs, "observations")).float().to(DEV), w.horizon - 1: torch.as_tensor(norm.normalize(goal, "observations")).float().to(DEV)}
    g = torch.Generator().manual_seed(4242)
    x0 = torch.randn((K * len(obs), w.horizon, w.transition_dim), generator=g).to(DEV)
    with torch.no_grad():
        tr = w.conditional_sample({k: v.repeat(K, 1) for k, v in C.items()}, n_steps=4, noise=x0, solver="euler", verbose=False).trajectories
    return norm.unnormalize(tr[:, 0, :w.action_dim].cpu().numpy(), "actions").reshape(K, len(obs), -1)


# held-out policy states
S = []
SRC = [("val", ("V0", "V1"), "off"), ("val", ("V0", "V1"), "on"), ("val2", ("V2", "V3"), "on"), ("sval", ("V4", "V5"), "on"), ("sval", ("V4", "V5"), "off")]
if os.environ.get("STATES", "v1") == "v3":
    SRC += [("fv3", ("W0", "W1"), "on"), ("fv3", ("W0", "W1"), "off")]
for tag, sets, mode in SRC:
    for s in sets:
        p = os.path.join(OUT, "%s_%s_teacher%s_R1.npz" % (tag, s, mode))
        if not os.path.exists(p):
            continue
        Z = np.load(p); st = Z["states"].astype(np.float64); gr = Z["goal_rendered"].astype(np.float64)
        for e in range(st.shape[0]):
            for t in range(100):
                if Z["mode"][e, t] != 0:
                    continue
                ee, cu = st[e, t, 0], st[e, t, 1:]
                for j in range(3):
                    rel = ee - cu[j]; r = np.linalg.norm(rel)
                    if np.linalg.norm(gr[e, j] - cu[j]) > 0.04 and 1e-6 < r < 0.06 and (rel / r) @ unit(gr[e, j] - cu[j]) > 0.3:
                        S.append(dict(obs=Z["obs"][e, t].reshape(-1).astype(np.float32), goal=Z["goal_obs"][e].reshape(-1).astype(np.float32),
                                      ee=ee, cube=cu[j], cubes=cu, goals=gr[e], j=j, edge=edge_dist(cu[j]), src="%s_%s_%s" % (tag, s, mode), ep=e))
                        break
res_all = json.load(open(os.path.join(V2, "results/offline_gate.json"))) if os.path.exists(os.path.join(V2, "results/offline_gate.json")) else {}
out = dict(model=spec, n_policy_ws_states=len(S), n_policy_ws_edge_states=int(sum(x["edge"] < 0.10 for x in S)))
into, tcos, edge, t3cos, mag, away = [], [], [], [], [], []
for b in range(0, len(S), 64):
    ch = S[b:b + 64]
    a = sample(np.stack([x["obs"] for x in ch]), np.stack([x["goal"] for x in ch]))
    for r, x in enumerate(ch):
        m = 0.125 * np.clip(a[:, r, :2], -1, 1)
        into.append(((np.linalg.norm(m, axis=-1) > 0.015) & ((unit(m) * unit(x["cube"] - x["ee"])).sum(-1) > 0.5)).mean())
        ta, ph = Teacher(x["j"]).act(x["ee"], x["cubes"], x["goals"])
        tm = 0.125 * ta[:2]
        tcos.append(float(np.mean((unit(m) * unit(tm)).sum(-1))) if np.linalg.norm(tm) > 1e-4 else np.nan)
        edge.append(x["edge"])
        t3, _ = TeacherV3(x["j"]).act(x["ee"], x["cubes"], x["goals"]); t3m = 0.125 * t3[:2]
        t3cos.append(float(np.mean((unit(m) * unit(t3m)).sum(-1))) if np.linalg.norm(t3m) > 1e-4 else np.nan)
        mag.append(float(np.linalg.norm(m, axis=-1).mean()))
        away.append(float(((unit(m) * unit(x["ee"] - x["cube"])).sum(-1) > 0.5).mean()))
into, tcos, edge, t3cos, mag, away = map(np.asarray, (into, tcos, edge, t3cos, mag, away)); E = edge < 0.10
out.update(pol_ws_all_p_into=float(into.mean()), pol_ws_edge_p_into=float(into[E].mean()),
           pol_ws_all_teacher_cos=float(np.nanmean(tcos)), pol_ws_edge_teacher_cos=float(np.nanmean(tcos[E])),
           pol_ws_all_teacher_v3_cos=float(np.nanmean(t3cos)), pol_ws_edge_teacher_v3_cos=float(np.nanmean(t3cos[E])),
           pol_ws_all_move_m=float(mag.mean()), pol_ws_edge_move_m=float(mag[E].mean()),
           pol_ws_all_p_away=float(away.mean()), pol_ws_edge_p_away=float(away[E].mean()), states=os.environ.get("STATES", "v1"))
if os.environ.get("DUMP"):   # optional per-state dump for paired CIs (aggregates unchanged)
    np.savez(os.path.join(V2, "results/offline_gate_states_%s.npz" % NAME), into=into, edge=edge, t3cos=t3cos, away=away, mag=mag,
             cluster=np.array(["%s_%d" % (x["src"], x["ep"]) for x in S]))
# expert states (same selection as offline_ws_check)
raw = pickle.load(open(dsc._dict["dataset_path"], "rb"))
so = raw["state_observations"][..., :2].astype(np.float64); gg = raw["state_goals"][:, 0, 1:, :2].astype(np.float64); act = raw["actions"]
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
rng = np.random.RandomState(20261124); N = int(os.environ.get("NWIN", "512"))
for nm, L in (("expert_ws", [ws[k] for k in rng.choice(len(ws), N, replace=False)]), ("expert_cs", [cs[k] for k in rng.choice(len(cs), N, replace=False)])):
    pi, dcos, dl1 = [], [], []
    for b in range(0, len(L), 64):
        ch = L[b:b + 64]; items = [ds[k] for k, _, _, _ in ch]
        C = {kk: torch.stack([torch.as_tensor(x.conditions[kk]) for x in items]).float().to(DEV) for kk in items[0].conditions}
        g = torch.Generator().manual_seed(1000 + b); x0 = torch.randn((K * len(ch), w.horizon, w.transition_dim), generator=g).to(DEV)
        with torch.no_grad():
            tr = w.conditional_sample({kk: v.repeat(K, 1) for kk, v in C.items()}, n_steps=4, noise=x0, solver="euler", verbose=False).trajectories
        a = norm.unnormalize(tr[:, 0, :w.action_dim].cpu().numpy(), "actions").reshape(K, len(ch), -1)
        for r, (_, i, t, j) in enumerate(ch):
            m = 0.125 * np.clip(a[:, r, :2], -1, 1); ee, c = so[i, t, 0], so[i, t, 1 + j]
            pi.append(((np.linalg.norm(m, axis=-1) > 0.015) & ((unit(m) * unit(c - ee)).sum(-1) > 0.5)).mean())
            md = 0.125 * np.clip(act[i, t, :2], -1, 1); dcos.append(float(np.mean((unit(m) * unit(md)).sum(-1)))); dl1.append(float(np.abs(m - md).sum(-1).mean()))
    out[nm + "_p_into"] = float(np.mean(pi)); out[nm + "_demo_cos"] = float(np.mean(dcos)); out[nm + "_demo_l1_m"] = float(np.mean(dl1))
out["device"] = DEV
GJ = os.path.join(V2, "results/offline_gate.json")   # re-read at write time so concurrent runs merge
res_all = json.load(open(GJ)) if os.path.exists(GJ) else {}
res_all[NAME] = out
json.dump(res_all, open(os.path.join(V2, "results/offline_gate.json"), "w"), indent=1)
print(NAME, json.dumps(out), flush=True)
