"""Offline hover-state test for the hover-targeted student (gates_hov.json, offline gate OG1 + reported metrics).
Held-out states: corr3 teacher-OFF rollouts on the fresh feasibility sets H00-H03 (tag hvo; never trained on, not
D0-D7). For every hover-trigger event (collector log), every step t in [t0, t0+17) of the observed span at which the
target cube is still unsolved (> 4 cm) and the EE is within 10 cm of it. Reference actions are computed fresh from
privileged state (scoring only): the SELECTED teacher (first action of a fresh controller at that state; declined ->
excluded from cos, counted) and teacher v3. Per state: 4 keyed NFE4 samples -> m = 0.125*clip(a_xy).
Metrics: cos to selected teacher (OG1), cos to v3, P(into) on goal-side states (|m| > 1.5 cm, cos(m, c-e) > 0.5),
P(next EE on goal side within 6 cm), move magnitude.
Usage: [DEVICE=cpu] [OH_TAG=hvo OH_SETS=H00,.. OH_OUT=results/offline_hov.json] offline_hov.py PREFIX:EPOCH NAME TEACHER(gen|v3|v3m) (merged)"""
import importlib.util, json, os, sys
DEV = os.environ.get("DEVICE", "cpu")
if DEV == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser"), HERE]; os.chdir(ROOT); torch.set_num_threads(int(os.environ.get("THREADS", "16")))
from diffuser.utils.serialization import load_config  # noqa: E402
from teacher_v3 import TeacherV3  # noqa: E402
RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed42"; OUT = os.path.join(V2, "results/corrective"); K = 4
TAG = os.environ.get("OH_TAG", "hvo"); SETS = os.environ.get("OH_SETS", "H00,H01,H02,H03").split(",")   # held-out teacher-off states
RES = os.environ.get("OH_OUT", "results/offline_hov.json")
CTRL = os.path.join(V2, "agentic/runs/gen1/round_1/controller.py")
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def gen_cls():
    sp = importlib.util.spec_from_file_location("gen_controller", CTRL); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m.Controller


def states(teacher):
    S, Gc = [], gen_cls() if teacher == "gen" else None
    for s in SETS:
        J = json.load(open(os.path.join(OUT, "%s_%s_teacheroff_R1.json" % (TAG, s)))); Zf = np.load(os.path.join(OUT, "%s_%s_teacheroff_R1.npz" % (TAG, s)))
        Z = {k: Zf[k] for k in ("obs", "goal_obs", "states", "goal_rendered")}
        for sg in J["segments"]:
            e, j, t0 = sg["set_ep"], sg["cube"], sg["t0"]; st = Z["states"][e].astype(np.float64); gr = Z["goal_rendered"][e].astype(np.float64)
            for t in range(t0, min(t0 + 17, 100)):
                ee, cubes, c = st[t, 0], st[t, 1:], st[t, 1 + j]
                if np.linalg.norm(c - gr[j]) <= 0.04 or np.linalg.norm(ee - c) >= 0.10:
                    continue
                tv, _ = TeacherV3(j).act(ee, cubes, gr)
                if teacher == "gen":
                    ts, _ = Gc(j).act(ee, cubes, gr)
                elif teacher == "v3m":
                    import teacher_v3m
                    ts, _ = teacher_v3m.TeacherV3(j).act(ee, cubes, gr)
                else:
                    ts = tv
                rel = ee - c
                S.append(dict(obs=Z["obs"][e, t].reshape(-1).astype(np.float32), goal=Z["goal_obs"][e].reshape(-1).astype(np.float32), ee=ee, cube=c, goal_xy=gr[j],
                              tsel=None if ts is None else 0.125 * np.clip(np.asarray(ts[:2], np.float64), -1, 1),
                              tv3=None if tv is None else 0.125 * np.clip(np.asarray(tv[:2], np.float64), -1, 1),
                              gside=float(unit(rel) @ unit(gr[j] - c)) > 0.3 and np.linalg.norm(rel) < 0.06, first=(t == t0)))
    return S


def main(spec, name, teacher):
    pre, ep = spec.split(":"); base = "data/panda_push/" + pre
    mc = load_config(base, RUN, "model_config.pkl"); dc = load_config(base, RUN, "diffusion_config.pkl")
    w = dc._class(mc._class(**mc._dict), **dc._dict)
    miss, unexp = w.load_state_dict(torch.load(os.path.join(base, RUN, "state_%s.pt" % ep), map_location="cpu")["ema"], strict=False)
    assert not unexp and not [k for k in miss if "loss_weight" not in k]; w.eval(); w.to(DEV)
    dsc = load_config("data/panda_push/flow", RUN, "dataset_config.pkl"); dsc._dict["dataset_path"] = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"
    norm = dsc(seed=42).normalizer
    S = states(teacher); cs, cv, into, gnext, mag, into_all, tbase = [], [], [], [], [], [], []
    for b in range(0, len(S), 64):
        ch = S[b:b + 64]; obs = np.stack([x["obs"] for x in ch]); goal = np.stack([x["goal"] for x in ch])
        C = {0: torch.as_tensor(norm.normalize(obs, "observations")).float().to(DEV), w.horizon - 1: torch.as_tensor(norm.normalize(goal, "observations")).float().to(DEV)}
        g = torch.Generator().manual_seed(6464 + b); x0 = torch.randn((K * len(ch), w.horizon, w.transition_dim), generator=g).to(DEV)
        with torch.no_grad():
            tr = w.conditional_sample({k: v.repeat(K, 1) for k, v in C.items()}, n_steps=4, noise=x0, solver="euler", verbose=False).trajectories
        a = norm.unnormalize(tr[:, 0, :w.action_dim].cpu().numpy(), "actions").reshape(K, len(ch), -1)
        for r, x in enumerate(ch):
            m = 0.125 * np.clip(a[:, r, :2], -1, 1)
            cs.append(float(np.mean((unit(m) * unit(x["tsel"])).sum(-1))) if x["tsel"] is not None and np.linalg.norm(x["tsel"]) > 1e-4 else np.nan)
            cv.append(float(np.mean((unit(m) * unit(x["tv3"])).sum(-1))) if x["tv3"] is not None and np.linalg.norm(x["tv3"]) > 1e-4 else np.nan)
            into.append(float(((np.linalg.norm(m, axis=-1) > 0.015) & ((unit(m) * unit(x["cube"] - x["ee"])).sum(-1) > 0.5)).mean()) if x["gside"] else np.nan)
            pi = (np.linalg.norm(m, axis=-1) > 0.015) & ((unit(m) * unit(x["cube"] - x["ee"])).sum(-1) > 0.5)
            into_all.append(float(pi.mean())); tbase.append(float((pi & (m[:, 0] < 0)).mean()))
            nxt = x["ee"] + m; side = (unit(nxt - x["cube"]) * unit(x["goal_xy"] - x["cube"])[None]).sum(-1)
            gnext.append(float(((side > 0.3) & (np.linalg.norm(nxt - x["cube"], axis=-1) < 0.06)).mean())); mag.append(float(np.linalg.norm(m, axis=-1).mean()))
    cs, cv, into = map(np.array, (cs, cv, into)); first = np.array([x["first"] for x in S])
    out = dict(model=spec, teacher=teacher, n_states=len(S), n_trigger_states=int(first.sum()), n_teacher_declined=int(np.isnan(cs).sum()),
               cos_selected_teacher_mean=float(np.nanmean(cs)), cos_selected_teacher_trigger_states=float(np.nanmean(cs[first])),
               cos_v3_mean=float(np.nanmean(cv)), n_goalside=int((~np.isnan(into)).sum()), p_into_goalside=float(np.nanmean(into)),
               p_goal_side_close_next=float(np.mean(gnext)), move_m=float(np.mean(mag)), p_into_all=float(np.mean(into_all)),
               p_push_toward_base=float(np.mean(tbase)), p_push_toward_base_trigger_states=float(np.mean(np.array(tbase)[first])), states_tag=TAG, device=DEV)
    P = os.path.join(V2, RES); R = json.load(open(P)) if os.path.exists(P) else {}
    R[name] = out; json.dump(R, open(P, "w"), indent=1); print(name, json.dumps(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
