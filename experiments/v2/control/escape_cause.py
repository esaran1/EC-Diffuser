"""Why is a cube pushed off the table? For each escape (from failure_events_R*.json) and the 3 preceding
cube-moving steps of that cube, test:
  H1 identity confusion: is the push aligned with the direction from the cube to ANOTHER cube's goal?
  H2 collateral: is the EE heading toward another cube's push point (4 cm behind it w.r.t. its goal) while
     sweeping this cube?  (cos of EE motion with direction to the other cube's push point, and that cube's
     distance to its goal, i.e. whether it still needed pushing)
Reference: same statistics for all EE-driven pushes (cube moved >= 1 cm, EE within 6 cm) in successful episodes.
-> results/escape_cause_R*.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
U = os.path.join(V2, "../submission/results/units_v3")
RS = (sys.argv[1] if len(sys.argv) > 1 else "1")
ev = json.load(open(os.path.join(V2, "results/failure_events_R%s.json" % RS.replace(",", ""))))["escape_events"]
unit = lambda v: v / (np.linalg.norm(v) + 1e-9)
cache = {}


def load(R, s):
    if (R, s) not in cache:
        z = np.load(os.path.join(U, "s42_400k_c3_b16_euler4_fp16_probe_R%d_%s.npz" % (R, s)))
        cache[(R, s)] = dict(ent=z["ent_xyz"].astype(np.float64), cp0=z["probe_cube_pos"][:, :, 0].astype(np.float64),
                             ee0=z["probe_ee_pos"][:, :, 0].astype(np.float64), gr=z["goal_rendered"].astype(np.float64),
                             succ=z["success"].astype(bool))
    return cache[(R, s)]


def push_stats(D, e, t, j):
    p0, p1 = D["cp0"][e, t, j, :2], D["ent"][e, t, 1 + j, :2]; m = unit(p1 - p0)
    ee0, ee1 = D["ee0"][e, t, :2], D["ent"][e, t, 0, :2]; em = unit(ee1 - ee0)
    gr = D["gr"][e]; n = gr.shape[0]; others = [k for k in range(n) if k != j]
    own = float(m @ unit(gr[j] - p0))
    oth = max(float(m @ unit(gr[k] - p0)) for k in others)
    col = []
    for k in others:
        ck = D["cp0"][e, t, k, :2]; pp = ck + 0.04 * unit(ck - gr[k])
        col.append((float(em @ unit(pp - ee0)), float(np.linalg.norm(ck - gr[k]))))
    kbest = int(np.argmax([c[0] for c in col]))
    return dict(cos_own_goal=own, cos_best_other_goal=oth, ee_cos_to_other_pushpt=col[kbest][0], other_needs_push=col[kbest][1] > 0.04)


rows = []
for r in ev:
    D = load(r["R"], r["set"]); e, j, t0 = r["ep"], r["cube"], r["t_escape"]
    mvd = [t for t in range(max(0, t0 - 12), t0 + 1)
           if np.linalg.norm(D["ent"][e, t, 1 + j, :2] - D["cp0"][e, t, j, :2]) > 0.005][-4:]
    for t in mvd:
        rows.append(dict(kind="escape_seq", **push_stats(D, e, t, j)))
ref = []
for (R, s), D in list(cache.items()):
    E, T, n = D["cp0"].shape[:3]
    for e in np.where(D["succ"])[0]:
        for t in range(T):
            for j in range(n):
                if np.linalg.norm(D["ent"][e, t, 1 + j, :2] - D["cp0"][e, t, j, :2]) >= 0.01 and \
                        np.linalg.norm(D["cp0"][e, t, j, :2] - D["ee0"][e, t, :2]) < 0.06:
                    ref.append(push_stats(D, e, t, j))
q = lambda v: [round(float(x), 3) for x in np.quantile(v, [.1, .25, .5, .75, .9])]


def summ(L):
    K = {k: np.array([x[k] for x in L]) for k in L[0] if k != "kind"}
    return dict(n=len(L), cos_own_goal=q(K["cos_own_goal"]), cos_best_other_goal=q(K["cos_best_other_goal"]),
                frac_toward_own_goal=float((K["cos_own_goal"] > 0.7).mean()),
                frac_toward_other_goal_not_own=float(((K["cos_best_other_goal"] > 0.9) & (K["cos_own_goal"] < 0.3)).mean()),
                ee_cos_to_other_pushpt=q(K["ee_cos_to_other_pushpt"]),
                frac_collateral=float(((K["ee_cos_to_other_pushpt"] > 0.8) & K["other_needs_push"] & (K["cos_own_goal"] < 0.3)).mean()))


res = dict(Rs=RS, escape_push_sequences=summ(rows), successful_ee_pushes=summ(ref))
json.dump(res, open(os.path.join(V2, "results/escape_cause_R%s.json" % RS.replace(",", "")), "w"), indent=1)
print(json.dumps(res, indent=1))
