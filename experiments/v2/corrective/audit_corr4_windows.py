"""FULL-WINDOW audit of a corrective buffer (gates_corr4.json amendment 1). Usage: audit_corr4_windows.py [NAME=corr4] [--reference]
For EVERY corrective episode (all dup copies): every stored row (obs, action, privileged state) equals the source trace
t0..t1+4 (real executed teacher steps, then the policy's own real continuation), teacher rows are teacher mode,
max_start = n_start-1. For EVERY training window (start s at a teacher step; 4 executed rows s..s+3 + goal row):
  rows_teacher / rows_policy_continuation; whether the window contains a PRODUCTIVE CONTACT row (EE < 6 cm, target moved
  > 3 mm, no other cube within 4.5 cm, goal distance drops > 2 mm), a FROM-BEHIND productive row (detour completed:
  EE off the goal side, cube moving goal-ward away from the hand), only pre-contact detour rows, or only post-push rows.
Segment level: unique segments by source, target edge distance at trigger (near-edge coverage), fraction of executed
teacher rows that are productive contact. Without --reference, exits 1 if any row mismatch or unverified segment."""
import json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from verify_segments import verify  # noqa: E402
OUT = os.path.join(os.path.dirname(HERE), "results/corrective")
TABLE = np.array([0.25, 0.30]); edge = lambda p: float(np.min(TABLE - np.abs(p)))
_u = lambda v: v / max(np.linalg.norm(v), 1e-9)
args = [a for a in sys.argv[1:] if not a.startswith("--")]; REF = "--reference" in sys.argv
NAME = args[0] if args else "corr4"
man = json.load(open(os.path.join(OUT, NAME + "_manifest.json"))); buf = pickle.load(open(man["path"], "rb"))
N = buf["observations"].shape[0] - man["n_corrective_episodes"]; segs = man["segments"]; nseg = len(segs); cache = {}


def trace(src, s):
    if (src, s) not in cache:
        cache[(src, s)] = (np.load(os.path.join(OUT, "%s_%s_teacheron_R1.npz" % (src, s))),
                           json.load(open(os.path.join(OUT, "%s_%s_teacheron_R1.json" % (src, s))))["phases"])
    return cache[(src, s)]


def row_labels(st, g, j, t):
    e, c = st[:, 0], st[:, 1 + j]; others = [k for k in range(3) if k != j]
    r = np.linalg.norm(e[t] - c[t]); mv = c[t + 1] - c[t]
    contact = r < 0.06 and np.linalg.norm(mv) > 0.003 and all(np.linalg.norm(st[t, 1 + k] - c[t]) > 0.045 for k in others)
    prod = contact and (np.linalg.norm(c[t] - g) - np.linalg.norm(c[t + 1] - g)) > 0.002
    behind = prod and float(_u(e[t] - c[t]) @ _u(g - c[t])) < 0 and float(_u(mv) @ _u(g - c[t])) > 0.5 and float(_u(mv) @ _u(c[t] - e[t])) > 0.5
    return contact, prod, behind


mism, unver, W, seg_rows = [], [], [], []
for r in range(man["dup"]):
    for i, sg in enumerate(segs):
        n = N + r * nseg + i; src = sg.get("src", man["tag"]); Z, PH = trace(src, sg["set"])
        e, t0, t1, j = sg["ep"], sg["t0"], sg["t1"], sg["cube"]; ns = sg.get("n_start", t1 - t0)
        P = int(buf["path_lengths"][n]); tend = t0 + P - 1
        st = Z["states"][e].astype(np.float64); g = Z["goal_rendered"][e, j].astype(np.float64)
        ok = (np.allclose(buf["observations"][n, :P].reshape(P, -1), Z["obs"][e, t0:tend + 1].reshape(P, -1))
              and np.allclose(buf["actions"][n, :P - 1], Z["actions"][e, t0:tend])
              and np.allclose(buf["state_observations"][n, :P, :, :2], Z["states"][e, t0:tend + 1])
              and (Z["mode"][e, t0:t1] == 1).all() and int(buf["max_start"][n]) == ns - 1
              and np.allclose(buf["goals"][n, 0].reshape(-1), Z["goal_obs"][e].reshape(-1)))
        if not ok:
            mism.append(dict(seg=i, dup=r))
        if r:
            continue
        v = verify(st, Z["goal_rendered"][e].astype(np.float64), j, t0, t1)
        if not v["verified"]:
            unver.append(i)
        lab = [row_labels(st, g, j, t) for t in range(t0, tend)]
        fp = next((k for k, x in enumerate(lab) if x[1]), None)
        seg_rows.append(dict(src=src, edge0=edge(st[t0, 1 + j]), n_teacher=t1 - t0, n_start=ns,
                             prod_teacher_rows=sum(x[1] for x in lab[:t1 - t0]), behind_teacher_rows=sum(x[2] for x in lab[:t1 - t0]),
                             push_phase_rows=sum("PUSH" in str(PH[p]).upper() for p in Z["phase"][e, t0:t1] if p >= 0)))
        for s in range(ns):
            rows = range(s, min(s + 4, P - 1))
            W.append(dict(src=src, teacher=sum(t0 + k < t1 for k in rows), policy=sum(t0 + k >= t1 for k in rows),
                          prod=any(lab[k][1] for k in rows), behind=any(lab[k][2] for k in rows),
                          pre=fp is None or max(rows) < fp, post=fp is not None and min(rows) > fp and not any(lab[k][1] for k in rows),
                          start_phase=str(PH[Z["phase"][e, t0 + s]]).upper() if Z["phase"][e, t0 + s] >= 0 else "none"))


def summ(Wx, Sx):
    if not Wx:
        return dict(n_windows=0)
    rows = sum(w["teacher"] + w["policy"] for w in Wx); ph = {}
    for w in Wx:
        ph[w["start_phase"]] = ph.get(w["start_phase"], 0) + 1
    ed = np.array([s["edge0"] for s in Sx]); tr = sum(s["n_teacher"] for s in Sx)
    return dict(unique_segments=len(Sx), n_windows=len(Wx),
                rows_teacher_frac=round(sum(w["teacher"] for w in Wx) / rows, 3), rows_policy_continuation_frac=round(sum(w["policy"] for w in Wx) / rows, 3),
                windows_with_productive_contact=round(np.mean([w["prod"] for w in Wx]), 3),
                windows_with_from_behind_productive=round(np.mean([w["behind"] for w in Wx]), 3),
                windows_pre_contact_detour_only=round(np.mean([w["pre"] and not w["prod"] for w in Wx]), 3),
                windows_after_push_no_contact=round(np.mean([w["post"] for w in Wx]), 3),
                window_start_phase={k: round(v / len(Wx), 3) for k, v in sorted(ph.items())},
                teacher_rows_productive_frac=round(sum(s["prod_teacher_rows"] for s in Sx) / tr, 3),
                teacher_rows_from_behind_productive_frac=round(sum(s["behind_teacher_rows"] for s in Sx) / tr, 3),
                teacher_rows_push_phase_frac=round(sum(s["push_phase_rows"] for s in Sx) / tr, 3),
                edge0_quantiles_m=np.round(np.quantile(ed, [.1, .25, .5, .75, .9]), 3).tolist(),
                near_edge_lt5cm_frac=round(float((ed < 0.05).mean()), 3), near_edge_lt3cm_frac=round(float((ed < 0.03).mean()), 3))


res = dict(buffer=NAME, dup=man["dup"], total_teacher_windows=man["teacher_windows"], n_row_mismatch=len(mism), mismatch=mism[:10],
           n_unverified_segments=len(unver), all=summ(W, seg_rows))
for src in sorted({s["src"] for s in seg_rows}):
    res["by_source_" + src] = summ([w for w in W if w["src"] == src], [s for s in seg_rows if s["src"] == src])
json.dump(res, open(os.path.join(os.path.dirname(OUT), "audit_windows_%s.json" % NAME), "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if REF or not (mism or unver) else 1)
