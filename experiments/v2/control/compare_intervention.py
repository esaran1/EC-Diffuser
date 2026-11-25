"""Paired comparison of an evaluation-time intervention vs the canonical baseline units (same checkpoint,
scenarios, rendered goals, baseline noise realization). Reports success + paired CI (analyze.pair), the
transition matrix, escapes (a cube ends off the table top), near misses (fail, final <= 6 cm), and
completion step of successful episodes (first step with all cubes within 4 cm).
Usage: python compare_intervention.py CKPTS HEAD [NE] [Rs]   e.g.  s42_400k med8 3 1,2
-> results/intervention_<HEAD>_<CKPTS>_c<NE>.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
os.environ.setdefault("SUB_UNITS", "results/units_v3")
sys.path.insert(0, os.path.join(V2, "../submission"))
import analyze as A  # noqa: E402
U = os.path.join(V2, "../submission/results/units_v3")
CKS, HD = sys.argv[1].split(","), sys.argv[2]
NE = sys.argv[3] if len(sys.argv) > 3 else "3"; RS = (sys.argv[4] if len(sys.argv) > 4 else "1,2").split(",")
SETS = list(A.SETS)


def load(ck, h, R, s):
    tag = "" if h == "joint" else "_" + h
    p = os.path.join(U, "%s_c%s_b16_euler4_fp16%s_R%s_%s" % (ck, NE, tag, R, s))
    if not os.path.exists(p + ".json") or json.load(open(p + ".json"))["status"] != "VALID":
        return None
    return np.load(p + ".npz")


def per(z):
    fx = z["final_xy"]; off = ((np.abs(fx[..., 0]) > 0.25) | (np.abs(fx[..., 1]) > 0.30)).any(-1)
    s = z["success"].astype(bool); d = z["d"].astype(np.float32)
    comp = np.array([int(np.argmax(r <= 0.04)) if (r <= 0.04).any() else -1 for r in d])
    return s, off, (~s) & (z["final_d"] <= 0.06), comp


res = dict(ckpts=CKS, head=HD, num_entity=int(NE), Rs=RS, per_ckpt={})
allb, allt, rows = [], [], []
for ck in CKS:
    b, t, eb, et, nb, nt, cb, ct = ([] for _ in range(8))
    for R in RS:
        for s in SETS:
            zb, zt = load(ck, "joint", R, s), load(ck, HD, R, s)
            if zb is None or zt is None:
                continue
            for x, (S, O, N, C) in ((0, per(zb)), (1, per(zt))):
                (b if x == 0 else t).append(S); (eb if x == 0 else et).append(O); (nb if x == 0 else nt).append(N); (cb if x == 0 else ct).append(C)
    if not b:
        continue
    B, T = np.concatenate(b), np.concatenate(t); EB, ET = np.concatenate(eb), np.concatenate(et)
    CB, CT = np.concatenate(cb), np.concatenate(ct)
    both = B & T
    res["per_ckpt"][ck] = dict(
        n=int(len(B)), units=len(b), paired=A.pair(T, B),
        transitions=dict(both_succ=int(both.sum()), base_succ_treat_fail=int((B & ~T).sum()),
                         base_fail_treat_succ=int((~B & T).sum()), both_fail=int((~B & ~T).sum())),
        escape_rate=dict(base=float(EB.mean()), treat=float(ET.mean())),
        rescued_base_failures_that_were_escapes=int((~B & T & EB).sum()),
        harmed_treat_failures_that_are_escapes=int((B & ~T & ET).sum()),
        near_miss=dict(base=int(np.concatenate(nb).sum()), treat=int(np.concatenate(nt).sum())),
        completion_step_median_both_succ=dict(base=float(np.median(CB[both])), treat=float(np.median(CT[both]))),
        completion_step_p90_both_succ=dict(base=float(np.percentile(CB[both], 90)), treat=float(np.percentile(CT[both], 90))))
    allb.append(B); allt.append(T)
if len(allb) > 1:
    res["pooled"] = A.pair(np.concatenate(allt), np.concatenate(allb))
out = os.path.join(V2, "results/intervention_%s_%s_c%s.json" % (HD, "+".join(CKS), NE))
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
