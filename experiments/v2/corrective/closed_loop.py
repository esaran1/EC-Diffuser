"""Closed-loop paired comparison of two checkpoints on the corrected evaluator (saved unit traces only).
Usage: closed_loop.py CKPT_A CKPT_B OUTNAME [ne=3] [Rs=1,2]  -> results/<OUTNAME>.json
Reports paired success (McNemar + bootstrap 90% CI), off-table cube/episode rates, failure categories of rescued
(B fail -> A success) and new (B success -> A fail) episodes, mean final distance, latency."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
os.environ.setdefault("SUB_UNITS", os.path.join(V2, "../submission/results/units_v3"))
sys.path[:0] = [V2, os.path.join(V2, "../submission")]
import analyze as A  # noqa: E402
from failure_modes import categorize  # noqa: E402
U = os.environ["SUB_UNITS"]; SETS = ("E0", "E1s", "E2s", "E3s", "E4s")


def load(ck, ne, Rs):
    Z = [np.load(os.path.join(U, "{}_c{}_b16_euler4_fp16_R{}_{}.npz".format(ck, ne, R, s))) for s in SETS for R in Rs]
    J = [json.load(open(os.path.join(U, "{}_c{}_b16_euler4_fp16_R{}_{}.json".format(ck, ne, R, s)))) for s in SETS for R in Rs]
    assert all(j["status"] == "VALID" for j in J)
    cat = np.concatenate([categorize(z) for z in Z]); fx = np.concatenate([z["final_xy"] for z in Z])
    off = (np.abs(fx[..., 0]) > 0.25) | (np.abs(fx[..., 1]) > 0.30)
    return dict(s=np.concatenate([z["success"] for z in Z]).astype(bool), cat=cat, off=off, fd=np.concatenate([z["final_d"] for z in Z]),
                lat=float(np.mean([j["lat_ms_mean"] for j in J])), lat50=float(np.median([j["lat_ms_p50"] for j in J])))


def main(a, b, name, ne=3, Rs=("1", "2")):
    X, Y = load(a, ne, Rs), load(b, ne, Rs)
    resc, new = ~Y["s"] & X["s"], Y["s"] & ~X["s"]
    cats = ("reached_then_lost", "near_miss", "stalled", "slow_progress")
    cc = lambda m, c: {k: int((c[m] == k).sum()) for k in cats}
    res = dict(A=a, B=b, num_entity=ne, R=list(Rs), sets=list(SETS), success=A.pair(X["s"], Y["s"]),
               offtable_episode=[float(X["off"].any(1).mean()), float(Y["off"].any(1).mean())],
               offtable_cube=[float(X["off"].mean()), float(Y["off"].mean())],
               offtable_episode_paired=A.pair(X["off"].any(1), Y["off"].any(1)),   # paired McNemar/bootstrap on off-table EPISODE indicator (A-B; negative = fewer escapes)
               offtable_paired_disc=[int((X["off"].any(1) & ~Y["off"].any(1)).sum()), int((~X["off"].any(1) & Y["off"].any(1)).sum())],
               fail_categories=dict(A=cc(~X["s"], X["cat"]), B=cc(~Y["s"], Y["cat"])),
               rescued=int(resc.sum()), rescued_B_category=cc(resc, Y["cat"]), rescued_B_offtable=int(Y["off"][resc].any(1).sum()),
               new_failures=int(new.sum()), new_A_category=cc(new, X["cat"]), new_A_offtable=int(X["off"][new].any(1).sum()),
               final_d_mean_m=[float(X["fd"].mean()), float(Y["fd"].mean())],
               lat_ms_mean=[X["lat"], Y["lat"]], lat_ms_p50=[X["lat50"], Y["lat50"]])
    json.dump(res, open(os.path.join(V2, "results", name + ".json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 3, tuple(a[4].split(",")) if len(a) > 4 else ("1", "2"))
