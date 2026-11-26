"""corr4 buffer (pre-registered in gates_corr4.json): physically verified segments only, quantity matched to corr3.
  round-2 segments (on-policy corrections of the corr3 student, tag R2TAG, sets R2SETS), collection order, up to 50%
  of corr3's 5112 teacher windows; remainder filled with corr3's VERIFIED segments (tr3 T00-T31) in collection order;
  dup = 2 (as corr3). Same windowing/goal semantics/normaliser as corr3 (build_buffer_short.write).
Usage: build_buffer_corr4.py R2TAG R2SETS NAME"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build_buffer_short as B  # noqa: E402
from verify_segments import verify  # noqa: E402
TOTAL, DUP = 5112, 2


def take(keep, budget):
    out, acc = [], 0
    for k in keep:
        if acc + k["n_teacher"] > budget:
            break
        out.append(k); acc += k["n_teacher"]
    return out, acc


def main(r2tag, r2sets, name):
    M = json.load(open(os.path.join(B.OUT, "corr3_manifest.json")))
    k2, s2 = B.select(r2tag, r2sets, verify); k3, s3 = B.select(M["tag"], M["sets"], verify)
    a, w2 = take(k2, TOTAL // 2); b, w3 = take(k3, TOTAL - w2)
    stats = dict(round2=s2, corr3_verified=s3, round2_windows=w2, corr3_windows=w3, total_windows=w2 + w3,
                 total_target=TOTAL, round2_available_windows=int(sum(k["n_teacher"] for k in k2)),
                 corr3_verified_available_windows=int(sum(k["n_teacher"] for k in k3)), shortfall=TOTAL - (w2 + w3))
    print(json.dumps(stats, indent=1))
    if stats["shortfall"] > 0.02 * TOTAL:
        print("SHORTFALL > 2%% of matched windows -> collect the pre-registered extra sets"); sys.exit(4)
    B.write(a + b, stats, name, dict(tag="%s+%s" % (r2tag, M["tag"]), sets=r2sets + M["sets"], prereg="gates_corr4.json"), dup=DUP)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","), sys.argv[3])
