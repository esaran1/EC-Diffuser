"""corr4 buffer (pre-registered in gates_corr4.json): physically verified segments only, quantity matched to corr3.
  round-2 segments (on-policy corrections of the corr3 student, tag R2TAG, sets R2SETS), collection order, up to 50%
  of corr3's 5112 teacher windows; remainder filled with corr3's VERIFIED segments (tr3 T00-T31) in collection order;
  dup = 2 (as corr3); total EXACTLY 5112 teacher windows (amendment 1: last fill segment's start positions trimmed). Same windowing/goal semantics/normaliser as corr3 (build_buffer_short.write).
Usage: [PREREG=gates_x.json] build_buffer_corr4.py R2TAG R2SETS NAME   (also builds the hover arm: gates_hov.json)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build_buffer_short as B  # noqa: E402
from verify_segments import verify  # noqa: E402
TOTAL, DUP = 5112, 2


def take(keep, budget, exact=False):
    """segments in collection order up to budget windows; exact=True trims the start positions (max_start) of the
    next segment so the total equals the budget exactly (its full executed rows are kept)"""
    out, acc = [], 0
    for k in keep:
        if acc + k["n_teacher"] > budget:
            if exact and budget - acc > 0:
                out.append(dict(k, n_start=budget - acc)); acc = budget
            break
        out.append(k); acc += k["n_teacher"]
    return out, acc


def main(r2tag, r2sets, name):
    M = json.load(open(os.path.join(B.OUT, "corr3_manifest.json")))
    vnew = verify
    if os.environ.get("NEW_VERIFY") == "prev":   # gates_prev.json: new half must also leave the target recoverable
        from prevention_stage import verify_prev as vnew
    k2, s2 = B.select(r2tag, r2sets, vnew); k3, s3 = B.select(M["tag"], M["sets"], verify)
    a, w2 = take(k2, TOTAL // 2); b, w3 = take(k3, TOTAL - w2, exact=True)
    stats = dict(round2=s2, corr3_verified=s3, round2_windows=w2, corr3_windows=w3, total_windows=w2 + w3,
                 total_target=TOTAL, round2_available_windows=int(sum(k["n_teacher"] for k in k2)),
                 corr3_verified_available_windows=int(sum(k["n_teacher"] for k in k3)), shortfall=TOTAL - (w2 + w3))
    print(json.dumps(stats, indent=1))
    if stats["shortfall"] != 0:      # amendment 1: matching must be EXACT
        print("SHORTFALL %d windows -> collect the pre-registered extra sets" % stats["shortfall"]); sys.exit(4)
    B.write(a + b, stats, name, dict(tag="%s+%s" % (r2tag, M["tag"]), sets=r2sets + M["sets"], prereg=os.environ.get("PREREG", "gates_corr4.json")), dup=DUP)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","), sys.argv[3])
