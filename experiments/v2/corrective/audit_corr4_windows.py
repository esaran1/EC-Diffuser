"""Per-segment audit of the corr4 buffer (gates_corr4.json): for EVERY corrective episode in corr4.pkl, the stored
actions/states equal the source trace's executed teacher steps, all executed rows 0..n_teacher-1 are teacher mode,
max_start = n_teacher-1 (windows start only at teacher steps), and the segment passes verify_segments (detour ->
productive from-behind contact, safe). Also reports composition (round-2 vs corr3) and phase mix of the windows."""
import json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from verify_segments import verify  # noqa: E402
OUT = os.path.join(os.path.dirname(HERE), "results/corrective")
NAME = sys.argv[1] if len(sys.argv) > 1 else "corr4"; man = json.load(open(os.path.join(OUT, NAME + "_manifest.json"))); buf = pickle.load(open(man["path"], "rb"))
N = buf["observations"].shape[0] - man["n_corrective_episodes"]; nseg = len(man["segments"]); cache = {}; ph = {}; bad = []
for r in range(man["dup"]):
    for i, s in enumerate(man["segments"]):
        n = N + r * nseg + i; key = (s["src"], s["set"])
        if key not in cache:
            cache[key] = (np.load(os.path.join(OUT, "%s_%s_teacheron_R1.npz" % key)), json.load(open(os.path.join(OUT, "%s_%s_teacheron_R1.json" % key)))["phases"])
        Z, PH = cache[key]; e, t0, t1, j = s["ep"], s["t0"], s["t1"], s["cube"]; nt = t1 - t0
        ok = (np.allclose(buf["actions"][n, :nt], Z["actions"][e, t0:t1]) and (Z["mode"][e, t0:t1] == 1).all()
              and int(buf["max_start"][n]) == nt - 1 and np.allclose(buf["state_observations"][n, :nt + 1, :, :2], Z["states"][e, t0:t1 + 1]))
        v = verify(Z["states"][e].astype(np.float64), Z["goal_rendered"][e].astype(np.float64), j, t0, t1)
        if not (ok and v["verified"]):
            bad.append(dict(i=i, r=r, ok=bool(ok), verified=v["verified"]))
        if r == 0:
            for p in Z["phase"][e, t0:t1]:
                if p >= 0:
                    ph[PH[p]] = ph.get(PH[p], 0) + 1
src = {}
for s in man["segments"]:
    src[s["src"]] = src.get(s["src"], 0) + (s["t1"] - s["t0"])
tot = sum(ph.values())
print(json.dumps(dict(segments=nseg, dup=man["dup"], bad=bad[:10], n_bad=len(bad), windows_by_source=src,
                      phase_mix={k: round(v / tot, 3) for k, v in ph.items()}), indent=1))
sys.exit(1 if bad else 0)
