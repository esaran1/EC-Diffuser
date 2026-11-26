"""Wall-clock GPU occupancy of THIS project, from lease acquire/release log lines (separate from GPU-hour accounting in
spend.py, which only counts lease-held time). Idle gaps >= MIN_GAP minutes are listed with the stage before/after;
causes are annotated from results/idle_incidents.json (hand-recorded). Usage: idle_report.py [SINCE_ISO] [MIN_GAP=30]"""
import glob, json, os, re, sys
from datetime import datetime
HERE = os.path.dirname(os.path.abspath(__file__))
since = sys.argv[1] if len(sys.argv) > 1 else "2026-11-25T00:00:00"; mg = float(sys.argv[2]) if len(sys.argv) > 2 else 30
pat = re.compile(r"^\[(\S+)\] \[gpu_lease\] lease (acquired|released) \(stage ([^,)]+)")
ev = set()
for f in glob.glob(os.path.join(HERE, "logs/*")):
    for line in open(f, errors="ignore"):
        m = pat.match(line)
        if m and m.group(1) >= since:
            ev.add((m.group(1), m.group(2), m.group(3)))
ev = sorted(ev); held, gaps, last_rel, cur = 0.0, [], None, None
for t, kind, stage in ev:
    ts = datetime.fromisoformat(t)
    if kind == "acquired":
        if last_rel is not None:
            g = (ts - last_rel[0]).total_seconds() / 60
            if g >= mg:
                gaps.append(dict(start=last_rel[0].isoformat(), end=t, minutes=round(g, 1), after=last_rel[1], before=stage))
        cur = (ts, stage)
    elif cur:
        held += (ts - cur[0]).total_seconds() / 3600; last_rel = (ts, stage); cur = None
inc = json.load(open(os.path.join(HERE, "results/idle_incidents.json"))) if os.path.exists(os.path.join(HERE, "results/idle_incidents.json")) else []
for g in gaps:
    g["cause"] = next((i["cause"] for i in inc if i["start"] <= g["end"] and i["end"] >= g["start"]), "lease waiting on foreign GPU use / queue gap (unannotated)")
span = (datetime.fromisoformat(ev[-1][0]) - datetime.fromisoformat(ev[0][0])).total_seconds() / 3600 if ev else 0
out = dict(since=since, wall_span_h=round(span, 2), lease_held_wall_h=round(held, 2), idle_wall_h=round(span - held, 2),
           note="wall-clock only; GPU-hour budget accounting is spend.py (cumulative, monotone)", gaps_ge_min=gaps)
json.dump(out, open(os.path.join(HERE, "results/idle_report.json"), "w"), indent=1); print(json.dumps(out, indent=1))
