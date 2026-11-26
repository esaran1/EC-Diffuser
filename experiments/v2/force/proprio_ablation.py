"""Ablation of proprio_probe.py (MLP arms only): which part carries the information?
  vel_only  : achieved EE displacement at t-1, t-2 (pure motion history; also derivable from two DLP frames)
  cmd_only  : commanded displacement at t-1, t-2 (action history)
  cmd_vel   : both (=> includes the tracking residual = force-like contact resistance)
  resid_only: residual only (achieved - 0.87 * commanded)  -> results/proprio_ablation.json"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import proprio_probe as P  # noqa: E402
cols = dict(vel_only=[2, 3, 8, 9], cmd_only=[0, 1, 6, 7], cmd_vel=list(range(12)), resid_only=[4, 5, 10, 11])
_, _, Ftr, Ytr = P.load(P.TRAIN); _, _, Fte, Yte = P.load(P.TEST)
sub = np.random.RandomState(0).permutation(len(Ytr))[:60000]; pos = Ytr[sub, :3].mean(0); pw = np.clip((1 - pos) / np.maximum(pos, 1e-4), 1, 30).astype(np.float32)
res = {}
for nm, c in cols.items():
    m = np.zeros(12, np.float32); m[c] = 1
    torch.manual_seed(0); r = P.report(P.fit(P.FMLP(), (Ftr[sub] * 0, Ftr[sub] * 0, Ftr[sub] * m), Ytr[sub], (Fte * 0, Fte * 0, Fte * m), 8, pw, lr=1e-3), Yte)
    res[nm] = r; print(nm, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(P.V2, "results/proprio_ablation.json"), "w"), indent=1)
