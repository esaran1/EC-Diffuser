"""Nonlinear check of diag_conditioning_<tag>.json: 2-layer MLP probes (torch, CPU) on the saved row-0 action-token states,
5 folds split by episode; targets relative yaw / goal yaw / current yaw (cos, sin) and relative xy. -> results/diag_conditioning_mlp_<tag>.json"""
import json, os, sys
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); sys.path.insert(0, PT)
from fullpose_metric import wrap_angle
torch.set_num_threads(16); tag = sys.argv[1]
F = np.load(os.path.join(HERE, f"conditioning_feats_{tag}.npz")); ep = F["ep"]; cur = F["pose"][:, 2]; gy = F["gpose"][:, 2]; rel = wrap_angle(gy - cur)
T = dict(rel_yaw=np.stack([np.cos(rel), np.sin(rel)], 1), goal_yaw=np.stack([np.cos(gy), np.sin(gy)], 1), cur_yaw=np.stack([np.cos(cur), np.sin(cur)], 1),
         rel_xy=(F["gpose"][:, :2] - F["pose"][:, :2]) * 5)
def fit_pred(Xtr, Ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    torch.manual_seed(0); m = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, Ytr.shape[1]))
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3); X, Y = torch.tensor(Xtr), torch.tensor(Ytr, dtype=torch.float32)
    for e in range(40):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            j = perm[i:i + 256]; l = ((m(X[j]) - Y[j]) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():
        return m(torch.tensor(Xte)).numpy()
R = {}
ug = np.unique(ep); rs = np.random.RandomState(0); rs.shuffle(ug); folds = np.array_split(ug, 5)
for key in [k for k in F.files if k.startswith("call")]:
    X = F[key]; row = {}
    for tn, Y in T.items():
        P = np.zeros_like(Y)
        for f in folds:
            te = np.isin(ep, f); P[te] = fit_pred(X[~te], Y[~te], X[te])
        if "yaw" in tn:
            e = np.abs(wrap_angle(np.arctan2(P[:, 1], P[:, 0]) - np.arctan2(Y[:, 1], Y[:, 0])))
            row[tn] = dict(median_rad=round(float(np.median(e)), 4), frac_lt_0p3=round(float((e < 0.3).mean()), 4))
            if tn == "rel_yaw":
                b = np.abs(rel) > 0.4; row[tn]["sign_acc_abs_rel_gt_0p4"] = round(float((np.sign(np.arctan2(P[:, 1], P[:, 0]))[b] == np.sign(rel[b])).mean()), 4)
        else:
            row[tn] = dict(r2=round(float(1 - ((P - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()), 4), median_err_cm=round(float(20 * np.median(np.linalg.norm(P - Y, axis=1))), 3))
    R[key] = row; print(key, json.dumps(row), flush=True)
json.dump(R, open(os.path.join(PT, "results", f"diag_conditioning_mlp_{tag}.json"), "w"), indent=1)
