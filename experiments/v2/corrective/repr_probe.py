"""Stage-4 diagnostic (CPU): is the dangerous contact geometry LEARNABLY available from the deployed observation
(48 DLP particles x 10 = [xy, scale, depth, 4 visual features, transparency]) + goal DLP?
Small permutation-invariant transformer probe over the 96 particle tokens (+ obs/goal type embedding), trained on
policy-visited states of scenario sets V0-V3 and tested on HELD-OUT scenario sets V4,V5 (different scenarios).
Labels from ground-truth simulator xy (probe targets only):
  ws        : some unsolved cube (> 4 cm from goal) has the EE within 6 cm on its goal side (cos > 0.3)
  danger    : ws with that cube < 10 cm from the table edge (the corrective trigger)
  near_*    : for the cube nearest the EE -- unsolved flag, EE-cube vector (2), cube->goal vector (2), edge distance,
              contact-side cosine cos(EE - c, g - c)
Reports AUROC / AP (binary) and R^2 (regression), vs a constant baseline, plus a ground-truth-input MLP upper bound
for the danger flag. -> results/repr_probe.json"""
import glob, json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get("THREADS", "12"))); torch.manual_seed(0)
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(V2, "results/corrective")
TABLE = np.array([0.25, 0.30])
TRAIN, TEST = ("V0", "V1", "V2", "V3"), ("V4", "V5")


def labels(st, gr):
    ee, cu = st[:, 0], st[:, 1:]                                   # [N,2], [N,3,2]
    rel = ee[:, None] - cu; r = np.linalg.norm(rel, axis=-1); gd = gr - cu; dg = np.linalg.norm(gd, axis=-1)
    cos = (rel * gd).sum(-1) / np.maximum(r * dg, 1e-9); edge = np.min(TABLE - np.abs(cu), -1)
    wsj = (dg > 0.04) & (r < 0.06) & (cos > 0.3)
    k = np.argmin(r, 1); I = np.arange(len(k))
    return dict(ws=wsj.any(1).astype(np.float32), danger=(wsj & (edge < 0.10)).any(1).astype(np.float32),
                near_unsolved=(dg[I, k] > 0.04).astype(np.float32), near_rel=rel[I, k], near_goalvec=gd[I, k],
                near_edge=edge[I, k], near_cos=cos[I, k])


def load(sets):
    X, Y, G = [], [], []
    for f in sorted(glob.glob(os.path.join(OUT, "*_R1.npz"))):
        s = os.path.basename(f).split("_")[1]
        if s not in sets:
            continue
        Z = np.load(f); st = Z["states"][:, :100].astype(np.float64); gr = Z["goal_rendered"].astype(np.float64)
        n, T = st.shape[:2]
        X.append(Z["obs"][:, :100].reshape(n * T, 48, 10)); G.append(np.repeat(Z["goal_obs"], T, 0))
        Y.append(dict(labels(st.reshape(n * T, 4, 2), np.repeat(gr, T, 0)), gt=np.concatenate([st.reshape(n * T, 8), np.repeat(gr.reshape(n, 6), T, 0)], 1)))
    return np.concatenate(X).astype(np.float32), np.concatenate(G).astype(np.float32), {k: np.concatenate([y[k] for y in Y]) for k in Y[0]}


class Probe(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.inp = nn.Linear(10, d); self.typ = nn.Embedding(2, d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, batch_first=True, norm_first=True), 3)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 3 + 6))

    def forward(self, o, g):
        x = torch.cat([o, g], 1); t = torch.cat([torch.zeros(o.shape[1], dtype=torch.long), torch.ones(g.shape[1], dtype=torch.long)])
        h = self.enc(self.inp(x) + self.typ(t)[None]); return self.head(torch.cat([h.mean(1), h.max(1).values], -1))


BIN = ("ws", "danger", "near_unsolved")


def targets(Y):
    return np.concatenate([np.stack([Y[k] for k in BIN], 1), Y["near_rel"] * 20, Y["near_goalvec"] * 5, Y["near_edge"][:, None] * 10,
                           Y["near_cos"][:, None]], 1).astype(np.float32)


def auroc(y, s):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def ap(y, s):
    o = np.argsort(-s); y = y[o]; tp = np.cumsum(y); return float((tp / np.arange(1, len(y) + 1))[y == 1].mean()) if y.sum() else float("nan")


def fit(model, Xtr, Ttr, Xte, epochs, lr=3e-4, bs=256, pos_w=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4); n = len(Ttr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((n + bs - 1) // bs))
    pw = torch.as_tensor(pos_w)
    for ep in range(epochs):
        perm = np.random.RandomState(ep).permutation(n); tot = 0
        for b in range(0, n, bs):
            i = perm[b:b + bs]; out = model(*[torch.as_tensor(x[i]) for x in Xtr]); y = torch.as_tensor(Ttr[i])
            loss = nn.functional.binary_cross_entropy_with_logits(out[:, :3], y[:, :3], pos_weight=pw) + ((out[:, 3:] - y[:, 3:]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(i)
        print("epoch", ep, "loss %.4f" % (tot / n), flush=True)
    with torch.no_grad():
        return np.concatenate([model(*[torch.as_tensor(x[b:b + 1024]) for x in Xte]).numpy() for b in range(0, len(Xte[0]), 1024)])


class GT(nn.Module):
    def __init__(self):
        super().__init__(); self.f = nn.Sequential(nn.Linear(14, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 9))

    def forward(self, x):
        return self.f(x * 4)


def report(P, Tte):
    res = {}
    for i, k in enumerate(BIN):
        y = Tte[:, i]; res[k] = dict(prevalence=float(y.mean()), auroc=auroc(y, P[:, i]), ap=ap(y, P[:, i]), ap_constant_baseline=float(y.mean()))
    for k, sl in (("near_rel", slice(3, 5)), ("near_goalvec", slice(5, 7)), ("near_edge", slice(7, 8)), ("near_cos", slice(8, 9))):
        y, p = Tte[:, sl], P[:, sl]; res[k] = dict(r2=float(1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()))
    return res


if __name__ == "__main__":
    t0 = time.time(); Otr, Gtr, Ytr = load(TRAIN); Ote, Gte, Yte = load(TEST)
    Ttr, Tte = targets(Ytr), targets(Yte)
    sub = np.random.RandomState(0).permutation(len(Ttr))[: int(os.environ.get("NTRAIN", "60000"))]
    pos = Ttr[sub, :3].mean(0); pw = np.clip((1 - pos) / np.maximum(pos, 1e-4), 1, 30).astype(np.float32)
    print("train", len(sub), "test", len(Tte), "pos rates", pos, flush=True)
    E = int(os.environ.get("EPOCHS", "8"))
    P = fit(Probe(), (Otr[sub], Gtr[sub]), Ttr[sub], (Ote, Gte), E, pos_w=pw)
    Pg = fit(GT(), (Ytr["gt"][sub].astype(np.float32),), Ttr[sub], (Yte["gt"].astype(np.float32),), E, lr=1e-3, pos_w=pw)
    res = dict(train_sets=TRAIN, test_sets=TEST, n_train=int(len(sub)), n_test=int(len(Tte)), epochs=E,
               dlp_probe=report(P, Tte), gt_state_mlp_upper_bound=report(Pg, Tte),
               danger_test_subset=dict(n=int(Tte[:, 1].sum())), wall_s=time.time() - t0)
    json.dump(res, open(os.path.join(V2, "results/repr_probe.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
