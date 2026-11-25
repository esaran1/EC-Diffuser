"""Force-information diagnostic WITHOUT simulator changes (CPU, existing on-policy traces).
Realistic proprioceptive contact signal: commanded vs achieved EE displacement over the previous two control steps
(c = clip(EE + 0.125*clip(a_xy)) - EE, achieved = EE_t - EE_{t-1}, residual = achieved - 0.87 c; 12 dims). A real arm
measures both (joint encoders + its own command). CAUSAL: features use steps t-1, t-2 only (known before action t).
Question: does it predict dangerous contact better than / in addition to the DLP observation at t?
Arms: DLP (obs+goal particles, transformer as repr_probe), PROPRIO (MLP), DLP+PROPRIO (proprio as a separate typed token).
Train: scenario sets V0-V3 (teacher on/off traces); test: HELD-OUT sets V4, V5, W0, W1. Labels (ground-truth xy, probe only):
  contact_prev : some cube moved > 3 mm during step t-1 (contact happened)
  outward_next : during step t (policy/teacher action) an unsolved cube's edge distance drops by > 5 mm
  harm_next    : during step t an unsolved cube (>4 cm from goal) moves > 1 cm farther from its goal
  disp_next    : max cube displacement during step t (regression, R^2)  -> results/proprio_probe.json"""
import glob, json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get("THREADS", "12"))); torch.manual_seed(0)
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(V2, "results/corrective")
sys.path.insert(0, os.path.join(V2, "corrective")); import repr_probe as RP  # noqa: E402
TABLE, REACH = np.array([0.25, 0.30]), np.array([0.2675, 0.3175])
TRAIN, TEST = ("V0", "V1", "V2", "V3"), ("V4", "V5", "W0", "W1")
BIN = ("contact_prev", "outward_next", "harm_next")


def load(sets):
    O, G, F, Y = [], [], [], []
    for f in sorted(glob.glob(os.path.join(OUT, "*_R1.npz"))):
        s = os.path.basename(f).split("_")[1]
        if s not in sets:
            continue
        Z = np.load(f); st = Z["states"].astype(np.float64); gr = Z["goal_rendered"].astype(np.float64); a = Z["actions"].astype(np.float64)
        n = st.shape[0]; ee, cu = st[:, :, 0], st[:, :, 1:]
        com = np.clip(ee[:, :-1] + 0.125 * np.clip(a[..., :2], -1, 1), -REACH, REACH) - ee[:, :-1]      # [n,100,2]
        ach = ee[:, 1:] - ee[:, :-1]; res = ach - 0.87 * com
        f1 = np.concatenate([com, ach, res], -1) * 10                                                    # step t-1 -> index t-1
        feat = np.zeros((n, 100, 12)); feat[:, 1:, :6] = f1[:, :99]; feat[:, 2:, 6:] = f1[:, :98]
        mv = np.linalg.norm(cu[:, 1:] - cu[:, :-1], axis=-1)                                                  # [n,100,3] move during step t
        dg = np.linalg.norm(cu - gr[:, None], axis=-1); edge = np.min(TABLE - np.abs(cu), -1); uns = dg[:, :-1] > 0.04
        y = dict(contact_prev=np.concatenate([np.zeros((n, 1)), (mv[:, :99] > 0.003).any(-1)], 1),
                 outward_next=((edge[:, :-1] - edge[:, 1:] > 0.005) & uns).any(-1),
                 harm_next=((dg[:, 1:] - dg[:, :-1] > 0.01) & uns).any(-1), disp_next=mv.max(-1) * 20)
        t = np.arange(100) >= 2                                                                          # need both lags
        O.append(Z["obs"][:, :100][:, t].reshape(-1, 48, 10)); G.append(np.repeat(Z["goal_obs"], t.sum(), 0)); F.append(feat[:, t].reshape(-1, 12))
        Y.append({k: v[:, t].reshape(-1).astype(np.float32) for k, v in y.items()})
    return (np.concatenate(O).astype(np.float32), np.concatenate(G).astype(np.float32), np.concatenate(F).astype(np.float32),
            np.stack([np.concatenate([y[k] for y in Y]) for k in BIN + ("disp_next",)], 1).astype(np.float32))


class DLPProbe(RP.Probe):
    def __init__(self, use_f, d=128):
        super().__init__(d); self.use_f = use_f; self.typ = nn.Embedding(3, d); self.finp = nn.Linear(12, d)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 4))

    def forward(self, o, g, f):
        x = self.inp(torch.cat([o, g], 1)); t = [torch.zeros(o.shape[1], dtype=torch.long), torch.ones(g.shape[1], dtype=torch.long)]
        if self.use_f:
            x = torch.cat([x, self.finp(f)[:, None]], 1); t.append(torch.full((1,), 2, dtype=torch.long))
        h = self.enc(x + self.typ(torch.cat(t))[None]); return self.head(torch.cat([h.mean(1), h.max(1).values], -1))


class FMLP(nn.Module):
    def __init__(self):
        super().__init__(); self.f = nn.Sequential(nn.Linear(12, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 4))

    def forward(self, o, g, f):
        return self.f(f)


def fit(model, X, Y, Xte, epochs, pw, lr=3e-4, bs=256):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4); n = len(Y)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((n + bs - 1) // bs)); pw = torch.as_tensor(pw)
    for ep in range(epochs):
        perm = np.random.RandomState(ep).permutation(n)
        for b in range(0, n, bs):
            i = perm[b:b + bs]; out = model(*[torch.as_tensor(x[i]) for x in X]); y = torch.as_tensor(Y[i])
            loss = nn.functional.binary_cross_entropy_with_logits(out[:, :3], y[:, :3], pos_weight=pw) + ((out[:, 3] - y[:, 3]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        print(type(model).__name__, "epoch", ep, flush=True)
    with torch.no_grad():
        return np.concatenate([model(*[torch.as_tensor(x[b:b + 1024]) for x in Xte]).numpy() for b in range(0, len(Xte[0]), 1024)])


def report(P, Y):
    r = {k: dict(prevalence=float(Y[:, i].mean()), auroc=RP.auroc(Y[:, i], P[:, i]), ap=RP.ap(Y[:, i], P[:, i])) for i, k in enumerate(BIN)}
    r["disp_next"] = dict(r2=float(1 - ((Y[:, 3] - P[:, 3]) ** 2).sum() / ((Y[:, 3] - Y[:, 3].mean()) ** 2).sum())); return r


if __name__ == "__main__":
    t0 = time.time(); Otr, Gtr, Ftr, Ytr = load(TRAIN); Ote, Gte, Fte, Yte = load(TEST)
    sub = np.random.RandomState(0).permutation(len(Ytr))[: int(os.environ.get("NTRAIN", "60000"))]
    pos = Ytr[sub, :3].mean(0); pw = np.clip((1 - pos) / np.maximum(pos, 1e-4), 1, 30).astype(np.float32)
    print("train", len(sub), "test", len(Yte), "pos", pos, flush=True); E = int(os.environ.get("EPOCHS", "8"))
    Xtr, Xte = (Otr[sub], Gtr[sub], Ftr[sub]), (Ote, Gte, Fte)
    res = dict(train_sets=TRAIN, test_sets=TEST, n_train=int(len(sub)), n_test=int(len(Yte)), epochs=E,
               proprio_only=report(fit(FMLP(), Xtr, Ytr[sub], Xte, E, pw, lr=1e-3), Yte),
               dlp_only=report(fit(DLPProbe(False), Xtr, Ytr[sub], Xte, E, pw), Yte),
               dlp_plus_proprio=report(fit(DLPProbe(True), Xtr, Ytr[sub], Xte, E, pw), Yte), wall_s=time.time() - t0)
    json.dump(res, open(os.path.join(V2, "results/proprio_probe.json"), "w"), indent=1); print(json.dumps(res, indent=1))
