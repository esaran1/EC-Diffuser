"""Dedicated inverse-dynamics control (Tal: re-check the state-first result).

Question: does the DLP state representation contain enough information to
predict the executed action from current + future states?

Same data and normalisation as EC-Diffuser (GoalDataset fields, normalised
DLP particles / SafeLimits actions). Split by EPISODE (seeded). Small particle-
set transformer (no diffusion), L1 loss in normalised action units, i.e. the
same units as the earlier offline act@0 metric (joint EC-Diffuser NFE4 0.0125,
UWM sequential with ORACLE future states 0.151).

Variants:  id1  (s_t, s_t+1)        -> a_t
           id3  (s_t, ..., s_t+3)   -> a_t   (the window the oracle phase had)
           bc   (s_t, goal)         -> a_t   (no future; reference)
Usage: inverse_dynamics.py VARIANT [--steps N] [--device cpu|cuda]
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from torch import nn

ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser")]


def load_fields():
    from diffuser.utils.serialization import load_config
    dsc = load_config(os.path.join(ROOT, "data/panda_push/flow"), "3C_dlp_adalnpint_randcolor_H5_T4_seed42",
                      "dataset_config.pkl")
    cwd = os.getcwd(); os.chdir(ROOT)
    try:
        ds = dsc(seed=42)
    finally:
        os.chdir(cwd)
    f = ds.fields
    goals = np.stack([f.normed_goals[p, f.path_lengths[p] - 1] if p in ds.successful_episode_idxes
                      else f.normed_observations[p, f.path_lengths[p] - 1] for p in range(len(f.path_lengths))])
    return (np.asarray(f.normed_observations, np.float32), np.asarray(f.normed_actions, np.float32),
            np.asarray(f.path_lengths), goals.astype(np.float32))


class SetTransformer(nn.Module):
    def __init__(self, feat, n_slots, n_part, d=128, layers=4, heads=4, adim=3):
        super().__init__()
        self.feat, self.n_part = feat, n_part
        self.inp = nn.Linear(feat, d)
        self.slot = nn.Parameter(torch.zeros(n_slots, 1, d)); self.view = nn.Parameter(torch.zeros(1, 2, 1, d))
        self.query = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.slot, std=0.02); nn.init.normal_(self.view, std=0.02); nn.init.normal_(self.query, std=0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, adim))

    def forward(self, x):                       # x: [B, slots, O] normalised observations
        B, S, O = x.shape
        p = x.view(B, S, 2, self.n_part // 2, self.feat)
        h = self.inp(p) + self.slot[None, :, None] + self.view[:, None]   # [B,S,2,P/2,d]
        h = torch.cat([self.query.expand(B, -1, -1), h.reshape(B, -1, h.shape[-1])], 1)
        return self.out(self.enc(h)[:, 0])


def make_index(L, paths, need_future):
    idx = [(p, t) for p in paths for t in range(int(L[p]) - need_future)]
    return np.asarray(idx)


def batch(obs, act, goals, idx, variant):
    p, t = idx[:, 0], idx[:, 1]
    if variant == "id1":
        x = np.stack([obs[p, t], obs[p, t + 1]], 1)
    elif variant == "id3":
        x = np.stack([obs[p, t + k] for k in range(4)], 1)
    else:
        x = np.stack([obs[p, t], goals[p]], 1)
    return torch.from_numpy(x), torch.from_numpy(act[p, t])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("variant", choices=["id1", "id3", "bc"])
    ap.add_argument("--steps", type=int, default=15000); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(0); dev = a.device
    obs, act, L, goals = load_fields()
    O = obs.shape[-1]; n_part = 48; feat = O // n_part; assert feat * n_part == O, (O, feat)
    rng = np.random.RandomState(20261109); perm = rng.permutation(len(L)); nv = max(1, len(L) // 10)
    val_p, tr_p = perm[:nv], perm[nv:]
    fut = {"id1": 1, "id3": 3, "bc": 1}[a.variant]
    tr, va = make_index(L, tr_p, fut), make_index(L, val_p, fut)
    va = va[np.random.RandomState(1).choice(len(va), min(len(va), 5000), replace=False)]
    slots = {"id1": 2, "id3": 4, "bc": 2}[a.variant]
    m = SetTransformer(feat, slots, n_part).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=a.steps, pct_start=0.05)
    xv, yv = batch(obs, act, goals, va, a.variant)
    log, t0 = [], time.time()

    def evaluate():
        m.eval(); errs = []
        with torch.no_grad():
            for i in range(0, len(xv), 2048):
                errs.append((m(xv[i:i + 2048].to(dev)) - yv[i:i + 2048].to(dev)).abs().cpu())
        m.train(); e = torch.cat(errs)
        return float(e.mean()), [float(v) for v in e.mean(0)]
    for step in range(1, a.steps + 1):
        bi = tr[np.random.randint(0, len(tr), a.bs)]
        x, y = batch(obs, act, goals, bi, a.variant)
        loss = (m(x.to(dev)) - y.to(dev)).abs().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        if step % 1000 == 0 or step == a.steps:
            v, vd = evaluate()
            log.append(dict(step=step, train_l1=float(loss), val_l1=v, val_l1_per_dim=vd, sec=time.time() - t0))
            print(log[-1], flush=True)
    mean_pred = float((yv - torch.from_numpy(act[tr[:, 0], tr[:, 1]]).mean(0)).abs().mean())
    res = dict(variant=a.variant, steps=a.steps, n_train_windows=int(len(tr)), n_val_windows=int(len(va)),
               n_train_paths=int(len(tr_p)), n_val_paths=int(len(val_p)), obs_dim=int(O), params=sum(p.numel() for p in m.parameters()),
               val_l1_final=log[-1]["val_l1"], val_l1_best=min(r["val_l1"] for r in log), val_l1_predict_mean=mean_pred,
               reference=dict(ecdiffuser_joint_nfe4_act0=0.0125, uwm_sequential_oracle_A4_act0=0.151,
                              note="reference numbers are on 64 replay (training) windows, normalised L1"),
               log=log)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results/%s.json" % a.variant), "w"), indent=1)
    torch.save(m.state_dict(), os.path.join(HERE, "results/%s.pt" % a.variant))
    print("FINAL", a.variant, "val L1 %.4f (predict-mean %.4f)" % (res["val_l1_final"], mean_pred))


if __name__ == "__main__":
    main()
