"""Looped EC-Diffuser offline gate: per-loop-exit flow loss on fixed replay windows.

For each checkpoint: 512 seeded replay windows x fixed (x0, t); every loop exit
r = 1..R_infer is decoded through coda+head (as in training) and scored with the
production flow loss (weights x conditioning mask / active count), plus action-only
L1 and the relative change between consecutive exits. R_infer may exceed the
trained loop count (train/test depth mismatch check).
Usage: loop_diag.py PREFIX [PREFIX ...]   (prefix under data/panda_push, final ckpt;
       PREFIX may be 'prefix@epoch')"""
import json, os, sys
import numpy as np
import torch
ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser")]; os.chdir(ROOT)
from diffuser.utils.serialization import load_config  # noqa: E402
RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed42"; dev = "cuda"
DATASET = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"


def load(prefix, epoch):
    mc = load_config("data/panda_push/" + prefix, RUN, "model_config.pkl")
    dc = load_config("data/panda_push/" + prefix, RUN, "diffusion_config.pkl")
    w = dc._class(mc._class(**mc._dict), **dc._dict).to(dev)
    sd = torch.load("data/panda_push/%s/%s/state_%s.pt" % (prefix, RUN, epoch), map_location=dev)
    w.load_state_dict(sd["ema"]); return w.eval(), int(sd.get("step", -1))


dsc = load_config("data/panda_push/flow", RUN, "dataset_config.pkl"); dsc._dict["dataset_path"] = DATASET
ds = dsc(seed=42)
idx = np.random.RandomState(20261109).choice(len(ds), 512, replace=False)
X1 = torch.stack([torch.as_tensor(ds[int(i)].trajectories) for i in idx]).float().to(dev)
C = {k: torch.stack([torch.as_tensor(ds[int(i)].conditions[k]) for i in idx]).float().to(dev)
     for k in ds[int(idx[0])].conditions}
g = torch.Generator().manual_seed(7)
X0 = torch.randn(X1.shape, generator=g).to(dev); TT = torch.rand(X1.shape[0], generator=g).to(dev)
out = {}
for spec in sys.argv[1:]:
    prefix, epoch = (spec.split("@") + ["final"])[:2]
    w, step = load(prefix, epoch); m = w.model
    AD = w.action_dim; x1 = X1.clone(); x0 = X0.clone()
    w._apply_conditioning(x1, C); w._apply_conditioning(x0, C)
    xt = (1 - TT.view(-1, 1, 1)) * x0 + TT.view(-1, 1, 1) * x1; w._apply_conditioning(xt, C)
    tgt = x1 - x0; mask = w._make_conditioning_mask(x1, C)
    wm = w.loss_weight_matrix.to(dev).unsqueeze(0) * mask.float(); den = mask.sum().float()
    trained = getattr(m, "n_loops", 1); res = {"train_step": step, "trained_loops": trained, "by_infer_loops": {}}
    for R in sorted({1, 2, trained, 2 * trained, 6} if hasattr(m, "n_loops") else {1}):
        if hasattr(m, "n_loops"):
            m.n_loops = R; m.collect_loops = True
        with torch.no_grad():
            final = m(xt, C, TT * w.time_scale)
        exits = (list(m._loop_outputs) if hasattr(m, "n_loops") else []) + [final]
        rows = []
        for r, p in enumerate(exits, 1):
            e = (p - tgt).abs()
            rows.append(dict(exit=r, flow_loss=float((e * wm).sum() / den),
                             action_l1=float(e[:, :, :AD][mask[:, :, :AD]].mean()),
                             act0_l1=float(e[:, 0, :AD].mean()),
                             rel_change_from_prev=None if r == 1 else
                             float((p - exits[r - 2]).norm() / exits[r - 2].norm())))
        res["by_infer_loops"][str(R)] = rows
        if hasattr(m, "n_loops"):
            m.n_loops = trained; m.collect_loops = False
    out[spec] = res
    print(spec, json.dumps(res["by_infer_loops"], indent=None)[:1500], flush=True)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results/loop_diag_%s.json" % "_".join(s.replace("/", "").replace("@", "-") for s in sys.argv[1:])), "w"), indent=1)
