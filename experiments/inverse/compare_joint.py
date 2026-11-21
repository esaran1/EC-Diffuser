"""Joint EC-Diffuser first-action error on the SAME held-out windows as the
inverse-dynamics controls (episode split seed 20261109, val subset seed 1).
Note: the joint model was trained on all episodes (it saw these), the ID models
did not. Normalised L1, same units as inverse_dynamics.py."""
import json, os, sys
import numpy as np
import torch
ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "diffuser")]; os.chdir(ROOT)
from diffuser.utils.serialization import load_config  # noqa: E402
from inverse_dynamics import load_fields, make_index, SetTransformer  # noqa: E402
RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed42"; dev = "cuda"
obs, act, L, goals = load_fields()
perm = np.random.RandomState(20261109).permutation(len(L)); val_p = perm[:max(1, len(L) // 10)]
va = make_index(L, val_p, 1); va = va[np.random.RandomState(1).choice(len(va), min(len(va), 5000), replace=False)]
mc = load_config("data/panda_push/flow", RUN, "model_config.pkl"); dc = load_config("data/panda_push/flow", RUN, "diffusion_config.pkl")
w = dc._class(mc._class(**mc._dict), **dc._dict).to(dev)
w.load_state_dict(torch.load("data/panda_push/flow/%s/state_400000.pt" % RUN, map_location=dev)["ema"]); w.eval()
H, A = w.horizon, w.action_dim
p, t = va[:, 0], va[:, 1]
c0 = torch.from_numpy(obs[p, t]).to(dev); cg = torch.from_numpy(goals[p]).to(dev); y = torch.from_numpy(act[p, t]).to(dev)
res = {}
for nfe in (1, 4):
    errs = []
    for i in range(0, len(va), 500):
        cond = {0: c0[i:i + 500], H - 1: cg[i:i + 500]}
        g = torch.Generator().manual_seed(1000 + i)
        z = torch.randn(len(cond[0]), H, A + obs.shape[-1], generator=g).to(dev)
        with torch.no_grad():
            s = w.conditional_sample(cond, n_steps=nfe, noise=z, verbose=False).trajectories
        errs.append((s[:, 0, :A] - y[i:i + 500]).abs().cpu())
    e = torch.cat(errs); res["joint_nfe%d" % nfe] = dict(val_l1=float(e.mean()), per_dim=[float(v) for v in e.mean(0)])
for v in ("id1", "id3", "bc"):
    res[v] = {"val_l1": json.load(open(os.path.join(HERE, "results/%s.json" % v)))["val_l1_final"]}
res["predict_mean"] = json.load(open(os.path.join(HERE, "results/id1.json")))["val_l1_predict_mean"]
res["note"] = "joint model trained on all episodes incl. these; ID/BC models held these episodes out"
json.dump(res, open(os.path.join(HERE, "results/compare_joint.json"), "w"), indent=1); print(json.dumps(res, indent=1))
