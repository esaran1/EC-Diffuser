"""Offline flow loss / action L1 (CPU) of trained arms vs the matched control on the attn_diag windows
(256 fixed replay windows, fixed x0/t draws). Used only to judge recovery from the warm-start
perturbation (undertraining check), never for model selection.
Usage: python flow_compare.py name=prefix [...]   -> merges into results/attn_flow.json"""
import json, os, sys
import numpy as np, torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser")]; os.chdir(ROOT)
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
from diffuser.utils.serialization import load_config  # noqa: E402
RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed%s" % os.environ.get("TRAIN_SEED", "42")
DATASET = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"
N = 256
dsc = load_config("data/panda_push/flow", RUN, "dataset_config.pkl"); dsc._dict["dataset_path"] = DATASET
ds = dsc(seed=42)
idx = np.random.RandomState(20261109).choice(len(ds), N, replace=False)
X1 = torch.stack([torch.as_tensor(ds[int(i)].trajectories) for i in idx]).float()
C = {k: torch.stack([torch.as_tensor(ds[int(i)].conditions[k]) for i in idx]).float() for k in ds[int(idx[0])].conditions}
g = torch.Generator().manual_seed(7); X0 = torch.randn(X1.shape, generator=g); TT = torch.rand(X1.shape[0], generator=g)


def evaluate(prefix, ck="state_final.pt"):
    base = "data/panda_push/" + prefix
    mc = load_config(base, RUN, "model_config.pkl"); dc = load_config(base, RUN, "diffusion_config.pkl")
    w = dc._class(mc._class(**mc._dict), **dc._dict); sd = torch.load(os.path.join(base, RUN, ck), map_location="cpu")["ema"]
    miss, unexp = w.load_state_dict(sd, strict=False); assert not unexp and not [k for k in miss if "loss_weight" not in k], (miss, unexp)
    w.eval(); x1, x0 = X1.clone(), X0.clone(); w._apply_conditioning(x1, C); w._apply_conditioning(x0, C)
    xt = (1 - TT.view(-1, 1, 1)) * x0 + TT.view(-1, 1, 1) * x1; w._apply_conditioning(xt, C)
    tgt = x1 - x0; mask = w._make_conditioning_mask(x1, C); wm = w.loss_weight_matrix.unsqueeze(0) * mask.float(); A = w.action_dim
    with torch.no_grad():
        p = torch.cat([w.model(xt[i:i + 64], C, TT[i:i + 64] * w.time_scale) for i in range(0, N, 64)])
    e = (p - tgt).abs()
    return dict(flow_loss=float((e * wm).sum() / mask.sum()), action_l1=float(e[:, :, :A][mask[:, :, :A]].mean()),
                act0_l1=float(e[:, 0, :A].mean()))


out_p = os.path.join(os.path.dirname(HERE), "results/attn_flow.json")
res = json.load(open(out_p)) if os.path.exists(out_p) else {}
for a in sys.argv[1:]:
    name, prefix = a.split("="); res[name] = evaluate(prefix); print(name, res[name], flush=True)
json.dump(res, open(out_p, "w"), indent=1)
