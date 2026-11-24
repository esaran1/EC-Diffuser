"""QKNorm warm-start checkpoint for a canonical training seed (CPU only).
Calibrates the per-layer/head logit scale g_h = mean(|q||k|)/sqrt(d) on 256 fixed replay windows
(same windows/draws as attn_diag.py), so QKNorm logits g*cos match the canonical logit magnitude.
Usage: python make_qknorm_init.py SEED [OUT]   (default OUT data/panda_push/attn_init/qknorm_s{SEED}_400k.pt)"""
import math, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
ROOT = "/home/jren313/EC-Diffuser-1"
sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser")]; os.chdir(ROOT)
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
from diffuser.utils.serialization import load_config  # noqa: E402
from diffuser.models.rope_pint import RoPEPINTDenoiser  # noqa: E402
SEED = int(sys.argv[1]); RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed%d" % SEED
CK = "data/panda_push/flow/%s/state_400000.pt" % RUN
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/panda_push/attn_init/qknorm_s%d_400k.pt" % SEED
DATASET = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"
N = 256
mc = load_config("data/panda_push/flow", RUN, "model_config.pkl"); dc = load_config("data/panda_push/flow", RUN, "diffusion_config.pkl")
dsc = load_config("data/panda_push/flow", RUN, "dataset_config.pkl"); dsc._dict["dataset_path"] = DATASET
ds = dsc(seed=42)                                           # same windows for every training seed
idx = np.random.RandomState(20261109).choice(len(ds), N, replace=False)
X1 = torch.stack([torch.as_tensor(ds[int(i)].trajectories) for i in idx]).float()
C = {k: torch.stack([torch.as_tensor(ds[int(i)].conditions[k]) for i in idx]).float() for k in ds[int(idx[0])].conditions}
g = torch.Generator().manual_seed(7); X0 = torch.randn(X1.shape, generator=g); TT = torch.rand(X1.shape[0], generator=g)

sd = torch.load(CK, map_location="cpu")
m = RoPEPINTDenoiser(**mc._dict); w = dc._class(m, **dc._dict)
miss, unexp = w.load_state_dict(sd["ema"], strict=False); assert not unexp and not miss, (miss, unexp)
w.eval(); x1, x0 = X1.clone(), X0.clone(); w._apply_conditioning(x1, C); w._apply_conditioning(x0, C)
xt = (1 - TT.view(-1, 1, 1)) * x0 + TT.view(-1, 1, 1) * x1; w._apply_conditioning(xt, C)
calib = {}


def make_hook(li):
    def hook(mod, inp, out):
        x = inp[0]; B_, Nn, T_, Cc = x.shape; H = mod.n_head; hd = Cc // H
        q = mod.query(x).view(B_, Nn * T_, H, hd).transpose(1, 2); k = mod.key(x).view(B_, Nn * T_, H, hd).transpose(1, 2)
        calib.setdefault(li, []).append((q.norm(dim=-1).mean(-1, keepdim=True) * k.norm(dim=-1).mean(-1, keepdim=True)).mean((0, 2)).squeeze(-1))
    return hook


hooks = [blk.attn.register_forward_hook(make_hook(li)) for li, blk in enumerate(m.particle_transformer.blocks)]
with torch.no_grad():
    for i in range(0, N, 64):
        w.model(xt[i:i + 64], C, TT[i:i + 64] * w.time_scale)
for h in hooks:
    h.remove()
hd = m.head_dim
for key in ("model", "ema"):
    d = dict(sd[key])
    for li, v in calib.items():
        d["model.particle_transformer.blocks.%d.attn.qk_log_g" % li] = (torch.stack(v).mean(0) / math.sqrt(hd)).log().float()
    sd[key] = d
os.makedirs(os.path.dirname(OUT), exist_ok=True); torch.save(sd, OUT)
print("wrote", OUT, "g layer0", [round(float(x), 2) for x in (torch.stack(calib[0]).mean(0) / math.sqrt(hd))])
