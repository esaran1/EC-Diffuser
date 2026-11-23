"""Offline attention diagnostics on the canonical s42 checkpoint (CPU, no GPU).
 1. attention statistics per layer: logit scale |q||k|/sqrt(d), logit range, entropy (vs log L),
    max-probability saturation, q/k norm spread across tokens (what QKNorm would remove);
 2. QKNorm calibration: per layer/head g_h = mean(|q||k|)/sqrt(d) -> writes a warm-start checkpoint
    data/panda_push/attn_init/qknorm_s42_400k.pt (canonical weights + qk_log_g);
 3. warm-start perturbation: production flow loss / action L1 on 256 fixed replay windows for the
    canonical weights loaded into each variant WITHOUT training.
Output: experiments/v2/results/attn_diag.json"""
import json, math, os, sys
import numpy as np
import torch
import torch.nn.functional as F
ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser")]; os.chdir(ROOT)
torch.set_num_threads(int(os.environ.get("THREADS", "16")))
from diffuser.utils.serialization import load_config  # noqa: E402
from diffuser.models.rope_pint import RoPEPINTDenoiser  # noqa: E402
RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed42"; CK = "data/panda_push/flow/%s/state_400000.pt" % RUN
DATASET = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"
N = int(os.environ.get("NWIN", "256"))

mc = load_config("data/panda_push/flow", RUN, "model_config.pkl"); dc = load_config("data/panda_push/flow", RUN, "diffusion_config.pkl")
sd = torch.load(CK, map_location="cpu")["ema"]
dsc = load_config("data/panda_push/flow", RUN, "dataset_config.pkl"); dsc._dict["dataset_path"] = DATASET
ds = dsc(seed=42)
idx = np.random.RandomState(20261109).choice(len(ds), N, replace=False)
X1 = torch.stack([torch.as_tensor(ds[int(i)].trajectories) for i in idx]).float()
C = {k: torch.stack([torch.as_tensor(ds[int(i)].conditions[k]) for i in idx]).float() for k in ds[int(idx[0])].conditions}
g = torch.Generator().manual_seed(7)
X0 = torch.randn(X1.shape, generator=g); TT = torch.rand(X1.shape[0], generator=g)


def build(**kw):
    m = RoPEPINTDenoiser(**mc._dict, **kw)
    w = dc._class(m, **dc._dict)
    miss, unexp = w.load_state_dict(sd, strict=False)
    assert not unexp and all(k.split("model.", 1)[1] in m.warm_start_new_params for k in miss), (miss, unexp)
    return w.eval()


def batch_xt(w):
    x1 = X1.clone(); x0 = X0.clone(); w._apply_conditioning(x1, C); w._apply_conditioning(x0, C)
    xt = (1 - TT.view(-1, 1, 1)) * x0 + TT.view(-1, 1, 1) * x1; w._apply_conditioning(xt, C)
    return x1, x0, xt


def flow_eval(w):
    x1, x0, xt = batch_xt(w); tgt = x1 - x0; mask = w._make_conditioning_mask(x1, C)
    wm = w.loss_weight_matrix.unsqueeze(0) * mask.float(); den = mask.sum().float(); A = w.action_dim
    out = []
    with torch.no_grad():
        for i in range(0, N, 64):
            out.append(w.model(xt[i:i + 64], C, TT[i:i + 64] * w.time_scale))
    p = torch.cat(out); e = (p - tgt).abs()
    return dict(flow_loss=float((e * wm).sum() / den), action_l1=float(e[:, :, :A][mask[:, :, :A]].mean()),
                act0_l1=float(e[:, 0, :A].mean())), p


# ---- 1+2: attention statistics and QKNorm calibration (canonical weights) ----
w = build(); m = w.model; stats = []; calib = {}
hooks = []


def make_hook(li):
    def hook(mod, inp, out):
        x = inp[0]; B_, Nn, T_, Cc = x.shape; H = mod.n_head; hd = Cc // H
        q = mod.query(x).view(B_, Nn * T_, H, hd).transpose(1, 2); k = mod.key(x).view(B_, Nn * T_, H, hd).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hd); p = att.softmax(-1)
        ent = -(p * p.clamp_min(1e-12).log()).sum(-1)                     # [B,H,L]
        qn, kn = q.norm(dim=-1), k.norm(dim=-1)
        s = stats[li] if li < len(stats) else None
        rec = dict(layer=li, logit_scale=float((qn.mean(-1) * kn.mean(-1)).mean() / math.sqrt(hd)),
                   logit_absmax_p99=float(att.abs().flatten(2).quantile(0.99, dim=-1).mean()),
                   logit_std=float(att.std(-1).mean()),
                   entropy_over_logL=float(ent.mean() / math.log(Nn * T_)),
                   maxprob_mean=float(p.amax(-1).mean()), frac_rows_maxprob_gt_0p5=float((p.amax(-1) > 0.5).float().mean()),
                   q_norm_cv=float((qn.std(-1) / qn.mean(-1)).mean()), k_norm_cv=float((kn.std(-1) / kn.mean(-1)).mean()))
        calib.setdefault(li, []).append((qn.mean(-1, keepdim=True) * kn.mean(-1, keepdim=True)).mean((0, 2)).squeeze(-1) / 1.0)
        if s is None:
            stats.append([rec])
        else:
            s.append(rec)
    return hook


for li, blk in enumerate(m.particle_transformer.blocks):
    hooks.append(blk.attn.register_forward_hook(make_hook(li)))
base, _ = flow_eval(w)
for h in hooks:
    h.remove()
layer_stats = []
for li, recs in enumerate(stats):
    layer_stats.append({k: (float(np.mean([r[k] for r in recs])) if k != "layer" else li) for k in recs[0]})
# QKNorm calibration: logits(QKNorm) = g * cos; canonical logits = |q||k|cos/sqrt(d) -> g_h = mean |q||k| / sqrt(d)
hd = m.head_dim
g_init = {li: torch.stack(v).mean(0) / math.sqrt(hd) for li, v in calib.items()}
wq = build(qk_norm=True)
qsd = dict(torch.load(CK, map_location="cpu"))
for key in ("model", "ema"):
    d = dict(qsd[key])
    for li, gv in g_init.items():
        d["model.particle_transformer.blocks.%d.attn.qk_log_g" % li] = gv.log().float()
    qsd[key] = d
os.makedirs("data/panda_push/attn_init", exist_ok=True)
torch.save(qsd, "data/panda_push/attn_init/qknorm_s42_400k.pt")
for li, gv in g_init.items():
    wq.model.particle_transformer.blocks[li].attn.qk_log_g.data = gv.log().float()

# ---- 3: warm-start perturbation ----
pert = {"canonical": base}
_, p0 = flow_eval(w)
for name, wv in (("rope_temporal", build(rope_mode="temporal")), ("rope2d_axial", build(rope_mode="spatial_axial")),
                 ("rope2d_mixed", build(rope_mode="spatial_mixed")), ("qknorm_calibrated", wq)):
    r, p = flow_eval(wv); r["rel_output_change_vs_canonical"] = float((p - p0).norm() / p0.norm()); pert[name] = r
    print(name, r, flush=True)
res = dict(n_windows=N, attention_layer_stats=layer_stats,
           qknorm_g_init={str(li): [round(float(v), 3) for v in gv] for li, gv in g_init.items()},
           warm_start_perturbation=pert)
json.dump(res, open(os.path.join(os.path.dirname(HERE), "results/attn_diag.json"), "w"), indent=1)
print(json.dumps(dict(layer_stats=layer_stats), indent=0)[:3000])
