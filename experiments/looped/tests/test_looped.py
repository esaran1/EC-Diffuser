"""CPU tests for Looped EC-Diffuser (no GPU)."""
import os, sys
import torch
ROOT = "/home/jren313/EC-Diffuser-1"; sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser")]; os.chdir(ROOT)
from diffuser.utils.serialization import load_config  # noqa: E402
from diffuser.models.pint import AdaLNPINTDenoiser  # noqa: E402
from diffuser.models.looped_pint import LoopedPINTDenoiser, LoopedFlowMatching  # noqa: E402

RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed42"
mc = load_config("data/panda_push/flow", RUN, "model_config.pkl")
dc = load_config("data/panda_push/flow", RUN, "diffusion_config.pkl")
kw = {k: v for k, v in mc._dict.items() if k != "device"}
sd = torch.load("data/panda_push/flow/%s/state_400000.pt" % RUN, map_location="cpu")["ema"]
msd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
torch.manual_seed(0)
H, A = dc._dict["horizon"], dc._dict["action_dim"]; O = dc._dict["observation_dim"]
x = torch.randn(3, H, A + O); t = torch.rand(3) * 1000; cond = {}


def build(cls, **extra):
    m = cls(**kw, **extra).eval(); m.load_state_dict(msd, strict=True); return m


with torch.no_grad():
    base = build(AdaLNPINTDenoiser)
    l1 = build(LoopedPINTDenoiser, n_loops=1, loop_xsa=False)
    for b in (base, l1):
        for blk in b.particle_transformer.blocks:
            blk.attn.use_sdpa = False
    ref = base(x, cond, t)
    assert torch.equal(l1(x, cond, t), ref), "L1 without XSA must equal canonical exactly"

    l2 = build(LoopedPINTDenoiser, n_loops=2, loop_xsa=True)
    for blk in l2.particle_transformer.blocks:
        blk.attn.use_sdpa = False
    man = l2(x, cond, t)
    for blk in l2.particle_transformer.blocks:
        blk.attn.use_sdpa = True
    fast = l2(x, cond, t)
    print("XSA manual vs SDPA max|d| %.2e" % (man - fast).abs().max())
    assert (man - fast).abs().max() < 1e-4
    print("L2 vs canonical max|d| %.3f (loops change the output)" % (man - ref).abs().max())
    assert (man - ref).abs().max() > 1e-3
    l4 = build(LoopedPINTDenoiser, n_loops=4, loop_xsa=True); l4.collect_loops = True
    o4 = l4(x, cond, t)
    assert len(l4._loop_outputs) == 3 and all(p.shape == o4.shape for p in l4._loop_outputs)

# deep supervision: the intermediate-loss formula applied to the FINAL output must
# reproduce the production loss exactly (same weighting/normalisation)
w = LoopedFlowMatching(build(LoopedPINTDenoiser, n_loops=2, loop_xsa=True), **dc._dict)
x1 = torch.randn(4, H, A + O); c = {0: x1[:, 0, A:].clone(), H - 1: x1[:, -1, A:].clone()}
torch.manual_seed(1); x0 = torch.randn_like(x1); tt = torch.rand(4)
with torch.no_grad():
    loss, info, det = w._compute_flow_loss(x1, c, x0=x0, t=tt, return_details=True)
with torch.no_grad():
    pred = w.model(det["xt"], c, det["model_time"])
mask = det["conditioning_mask"]; wm = w.loss_weight_matrix.unsqueeze(0) * mask.to(x1.dtype)
e = (pred - det["target_velocity"]).abs()
if w.loss_type == "l2":
    e = e.square()
re = (e * wm).sum() / mask.sum().to(x1.dtype)
print("production loss %.6f  re-derived %.6f  keys %s" % (loss.item(), re.item(), sorted(det.keys())))
assert torch.allclose(loss, re, rtol=1e-5), "deep-supervision formula differs from production loss"
print("ALL LOOPED TESTS PASSED")

# ---- additional checks (directive §13) ----
torch.manual_seed(3)
models = {n: build(LoopedPINTDenoiser, n_loops=n, loop_xsa=True) for n in (1, 2, 4)}
counts = {n: sum(p.numel() for p in m.parameters()) for n, m in models.items()}
assert len(set(counts.values())) == 1 and counts[1] == sum(p.numel() for p in base.parameters()), counts
print("param count identical for L1/L2/L4/canonical:", counts[1])
# gradient reaches the shared blocks from EVERY exit, and the prelude too
m4 = models[4].train(); m4.collect_loops = True
for p in m4.parameters():
    p.grad = None
out = m4(x, cond, t); exits = list(m4._loop_outputs) + [out]
for r, ex in enumerate(exits, 1):
    m4.zero_grad(); ex.square().mean().backward(retain_graph=True)
    gs = m4.particle_transformer.blocks[4].attn.query.weight.grad.norm().item()
    gp = m4.particle_transformer.blocks[0].attn.query.weight.grad.norm().item()
    assert gs > 0 and gp > 0 and all(torch.isfinite(q.grad).all() for q in m4.parameters() if q.grad is not None), r
    print("exit %d: grad norm shared-block %.3e prelude %.3e" % (r, gs, gp))
m4.collect_loops = False; m4.eval()
with torch.no_grad():
    a1, a2 = m4(x, cond, t), m4(x, cond, t)
assert torch.equal(a1, a2) and torch.isfinite(a1).all() and a1.abs().max() < 1e3, "eval determinism / finiteness"
# sampling with the production 4-step Euler sampler: conditioning held, L1 == canonical trajectory
wb = dc._class(base, **dc._dict).eval(); wl = LoopedFlowMatching(l1, **dc._dict).eval()
wl4 = LoopedFlowMatching(models[4].eval(), **dc._dict)
cs = {0: torch.randn(2, O), H - 1: torch.randn(2, O)}; z = torch.randn(2, H, A + O)
with torch.no_grad():
    sb = wb.conditional_sample(cs, n_steps=4, noise=z, verbose=False).trajectories
    sl = wl.conditional_sample(cs, n_steps=4, noise=z, verbose=False).trajectories
    s4 = wl4.conditional_sample(cs, n_steps=4, noise=z, verbose=False).trajectories
assert torch.equal(sb, sl), "L1 sampled trajectory must equal canonical"
for traj in (sl, s4):
    assert torch.equal(traj[:, 0, A:], cs[0]) and torch.equal(traj[:, H - 1, A:], cs[H - 1]), "goal/current conditioning"
    assert torch.isfinite(traj).all()
# no target leakage: the denoiser sees only (x_t, t); clean x1 enters the loss, never the forward
print("sampling: L1 == canonical (4-step Euler), conditioning preserved for L1 and L4")
print("ALL EXTENDED LOOPED TESTS PASSED")
