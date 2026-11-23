"""CPU correctness tests for the attention variants (RoPE temporal / 2D axial / 2D mixed, QKNorm).
Run: python experiments/v2/attn/test_attn.py"""
import copy, math, os, sys
import torch
ROOT = "/home/jren313/EC-Diffuser-1"
sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser")]
from diffuser.models.pint import AdaLNPINTDenoiser  # noqa: E402
from diffuser.models.rope_pint import RoPEPINTDenoiser  # noqa: E402
from diffuser.models.transformer_modules import apply_rotary  # noqa: E402
from diffuser.models.flow_matching import ConditionalFlowMatching  # noqa: E402

torch.manual_seed(0)
KW = dict(features_dim=10, action_dim=3, hidden_dim=64, projection_dim=64, n_head=4, n_layer=3, dropout=0.0,
          block_size=5, positional_bias=False, max_particles=None, multiview=True)
B, T, NP, A, F = 3, 5, 8, 3, 10          # 8 particles = 4 per view
D = A + NP * F


def model(**kw):
    torch.manual_seed(1)
    m = RoPEPINTDenoiser(**KW, **kw).eval()
    return m


def canon():
    torch.manual_seed(1)
    return AdaLNPINTDenoiser(**KW).eval()


def randomize_adaln(m):
    """AdaLN gates are zero-initialised (block = identity); give them weights so attention matters."""
    g = torch.Generator().manual_seed(5)
    for n, p in m.named_parameters():
        if any(s in n for s in ("gamma_", "beta_", "scale_")):
            p.data = 0.05 * torch.randn(p.shape, generator=g)
    return m


def inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, D, generator=g), torch.rand(B, generator=g) * 1000


def test_none_equals_canonical():
    c, m = randomize_adaln(canon()), randomize_adaln(model())
    m.load_state_dict(c.state_dict(), strict=True)
    x, t = inputs()
    with torch.no_grad():
        assert torch.equal(c(x, None, t), m(x, None, t)), "rope_mode=none must be bit-exact with canonical"


def test_rotary_relative_property():
    q, k = torch.randn(1, 1, 2, 8), torch.randn(1, 1, 2, 8)
    a1 = torch.tensor([[[[0.3, 1.1, -0.4, 2.0], [0.9, 0.2, 0.5, -1.0]]]])
    d = torch.tensor([0.7, -0.2, 1.3, 0.4])
    s1 = (apply_rotary(q, a1)[..., 0, :] * apply_rotary(k, a1)[..., 1, :]).sum()
    s2 = (apply_rotary(q, a1 + d)[..., 0, :] * apply_rotary(k, a1 + d)[..., 1, :]).sum()
    assert abs(float(s1 - s2)) < 1e-5, "logit must depend only on angle differences"
    assert torch.allclose(apply_rotary(q, torch.zeros(1, 1, 2, 4)), q), "zero angle = identity"
    assert torch.allclose(apply_rotary(q, a1).norm(dim=-1), q.norm(dim=-1), atol=1e-6), "rotation preserves norm"


def test_temporal_angles():
    m = model(rope_mode="temporal"); x, _ = inputs()
    ang = m._angles(x).view(1, 1, 1 + NP, T, -1)
    for t in range(T):
        assert torch.allclose(ang[0, 0, :, t], ang[0, 0, 0, t].expand_as(ang[0, 0, :, t])), "same step -> same position"
    assert torch.allclose(ang[0, 0, 0, 1, 0], torch.tensor(1.0)), "step 1, pair 0 -> 1 rad"


def test_spatial_bands_and_action_identity():
    for mode in ("spatial_axial", "spatial_mixed"):
        m = model(rope_mode=mode); x, _ = inputs()
        ang = m._angles(x)
        a = (ang[0] if isinstance(ang, list) else ang)
        a = a.view(B, a.shape[1], 1 + NP, T, -1); P = a.shape[-1]
        assert torch.all(a[:, :, 0] == 0), mode + ": action token must be unrotated"
        v0, v1 = a[:, :, 1:1 + NP // 2], a[:, :, 1 + NP // 2:]
        assert torch.all(v0[..., P // 2:] == 0) and torch.all(v1[..., :P // 2] == 0), mode + ": view bands must not mix"
        assert v0[..., :P // 2].abs().sum() > 0 and v1[..., P // 2:].abs().sum() > 0


def test_spatial_coordinates_drive_angles():
    m = model(rope_mode="spatial_axial"); x, _ = inputs()
    a0 = m._angles(x).view(B, 1, 1 + NP, T, -1)
    x2 = x.clone(); x2[0, 2, A + 0 * F + 0] += 0.5            # move particle 0 (view 0) in x at step 2
    a1 = m._angles(x2).view(B, 1, 1 + NP, T, -1)
    diff = (a1 - a0).abs()
    assert diff[0, 0, 1, 2, :4].sum() > 0, "x pairs of the moved particle change"
    assert diff.sum() == diff[0, 0, 1, 2, :4].sum(), "only that token's x-axis pairs change"


def test_permutation_equivariance():
    for mode in ("none", "temporal", "spatial_axial", "spatial_mixed"):
        m = randomize_adaln(model(rope_mode=mode, qk_norm=(mode == "none"))); x, t = inputs()
        perm = torch.cat([torch.randperm(NP // 2), NP // 2 + torch.randperm(NP // 2)])   # within-view shuffle
        xp = torch.cat([x[..., :A], x[..., A:].view(B, T, NP, F)[:, :, perm].reshape(B, T, -1)], -1)
        with torch.no_grad():
            y, yp = m(x, None, t), m(xp, None, t)
        y_perm = torch.cat([y[..., :A], y[..., A:].view(B, T, NP, F)[:, :, perm].reshape(B, T, -1)], -1)
        assert torch.allclose(yp, y_perm, atol=1e-5), mode + ": within-view particle permutation must be equivariant"


def test_batch_reorder():
    for mode in ("temporal", "spatial_axial", "spatial_mixed"):
        m = randomize_adaln(model(rope_mode=mode, qk_norm=True)); x, t = inputs()
        p = torch.tensor([2, 0, 1])
        with torch.no_grad():
            assert torch.allclose(m(x, None, t)[p], m(x[p], None, t[p]), atol=1e-5), mode


def test_sdpa_vs_manual():
    for kw in (dict(rope_mode="temporal"), dict(rope_mode="spatial_mixed"), dict(qk_norm=True),
               dict(rope_mode="spatial_axial", qk_norm=True)):
        m = randomize_adaln(model(**kw)); x, t = inputs()
        with torch.no_grad():
            y1 = m(x, None, t)
            for blk in m.particle_transformer.blocks:
                blk.attn.use_sdpa = False
            y2 = m(x, None, t)
        assert torch.allclose(y1, y2, atol=1e-5), (kw, float((y1 - y2).abs().max()))


def test_variants_change_output_and_grads():
    c = randomize_adaln(canon()); x, t = inputs()
    for kw in (dict(rope_mode="temporal"), dict(rope_mode="spatial_axial"), dict(rope_mode="spatial_mixed"), dict(qk_norm=True)):
        m = randomize_adaln(model(**kw)); m.load_state_dict(c.state_dict(), strict=False); m.train()
        y = m(x, None, t)
        with torch.no_grad():
            assert not torch.allclose(y, c(x, None, t)), kw
        y.abs().mean().backward()
        for n, p in m.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), (kw, n)
        if kw.get("rope_mode") == "spatial_mixed":
            assert m.rope_px.grad.abs().sum() > 0 and m.rope_py.grad.abs().sum() > 0
        if kw.get("qk_norm"):
            assert all(b.attn.qk_log_g.grad.abs().sum() > 0 for b in m.particle_transformer.blocks)


def test_qknorm_logit_bound():
    m = randomize_adaln(model(qk_norm=True)); x, t = inputs()
    seen = []
    att = m.particle_transformer.blocks[0].attn
    orig = torch.nn.functional.scaled_dot_product_attention

    def spy(q, k, v, **kw):
        seen.append(((q @ k.transpose(-2, -1)) * kw.get("scale", 1.0)).abs().amax(dim=(-1, -2)))
        return orig(q, k, v, **kw)
    torch.nn.functional.scaled_dot_product_attention = spy
    try:
        with torch.no_grad():
            m(x, None, t)
    finally:
        torch.nn.functional.scaled_dot_product_attention = orig
    g = att.qk_log_g.exp()
    assert torch.all(seen[0] <= g.view(1, -1) + 1e-4), "QKNorm logits bounded by g_h"


def test_warm_start_new_params_declared():
    c = canon()
    for kw, new in ((dict(rope_mode="spatial_mixed"), {"rope_px", "rope_py"}), (dict(qk_norm=True), None)):
        m = model(**kw)
        miss, unexp = m.load_state_dict(c.state_dict(), strict=False)
        assert not unexp and set(miss) == set(m.warm_start_new_params), (miss, m.warm_start_new_params)
    m = model(rope_mode="temporal")
    miss, unexp = m.load_state_dict(c.state_dict(), strict=False)
    assert not miss and not unexp, "temporal/axial RoPE add no parameters"


def test_nfe4_sampling_conditioning():
    for kw in (dict(rope_mode="temporal"), dict(rope_mode="spatial_axial"), dict(rope_mode="spatial_mixed"), dict(qk_norm=True)):
        m = randomize_adaln(model(**kw))
        w = ConditionalFlowMatching(m, horizon=T, observation_dim=NP * F, action_dim=A, n_timesteps=4).eval()
        g = torch.Generator().manual_seed(3)
        cond = {0: torch.randn(B, NP * F, generator=g), T - 1: torch.randn(B, NP * F, generator=g)}
        with torch.no_grad():
            s = w.conditional_sample(cond, n_steps=4, verbose=False).trajectories
        assert torch.allclose(s[:, 0, A:], cond[0]) and torch.allclose(s[:, T - 1, A:], cond[T - 1]), kw
        assert torch.isfinite(s).all()


if __name__ == "__main__":
    fails = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try:
                f(); print("PASS", n)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", n, repr(e))
    sys.exit(1 if fails else 0)
