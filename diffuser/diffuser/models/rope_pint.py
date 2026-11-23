"""Attention-encoding variants of the AdaLN-PINT denoiser (EC-Diffuser v2 attention program).

Token layout of the canonical model (verified, see experiments/v2/attn/README in the ledger):
  attention runs jointly over N*T tokens, N = 1 action token + 48 DLP particles
  (24 per camera view, view embeddings added), T = 5 trajectory steps (index t: 0 = current
  observation [conditioned], 1..3 = predicted, 4 = goal [conditioned]); flat token index n*T + t.
  Existing position information: one learned absolute embedding per trajectory step (shared by
  all tokens of that step) + two learned view embeddings. No particle-index embedding, so the
  model is permutation-equivariant over particles within a view, and stays so here.

rope_mode
  'temporal'       1D RoPE (RoFormer) over the trajectory-step index t, all heads, all dims,
                   base 10000; action and particle tokens of step t share position t.
  'spatial_axial'  2D axial RoPE (Heo et al. 2024) over DLP keypoint image coordinates
                   (features 0,1 = normalised pixel x,y of the token's OWN camera). Coordinates
                   of different cameras are not comparable, so the head dim is split into one
                   rotary band per view: a view-v particle is rotated only in band v (16 pairs:
                   8 on x, 8 on y, w_k = 7 * 100^(-k/8) rad per normalised unit, the ViT
                   patch-grid frequencies rescaled to [-1,1] coordinates). Within-view pairs
                   (any time step, incl. conditioned observation and goal, which use the same
                   cameras and normaliser) get relative-position phases; cross-view and
                   action-particle pairs get no relative phase. Action tokens: identity.
                   Predicted steps use the coordinates of the current flow state x_t.
  'spatial_mixed'  RoPE-Mixed: same bands, learnable per-layer/head frequency vectors
                   (theta_x, theta_y) initialised at the axial magnitudes with a random
                   per-head direction; parametrised theta = 100 * p so Adam moves it ~1e-3/step.
qk_norm            QKNorm (Henry et al. 2020): per-head L2 normalisation of q and k with a
                   learned per-head logit scale g = exp(qk_log_g) (attention scale 1).
                   Warm starts use a checkpoint whose qk_log_g was calibrated to the
                   canonical model's mean |q||k|/sqrt(d) (experiments/v2/attn/make_qknorm_init.py).
"""
import math
import torch
from torch import nn
from .pint import AdaLNPINTDenoiser


class RoPEPINTDenoiser(AdaLNPINTDenoiser):
    def __init__(self, *args, rope_mode="none", rope_base=10000.0, qk_norm=False, **kwargs):
        super().__init__(*args, **kwargs)
        assert rope_mode in ("none", "temporal", "spatial_axial", "spatial_mixed"), rope_mode
        self.rope_mode, self.rope_base, self.qk_norm = rope_mode, float(rope_base), bool(qk_norm)
        pt = self.particle_transformer
        self.n_head = pt.blocks[0].attn.n_head
        self.head_dim = self.projection_dim // self.n_head
        P = self.head_dim // 2
        assert self.head_dim % 4 == 0
        self.warm_start_new_params = []
        if rope_mode == "temporal":
            self.register_buffer("rope_freq", self.rope_base ** (-torch.arange(P).float() * 2 / self.head_dim),
                                 persistent=False)
        elif rope_mode.startswith("spatial"):
            assert self.multiview, "spatial RoPE expects the two-view particle layout"
            K = P // 2 // 2                       # pairs per (view band, axis)
            w = 7.0 * 100.0 ** (-torch.arange(K).float() / K)
            self.register_buffer("rope_w", w, persistent=False)
            if rope_mode == "spatial_mixed":
                g = torch.Generator().manual_seed(20261123)
                L, H = len(pt.blocks), self.n_head
                phi = torch.rand(L, H, 2, 1, generator=g) * 2 * math.pi          # per layer/head/view band
                mag = torch.cat([w, w])                                         # 2K pairs per band
                dirs = torch.cat([phi.expand(-1, -1, -1, K), (phi + math.pi / 2).expand(-1, -1, -1, K)], -1)
                self.rope_px = nn.Parameter(mag * dirs.cos() / 100.0)           # [L, H, 2 bands, 2K]
                self.rope_py = nn.Parameter(mag * dirs.sin() / 100.0)
                self.warm_start_new_params += ["rope_px", "rope_py"]
        if self.qk_norm:
            for i, blk in enumerate(pt.blocks):
                blk.attn.qk_norm = True
                blk.attn.qk_log_g = nn.Parameter(torch.full((self.n_head,), math.log(math.sqrt(self.head_dim))))
                self.warm_start_new_params.append("particle_transformer.blocks.%d.attn.qk_log_g" % i)

    # ------------------------------------------------------------------ angles
    def _angles(self, x):
        """Per-block angle tensors [B|1, H|1, N*T, P] (one shared tensor or a list per block)."""
        bs, T, _ = x.shape
        A, F, P = self.action_dim, self.features_dim, self.head_dim // 2
        n_part = (x.shape[-1] - A) // F
        if self.rope_mode == "temporal":
            t = torch.arange(T, device=x.device, dtype=torch.float32)
            ang = t[:, None] * self.rope_freq.to(x.device)[None]                  # [T, P]
            return ang[None, None, None].expand(1, 1, 1 + n_part, T, P).reshape(1, 1, (1 + n_part) * T, P)
        xy = x[:, :, A:].float().view(bs, T, n_part, F)[..., :2].permute(0, 2, 1, 3)   # [B, n_part, T, 2]
        nv = n_part // 2
        view = torch.arange(n_part, device=x.device) // nv                                # 0 / 1 per particle
        onehot = torch.nn.functional.one_hot(view, 2).float()                             # [n_part, 2]
        if self.rope_mode == "spatial_axial":
            w = self.rope_w.to(x.device); K = len(w)
            band = torch.cat([xy[..., :1] * w, xy[..., 1:] * w], -1)                      # [B, n, T, 2K]
            ang = band[..., None, :] * onehot[None, :, None, :, None]                     # [B, n, T, 2, 2K]
            ang = ang.reshape(bs, n_part, T, P)
            ang = torch.cat([torch.zeros(bs, 1, T, P, device=x.device), ang], 1)          # action token: identity
            return ang.reshape(bs, 1, (1 + n_part) * T, P)
        # spatial_mixed: per layer, per head
        px, py = self.rope_px * 100.0, self.rope_py * 100.0                               # [L, H, 2, 2K]
        out = []
        for l in range(px.shape[0]):
            a = xy[..., :1, None, None] * px[l][None, None, None] + xy[..., 1:, None, None] * py[l][None, None, None]
            # a: [B, n, T, H, 2, 2K] -> keep only the particle's own view band
            a = a * onehot[None, :, None, None, :, None]
            a = a.reshape(bs, n_part, T, -1, P).permute(0, 3, 1, 2, 4)                    # [B, H, n, T, P]
            a = torch.cat([torch.zeros(bs, a.shape[1], 1, T, P, device=x.device), a], 2)
            out.append(a.reshape(bs, a.shape[1], (1 + n_part) * T, P))
        return out

    def forward(self, x, cond, time, return_attention=False, *, interval=None):
        blocks = self.particle_transformer.blocks
        if self.rope_mode != "none":
            ang = self._angles(x)
            for i, blk in enumerate(blocks):
                blk.attn._rope_angles = ang[i] if isinstance(ang, list) else ang
        try:
            return super().forward(x, cond, time, return_attention=return_attention, interval=interval)
        finally:
            for blk in blocks:
                blk.attn._rope_angles = None
