"""Attention program arm: QKNorm, per-head learned logit scale calibrated to canonical |q||k|/sqrt(d).
5k from canonical s42 400k, matched to the ctl10k control's first leg (same LR, warmup,
EMA, batch, dataloader stream). Only the attention encoding differs."""
from config.pandapush_uwm_ctl_seed42 import base as _base
from config.pandapush_uwm_ctl_seed42 import mode_to_args as _modes
mode_to_args = {n: dict(v) for n, v in _modes.items()}
base = {n: dict(v) for n, v in _base.items()}
for k in ("p_diag", "adaln_state_weight"):
    base["diffusion"].pop(k, None)
base["diffusion"].update(prefix="attn_qknorm/", model="models.RoPEPINTDenoiser",
                         diffusion="models.ConditionalFlowMatching", qk_norm=True)
base["diffusion"]["warm_start_checkpoint"] = 'data/panda_push/attn_init/qknorm_s42_400k.pt'
