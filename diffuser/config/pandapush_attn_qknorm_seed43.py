"""QKNorm arm, seed-43 replication: identical to pandapush_attn_qknorm_seed42 except the warm start
(canonical seed 43 400k with qk_log_g calibrated by experiments/v2/attn/make_qknorm_init.py 43). Run with --seed 43."""
from config.pandapush_attn_qknorm_seed42 import base as _base
from config.pandapush_attn_qknorm_seed42 import mode_to_args as _modes
mode_to_args = {n: dict(v) for n, v in _modes.items()}
base = {n: dict(v) for n, v in _base.items()}
base["diffusion"]["warm_start_checkpoint"] = "data/panda_push/attn_init/qknorm_s43_400k.pt"
