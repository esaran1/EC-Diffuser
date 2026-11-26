"""Previous-action CONDITIONING arm (seed 42), leg a (5k). IDENTICAL to the matched control
pandapush_uwm_ctl_seed42 (canonical s42@400k warm start, TwoTimePINTDenoiser + UWM wrapper at p_diag=1,
LR 1e-5, warmup 100, EMA from 0, batch 32, dataloader seed 20260916, 5000 steps) EXCEPT prev_action_cond=True:
the denoiser receives [normalized a_{t-1}, valid bit] through a small MLP whose ZERO-initialised output is added
to the time embedding (every token + AdaLN conditioning vector). Step 0 is bit-identical to the canonical model.
Named pacond/ (not prevact/): data/panda_push/prevact* already holds the A2A previous-action-SOURCE arm
(pandapush_prevact_seed42, commit 6635367). Tests: experiments/v2/prevact/test_prevact.py."""
from config.pandapush_uwm_ctl_seed42 import base as _base
from config.pandapush_uwm_ctl_seed42 import mode_to_args as _modes
mode_to_args = {name: dict(values) for name, values in _modes.items()}
base = {name: dict(values) for name, values in _base.items()}
base["diffusion"].update(
    prefix="pacond/",
    prev_action_cond=True,
)
