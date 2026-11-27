"""gates_fp150_rot.json CONTROL arm: continued training, uniform window sampling (window_repeats_path None)."""
from config.pusht_fp150_cont_base import base as _base, mode_to_args as _modes, args_to_watch, logbase  # noqa: F401
mode_to_args = {n: dict(v) for n, v in _modes.items()}
base = {n: dict(v) for n, v in _base.items()}
base["diffusion"].update(prefix="pusht_fp150_ctl/")
