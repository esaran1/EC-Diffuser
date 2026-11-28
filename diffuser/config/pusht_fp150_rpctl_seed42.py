"""gates_fp150_relpose.json MATCHED CONTROL: same head and targets, auxiliary loss weight 0.0."""
from config.pusht_fp150_relpose_base import base as _base, mode_to_args as _modes, args_to_watch, logbase  # noqa: F401
mode_to_args = {n: dict(v) for n, v in _modes.items()}
base = {n: dict(v) for n, v in _base.items()}
base["diffusion"].update(prefix="pusht_fp150_rpctl/", aux_relpose_weight=0.0)
