"""gates_fp150_rot.json TREATMENT arm: continued training with goal-directed rotation windows repeated K=7x
(experiments/v2/pusht/diag/build_rotation_repeats.py: 14469 / 298000 = 4.9% of windows -> 26% of draws)."""
from config.pusht_fp150_cont_base import base as _base, mode_to_args as _modes, args_to_watch, logbase  # noqa: F401
mode_to_args = {n: dict(v) for n, v in _modes.items()}
base = {n: dict(v) for n, v in _base.items()}
base["diffusion"].update(prefix="pusht_fp150_rot/",
                         window_repeats_path="experiments/v2/pusht/data/fp150_r2_2000/rotation_repeats.npz")
