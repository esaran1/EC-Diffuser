"""Wiring smoke test ONLY (200 steps of the TREATMENT config, separate prefix); checkpoints discarded, never evaluated."""
from config.pusht_fp150_rpaux_seed42 import base as _base, mode_to_args as _modes, args_to_watch, logbase  # noqa: F401
mode_to_args = {n: dict(v) for n, v in _modes.items()}
base = {n: dict(v) for n, v in _base.items()}
base["diffusion"].update(prefix="pusht_fp150_rpsmoke/", n_train_steps=200, save_freq=200, n_saves=1, n_steps_per_epoch=100)
