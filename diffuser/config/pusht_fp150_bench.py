"""Throughput benchmark ONLY (800 steps) of config/pusht_fp150_seed42.py; checkpoints discarded, never evaluated."""
from config.pusht_fp150_seed42 import base as _base, mode_to_args as _modes, args_to_watch, logbase  # noqa: F401
mode_to_args = {n: dict(v) for n, v in _modes.items()}
base = {n: dict(v) for n, v in _base.items()}
base["diffusion"].update(prefix="pusht_fp150_bench/", n_train_steps=800, save_freq=800, n_saves=1, n_steps_per_epoch=200)
