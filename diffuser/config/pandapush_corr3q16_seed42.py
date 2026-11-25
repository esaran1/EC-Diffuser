"""Corrective student (teacher v3 labels), seed 42, leg a (5k). IDENTICAL to the matched control
pandapush_uwm_ctl_seed42 (canonical s42@400k warm start, objective, LR 1e-5, warmup 100, EMA from 0, batch 32,
dataloader seed 20260916, 5000 steps) EXCEPT the training buffer: original demonstrations + validated on-policy
corrective segments (experiments/v2/corrective/build_buffer_short.py; windows start only at teacher steps, real
future observations). Normaliser fitted on the ORIGINAL buffer (identical normalisation to canonical/control)."""
from config.pandapush_uwm_ctl_seed42 import base as _base
from config.pandapush_uwm_ctl_seed42 import mode_to_args as _modes
mode_to_args = {name: dict(values) for name, values in _modes.items()}
base = {name: dict(values) for name, values in _base.items()}
base["diffusion"].update(
    prefix="corr3q16/",
    dataset_path_override="ecdiffuser-data/push_cubes/3C_randcolor_corrective/corr3_q16.pkl",
    normalizer_dataset_path="ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl",
)
