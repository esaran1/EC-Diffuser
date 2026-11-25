"""Corrective-data arm (seed 42), leg a (5k). IDENTICAL to the matched control pandapush_uwm_ctl_seed42 (same
canonical warm start, objective, LR 1e-5, warmup 100, EMA from 0, batch 32, dataloader seed 20260916, 5000 steps)
EXCEPT the training buffer: original 2000 demonstrations + filtered on-policy corrective segments
(experiments/v2/corrective/build_buffer.py). The normaliser is fitted on the ORIGINAL buffer so normalisation is
identical to the canonical model / control / evaluator."""
from config.pandapush_uwm_ctl_seed42 import base as _base
from config.pandapush_uwm_ctl_seed42 import mode_to_args as _modes
mode_to_args = {name: dict(values) for name, values in _modes.items()}
base = {name: dict(values) for name, values in _base.items()}
base["diffusion"].update(
    prefix="corr_v1/",
    dataset_path_override="ecdiffuser-data/push_cubes/3C_randcolor_corrective/corr_v1.pkl",
    normalizer_dataset_path="ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl",
)
