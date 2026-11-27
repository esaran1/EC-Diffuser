"""Shared base of the two arms of gates_fp150_rot.json (continued training from the FROZEN fp150 baseline).
Both arms: warm start from data/panda_push/pusht_fp150/PushT_1C_dlp_adalnpint_H5_T4_seed42/state_final.pt (model + EMA;
Adam restarts identically in both), 50k steps, lr 8e-5 (baseline value) with a 100-step warmup, EMA continued from the
loaded EMA (step_start_ema 0, decay 0.995), same dataset, normaliser, loss, model, batch, dataloader seed. The arms differ
in EXACTLY one value: window_repeats_path (None = control: the unchanged uniform window sampling)."""
from config.pusht_fp150_seed42 import base as _base, mode_to_args as _modes, args_to_watch, logbase  # noqa: F401
mode_to_args = {n: dict(v) for n, v in _modes.items()}
base = {n: dict(v) for n, v in _base.items()}
base["diffusion"].update(
    warm_start_checkpoint="data/panda_push/pusht_fp150/PushT_1C_dlp_adalnpint_H5_T4_seed42/state_final.pt",
    n_train_steps=50000, n_steps_per_epoch=1000, save_freq=10000, n_saves=5,
    learning_rate=8e-5, lr_warmup_steps=100, step_start_ema=0,
    dataloader_seed=20261128,
)
