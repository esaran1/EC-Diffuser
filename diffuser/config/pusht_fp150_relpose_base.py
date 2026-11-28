"""Shared base of gates_fp150_relpose.json. Both arms: warm start from the FROZEN fp150 baseline state_final (model + EMA;
Adam restarted identically), 50k steps, lr 8e-5 + 100-step warmup, EMA continued (step_start_ema 0), batch 32 x 2,
uniform window sampling, unchanged dataset, dataloader seed 20261129, training seed 42, AND the same auxiliary head
(aux_relpose_dim 4 on the final row-0 action token) fed the same training-only targets. The arms differ in EXACTLY one
value: aux_relpose_weight (treatment 0.1, control 0.0)."""
from config.pusht_fp150_cont_base import base as _base, mode_to_args as _modes, args_to_watch, logbase  # noqa: F401
mode_to_args = {n: dict(v) for n, v in _modes.items()}
base = {n: dict(v) for n, v in _base.items()}
base["diffusion"].update(dataloader_seed=20261129, aux_relpose_dim=4,
                         aux_relpose_path="experiments/v2/pusht/data/fp150_r2_2000/relpose_targets.npz")
