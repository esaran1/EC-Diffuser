"""prv student (gates_prev.json), seed 42, leg b: 5k->10k, mirroring pandapush_corr3_seed42_ext."""
from config.pandapush_prv_seed42 import base as _base
from config.pandapush_prv_seed42 import mode_to_args as _modes
mode_to_args = {name: dict(values) for name, values in _modes.items()}
base = {name: dict(values) for name, values in _base.items()}
base["diffusion"].update(prefix="prv_ext/",
    warm_start_checkpoint="data/panda_push/prv/3C_dlp_adalnpint_randcolor_H5_T4_seed42/state_final.pt",
    n_train_steps=5000, dataloader_seed=20260917)
