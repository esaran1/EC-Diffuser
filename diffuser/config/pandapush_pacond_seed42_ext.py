"""Previous-action conditioning arm, 5000 -> 10000 steps. Identical to pandapush_uwm_ctl_seed42_ext (own 5k
warm start, n_train_steps 5000, dataloader seed 20260917) except prev_action_cond=True and prefix."""
from config.pandapush_pacond_seed42 import base as _base
from config.pandapush_pacond_seed42 import mode_to_args as _modes
mode_to_args = {name: dict(values) for name, values in _modes.items()}
base = {name: dict(values) for name, values in _base.items()}
base["diffusion"].update(
    prefix="pacond_ext/",
    warm_start_checkpoint=(
        "data/panda_push/pacond/3C_dlp_adalnpint_randcolor_H5_T4_seed42/state_final.pt"),
    n_train_steps=5000,
    dataloader_seed=20260917,
)
