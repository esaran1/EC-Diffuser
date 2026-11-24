"""Matched control (seed-43 replication of the attention program): identical to pandapush_uwm_ctl_seed42
except the canonical source checkpoint (seed 43, state_400000). Run with --seed 43."""
from config.pandapush_uwm_ctl_seed42 import base as _base
from config.pandapush_uwm_ctl_seed42 import mode_to_args as _modes
mode_to_args = {name: dict(values) for name, values in _modes.items()}
base = {name: dict(values) for name, values in _base.items()}
base["diffusion"].update(warm_start_checkpoint="data/panda_push/flow/3C_dlp_adalnpint_randcolor_H5_T4_seed43/state_400000.pt")
