"""prv student (experiments/v2/corrective/gates_prev.json), seed 42, leg a (5k). IDENTICAL to pandapush_corr4_seed42 /
pandapush_corr3_seed42 (canonical s42@400k warm start, objective, LR, warmup, EMA, batch, dataloader seed, 5000 steps,
normaliser on the ORIGINAL buffer) EXCEPT the corrective part of the buffer: physically verified PREVENTION-trigger (v3m teacher)
corrections of the corr3 student (new half) + corr3's verified segments (fill), 5112 teacher windows x dup 2."""
from config.pandapush_corr3_seed42 import base as _base
from config.pandapush_corr3_seed42 import mode_to_args as _modes
mode_to_args = {name: dict(values) for name, values in _modes.items()}
base = {name: dict(values) for name, values in _base.items()}
base["diffusion"].update(prefix="prv/", dataset_path_override="ecdiffuser-data/push_cubes/3C_randcolor_corrective/prv.pkl")
