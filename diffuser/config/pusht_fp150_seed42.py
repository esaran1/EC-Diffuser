"""Full-pose PushT baseline (pusht1T_fp150), EC-Diffuser flow matching, seed 42, trained FROM SCRATCH.

Experiment record: experiments/v2/pusht/gates_fp150_baseline.json (written before training).

Everything is the library's own 1-T PushT setting (mode '1C_dlp_pusht' of config/pandapush_flow_single_gpu.py: the
base AdaLNPINTDenoiser 256 hidden / 6 layers / 8 heads, ConditionalFlowMatching with 4 Euler steps, horizon 5, l1,
action_weight 10, GoalDataset with hindsight goals for unsuccessful episodes, SafeLimits / ParticleLimits
normalisers, lr 8e-5, batch 32 x 2 accumulation, EMA 0.995) EXCEPT:
  - dataset: the r2-expert full-pose demonstrations experiments/v2/pusht/data/fp150_r2_2000 (gates_expert_r2.json;
    info_goals_reached = FULL-POSE success at step 150, so only full-pose successes use the captured goal);
  - max_path_length 150 (the pusht1T_fp150 horizon; the shipped 1T data had 50);
  - n_train_steps set from the measured throughput and the remaining GPU budget (record);
  - no in-training env evaluation (eval_freq 0), program-standard guards (require_uncontended_gpu,
    clean_first_step, fixed dataloader seed).
"""
from config.pandapush_flow_single_gpu import base as _base
from config.pandapush_flow_single_gpu import mode_to_args as _modes
from config.pandapush_flow_single_gpu import args_to_watch, logbase  # noqa: F401

DATA = "experiments/v2/pusht/data/fp150_r2_2000/panda_push_replay_buffer_dlp.pkl"
N_TRAIN_STEPS = 500000   # library default n_train_steps (5e5); 52 ms/step measured -> ~7.2 GPU-h

mode_to_args = {name: dict(values) for name, values in _modes.items()}
mode_to_args["1C_dlp_pusht"]["max_path_length"] = 150
base = {name: dict(values) for name, values in _base.items()}
base["diffusion"].update(
    prefix="pusht_fp150/",
    dataset_path_override=DATA,
    n_train_steps=N_TRAIN_STEPS,
    n_steps_per_epoch=1000,
    save_freq=100000,   # == label_freq: every saved label holds exactly that step's weights
    n_saves=5,
    eval_freq=0,
    sample_freq=0,
    require_uncontended_gpu=True,
    clean_first_step=True,
    dataloader_seed=20261127,
)
