"""Real-model (canonical s42 400k EMA) CPU check of the consensus sampler: for 16 replay windows as
current/goal conditions and the evaluator's keyed per-episode noise, candidate 0 of a K=8 batched
sample equals the K=1 sample (batch invariance), candidates 1..7 differ, and candidate k's noise does not
depend on K or on which episodes share the batch. FP32 on CPU."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
ROOT = "/home/jren313/EC-Diffuser-1"; sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser"), os.path.join(ROOT, "experiments/submission"), os.path.join(ROOT, "experiments/v2/control")]
os.chdir(ROOT); torch.set_num_threads(8)
from diffuser.utils.serialization import load_config  # noqa: E402
from noise import batch_noise  # noqa: E402
from action_cap import consensus_noise_realization, medoid_index  # noqa: E402
RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed42"
mc = load_config("data/panda_push/flow", RUN, "model_config.pkl"); dc = load_config("data/panda_push/flow", RUN, "diffusion_config.pkl")
w = dc._class(mc._class(**mc._dict), **dc._dict)
w.load_state_dict(torch.load("data/panda_push/flow/%s/state_400000.pt" % RUN, map_location="cpu")["ema"]); w.eval()
dsc = load_config("data/panda_push/flow", RUN, "dataset_config.pkl"); dsc._dict["dataset_path"] = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"
ds = dsc(seed=42); idx = np.random.RandomState(3).choice(len(ds), 16, replace=False)
H, D = w.horizon, w.transition_dim
C = {k: torch.stack([torch.as_tensor(ds[int(i)].conditions[k]) for i in idx]).float() for k in ds[int(idx[0])].conditions}
eps, R, sid, t = list(range(16)), 1, 123456, 7
x1 = batch_noise(R, sid, eps, t, (H, D), "cpu")
with torch.no_grad():
    s1 = w.conditional_sample(C, n_steps=4, noise=x1, solver="euler", verbose=False).trajectories
    K = 8
    xK = torch.cat([x1] + [batch_noise(consensus_noise_realization(R, k), sid, eps, t, (H, D), "cpu") for k in range(1, K)], 0)
    sK = w.conditional_sample({k: v.repeat(K, 1) for k, v in C.items()}, n_steps=4, noise=xK, solver="euler", verbose=False).trajectories.view(K, 16, H, D)
d0 = float((sK[0] - s1).abs().max()); print("candidate0 vs K=1 max|diff|", d0)
assert d0 < 1e-4, d0
A = w.action_dim; a = sK[:, :, 0, :A]
print("first-action spread across candidates (mean over envs of max pairwise L2):", float(torch.cdist(a.permute(1, 0, 2), a.permute(1, 0, 2)).amax((1, 2)).mean()))
assert all(not torch.allclose(sK[k], sK[0]) for k in range(1, K)), "candidates differ"
# noise keyed per (realization, set, episode, step): independent of K and of batch composition
x5 = batch_noise(consensus_noise_realization(R, 5), sid, eps[::-1], t, (H, D), "cpu")
assert torch.equal(x5.flip(0), xK[5 * 16:6 * 16]), "candidate noise independent of batch order"
assert torch.equal(sK[:, :, 0, A:], C[0][None].expand(K, -1, -1)) and torch.equal(sK[:, :, H - 1, A:], C[H - 1][None].expand(K, -1, -1)), "conditioning identical for all candidates"
mi = medoid_index(sK[:, :, :H - 1, :A].reshape(K, 16, -1)); print("medoid picks", mi.tolist())
print("PASS real-model consensus checks")
