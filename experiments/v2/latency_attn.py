"""Compute comparison: control vs attention arms (temporal / 2D axial / 2D mixed RoPE, QKNorm). Params, policy sampling
latency (CUDA events, median) and peak memory at batch 1 and 16, FP16 autocast
as in the closed-loop evaluator. Single denoiser forward and NFE4 plan. Output results/latency_attn.json."""
import json, os, sys
import numpy as np
import torch
ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser")]; os.chdir(ROOT)
import diffuser.utils as utils  # noqa: E402
DATASET = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"
RUN = "3C_dlp_adalnpint_randcolor_H5_T4_seed42"; dev = "cuda:0"
MODELS = [("ctl10k", "uwm_ctl_ext", (4,))] + [(a + "_10k", "attn_%s_ext" % a, (4,)) for a in ("rope_t", "rope2d_axial", "rope2d_mixed", "qknorm")]


def timed(fn, reps=50, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return float(np.median(ts)), float(np.percentile(ts, 95))


rows = []
for name, pre, nfes in MODELS:
    exp = utils.load_diffusion("data", "panda_push", "%s/%s" % (pre, RUN), epoch="final", seed=42,
                               is_diffusion=True, override_dataset_path=DATASET)
    diff = exp.ema; diff.eval(); m = diff.model; orig = m.forward

    def fwd(*a, _o=orig, **k):
        with torch.autocast("cuda", dtype=torch.float16):
            return _o(*a, **k).float()
    m.forward = fwd
    it = exp.dataset[0]; c1 = {k: torch.as_tensor(v).float().to(dev)[None] for k, v in it[1].items()}
    params = sum(p.numel() for p in m.parameters())
    H, A = diff.horizon, diff.action_dim
    with torch.no_grad():
        for b in (1, 16):
            c = {k: v.expand(b, -1).contiguous() for k, v in c1.items()}
            x = torch.randn(b, H, diff.transition_dim, device=dev); tt = torch.full((b,), 0.5, device=dev) * diff.time_scale
            torch.cuda.reset_peak_memory_stats()
            try:
                p50, p95 = timed(lambda: m(x, c, tt))
                rows.append(dict(model=name, params=params, batch=b, what="forward", ms_p50=p50, ms_p95=p95,
                                 peak_mem_mib=torch.cuda.max_memory_allocated() / 2 ** 20)); print(rows[-1], flush=True)
            except Exception as ex:  # noqa: BLE001  (record, keep timing the plan)
                rows.append(dict(model=name, batch=b, what="forward", error=repr(ex)[:200])); print(rows[-1], flush=True)
            for nfe in nfes:
                torch.cuda.reset_peak_memory_stats()
                p50, p95 = timed(lambda: diff.conditional_sample(c, n_steps=nfe, verbose=False))
                rows.append(dict(model=name, params=params, batch=b, what="plan_nfe%d" % nfe, ms_p50=p50, ms_p95=p95,
                                 peak_mem_mib=torch.cuda.max_memory_allocated() / 2 ** 20))
                print(rows[-1], flush=True)
    del exp, diff, m; torch.cuda.empty_cache()
json.dump(dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, precision="fp16_autocast", rows=rows),
          open(os.path.join(HERE, "results/latency_attn.json"), "w"), indent=1)
