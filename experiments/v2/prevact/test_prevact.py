"""CPU tests for opt-in previous-action conditioning (prev_action_cond). NO GPU.

  (a) flag OFF: dataset items, denoiser outputs (single + two-time), wrapper loss and
      conditional_sample are BIT-identical to the HEAD code (HEAD tree exported with
      `git archive` and run in a subprocess on the same inputs/weights/seeds).
  (b) flag ON, warm-started from canonical s42@400k with the train.py warm-start rule
      (only new keys = prev_action_mlp.*): outputs bit-identical to the canonical model
      for ANY prev action (forward, two-time forward, loss, conditional_sample).
  (c) gradient reaches the new params (output layer at init; whole MLP after one step),
      and after that step the output depends on prev_action.
  (d) dataset alignment on the ORIGINAL buffer: prev = [normed_actions[path,start-1], 1]
      for start>0, [0,0,0, 0] at start 0; trajectories/conditions unchanged; prev of window
      (p,s) == first action of window (p,s-1). Corrective buffer corr3 (if present):
      corrective episodes' start-0 windows (trigger step t0; a_{t0-1} not stored) invalid.
  (e) conditional_sample with the flag ON on a batch (diagonal + a non-diagonal UWM path),
      strictness (missing / unexpected prev_action raises), DataLoader -> wrapper.loss(*batch).

Usage: CUDA_VISIBLE_DEVICES="" python experiments/v2/prevact/test_prevact.py [--skip_corr]
"""
import argparse, os, pickle, subprocess, sys, tempfile

ROOT = "/home/jren313/EC-Diffuser-1"
PY = sys.executable
CTL = os.path.join(ROOT, "data/panda_push/uwm_ctl/3C_dlp_adalnpint_randcolor_H5_T4_seed42")
CANON = os.path.join(ROOT, "data/panda_push/flow/3C_dlp_adalnpint_randcolor_H5_T4_seed42/state_400000.pt")
ORIG = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"
CORR = "ecdiffuser-data/push_cubes/3C_randcolor_corrective/corr3.pkl"
IDX = [0, 1, 2, 50, 98, 99, 12345, 77777, -1]
FAILS = []


def check(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print("  {}  {}  {}".format("PASS" if ok else "FAIL", name, detail), flush=True)


def setup_path(dif_root):
    sys.path[:0] = [dif_root, ROOT]
    os.chdir(ROOT)
    import torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def cfg(name):
    import diffuser.utils  # noqa: F401  (Config class for unpickling)
    return pickle.load(open(os.path.join(CTL, name + ".pkl"), "rb"))


def build(prev_action_cond=False, with_dataset=True, dataset_path=ORIG):
    """Exactly the ctl10k classes/kwargs, on CPU; weights = canonical s42@400k EMA."""
    import torch
    mc, dc, sc = cfg("model_config"), cfg("diffusion_config"), cfg("dataset_config")
    mkw = dict(mc._dict)
    if prev_action_cond:
        mkw["prev_action_cond"] = True
    torch.manual_seed(0)
    model = mc._class(**mkw)
    wrap = dc._class(model, **dc._dict)
    ds = None
    if with_dataset:
        skw = dict(sc._dict, dataset_path=dataset_path)
        if prev_action_cond:
            skw["prev_action_cond"] = True
        ds = sc._class(**skw)
    return wrap, ds


def warm_start(wrap, which="ema"):
    """train.py warm-start rule: strict except keys the model declares as new."""
    import torch
    w = torch.load(CANON, map_location="cpu")
    new = {"model." + n for n in getattr(wrap.model, "warm_start_new_params", ())}
    miss, unexp = wrap.load_state_dict(w[which], strict=False)
    bad = [k for k in miss if k not in new] + list(unexp)
    if bad:
        raise RuntimeError("warm start mismatch {}".format(bad[:8]))
    wrap.rebuild_loss_weight_matrix()
    return sorted(miss), sorted(new)


def batch_of(ds):
    import numpy as np, torch
    items = [ds[i % len(ds)] for i in IDX]
    x = torch.as_tensor(np.stack([b.trajectories for b in items]))
    cond = {k: torch.as_tensor(np.stack([b.conditions[k] for b in items])) for k in items[0].conditions}
    return items, x, cond


def outputs(wrap, x, cond, prev=None):
    """Deterministic set of network/wrapper outputs."""
    import torch
    wrap.eval()
    B = x.shape[0]
    kw = {} if prev is None else {"prev_action": prev}
    g = torch.Generator().manual_seed(1)
    xt = torch.randn(x.shape, generator=g)
    t = torch.rand(B, generator=g) * 1000.0
    ta = torch.rand(B, generator=g) * 1000.0
    noise = torch.randn(x.shape, generator=g)
    out = {}
    with torch.no_grad():
        out["fwd_single"] = wrap.model(xt, cond, t, **kw)
        out["fwd_diag"] = wrap.model(xt, cond, t, time_action=t, **kw)
        out["fwd_two"] = wrap.model(xt, cond, t, time_action=ta, **kw)
        torch.manual_seed(7)
        loss, info = wrap.loss(x, cond, **kw)
        out["loss"] = loss.reshape(1)
        out["loss_action"] = info["action_loss"].reshape(1)
        out["sample_euler4"] = wrap.conditional_sample(cond, n_steps=4, noise=noise, solver="euler",
                                                       verbose=False, **kw).trajectories
        out["sample_mid2"] = wrap.conditional_sample(cond, n_steps=2, noise=noise, solver="midpoint",
                                                     verbose=False, **kw).trajectories
    return out


# ------------------------------------------------------------------ (a) probe
def probe_main(dif_root, out_path):
    setup_path(dif_root)
    import numpy as np
    import diffuser.models.pint as _pint
    wrap, ds = build(False)
    warm_start(wrap)
    items, x, cond = batch_of(ds)
    res = {k: v.numpy() for k, v in outputs(wrap, x, cond).items()}
    res["ds_traj"] = x.numpy()
    for k, v in cond.items():
        res["ds_cond_%d" % k] = v.numpy()
    res["ds_fields"] = np.array([",".join(items[0]._fields)])
    res["ds_len"] = np.array([len(ds)])
    res["module_file"] = np.array([_pint.__file__])
    np.savez(out_path, **res)


def test_a(tmp):
    import numpy as np
    print("\n=== (a) flag OFF == HEAD code (bitwise) ===", flush=True)
    head = os.path.join(tmp, "head")
    os.makedirs(head)
    subprocess.run("git -C {} archive HEAD diffuser | tar -x -C {}".format(ROOT, head), shell=True, check=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH="")
    runs = {}
    for tag, root in (("head", os.path.join(head, "diffuser")), ("work", os.path.join(ROOT, "diffuser"))):
        p = os.path.join(tmp, tag + ".npz")
        r = subprocess.run([PY, os.path.abspath(__file__), "--probe", p, "--root", root], env=env,
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:], r.stderr[-3000:])
            check("probe %s ran" % tag, False)
            return
        runs[tag] = np.load(p)
    h, w = runs["head"], runs["work"]
    check("probes imported different trees", str(h["module_file"][0]) != str(w["module_file"][0]),
          "{} vs {}".format(h["module_file"][0], w["module_file"][0]))
    for k in sorted(h.files):
        if k == "module_file":
            continue
        same = h[k].shape == w[k].shape and (h[k] == w[k]).all() if h[k].dtype.kind != "U" else (h[k] == w[k]).all()
        check("HEAD==work " + k, bool(same), str(h[k].shape))


# ------------------------------------------------------------------ (b)(c)(e)
def rand_prev(B, ad, seed, scale=3.0):
    import torch
    g = torch.Generator().manual_seed(seed)
    p = torch.randn(B, ad + 1, generator=g) * scale
    p[:, ad] = (torch.rand(B, generator=g) > 0.5).float()
    return p


def test_bce(ds_off, ds_on):
    import numpy as np, torch
    print("\n=== (b) flag ON warm-started from canonical == canonical (bitwise, any prev) ===", flush=True)
    canon, _ = build(False, with_dataset=False)
    warm_start(canon)
    on, _ = build(True, with_dataset=False)
    miss, new = warm_start(on)
    check("only new keys missing at warm start", miss == new and len(new) == 4, str(miss))
    check("flag ON wrapper reads flag off model", on.prev_action_cond and not canon.prev_action_cond)
    n_new = sum(p.numel() for p in on.model.prev_action_mlp.parameters())
    print("    new params: {} ({} -> {} total)".format(
        n_new, sum(p.numel() for p in canon.parameters()), sum(p.numel() for p in on.parameters())))
    _, x, cond = batch_of(ds_off)
    B, ad = x.shape[0], on.action_dim
    ref = outputs(canon, x, cond)
    prevs = {"zeros_invalid": torch.zeros(B, ad + 1), "rand_s1": rand_prev(B, ad, 1, 1.0),
             "rand_s100": rand_prev(B, ad, 2, 100.0)}
    real = torch.as_tensor(np.stack([ds_on[i % len(ds_on)].prev_action for i in IDX]))
    prevs["dataset_prev"] = real
    for pn, pv in prevs.items():
        got = outputs(on, x, cond, pv)
        for k in ref:
            check("init identical [{}] {}".format(pn, k), torch.equal(ref[k], got[k]))

    print("\n=== (c) gradients reach the new params ===", flush=True)
    on.train()
    loader = torch.utils.data.DataLoader(ds_on, batch_size=16, shuffle=True,
                                         generator=torch.Generator().manual_seed(3))
    batch = next(iter(loader))
    check("DataLoader yields PrevCondBatch", type(batch).__name__ == "PrevCondBatch"
          and tuple(batch.prev_action.shape) == (16, ad + 1), str(tuple(batch.prev_action.shape)))
    on.zero_grad(set_to_none=True)
    torch.manual_seed(11)
    loss, _ = on.loss(*batch)              # exactly what Trainer does: self.model.loss(*batch)
    loss.backward()
    mlp = on.model.prev_action_mlp
    g_out = mlp[2].weight.grad
    check("grad on output layer weight nonzero", g_out is not None and g_out.abs().sum().item() > 0,
          "|g|={:.3e}".format(g_out.norm().item() if g_out is not None else float("nan")))
    check("grad on output layer bias nonzero", mlp[2].bias.grad.abs().sum().item() > 0)
    check("first layer grad zero at init (expected: zero output weight)",
          mlp[0].weight.grad is not None and mlp[0].weight.grad.abs().sum().item() == 0)
    opt = torch.optim.Adam(on.parameters(), lr=1e-3)
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.manual_seed(11)
    loss2, _ = on.loss(*batch)
    loss2.backward()
    check("first layer grad nonzero after one step", mlp[0].weight.grad.abs().sum().item() > 0,
          "|g|={:.3e}".format(mlp[0].weight.grad.norm().item()))
    on.eval()
    with torch.no_grad():
        xt = torch.randn(x.shape, generator=torch.Generator().manual_seed(5))
        t = torch.full((B,), 500.0)
        o1 = on.model(xt, cond, t, time_action=t, prev_action=prevs["rand_s1"])
        o2 = on.model(xt, cond, t, time_action=t, prev_action=prevs["zeros_invalid"])
    check("after a step output depends on prev_action", (o1 - o2).abs().max().item() > 0,
          "max|d|={:.3e}".format((o1 - o2).abs().max().item()))

    print("\n=== (e) conditional_sample with the flag ON ===", flush=True)
    pv = prevs["rand_s1"]
    s = on.conditional_sample(cond, n_steps=4, solver="euler", verbose=False, prev_action=pv)
    check("sample shape", tuple(s.trajectories.shape) == tuple(x.shape) and torch.isfinite(s.trajectories).all(),
          str(tuple(s.trajectories.shape)))
    check("sample keeps conditioning", torch.equal(s.trajectories[:, 0, ad:], cond[0])
          and torch.equal(s.trajectories[:, -1, ad:], cond[x.shape[1] - 1]))
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(9))
    sa = on.conditional_sample(cond, n_steps=4, noise=noise, verbose=False, prev_action=pv).trajectories
    sb = on.conditional_sample(cond, n_steps=4, noise=noise, verbose=False, prev_action=prevs["zeros_invalid"]).trajectories
    check("trained sample depends on prev_action", (sa - sb).abs().max().item() > 0)
    on.set_inference_path("P1_state_leads")
    torch.manual_seed(0)
    sp = on.conditional_sample(cond, n_steps=4, verbose=False, prev_action=pv).trajectories
    on.set_inference_path(None)
    check("non-diagonal UWM path works with prev", torch.isfinite(sp).all() and tuple(sp.shape) == tuple(x.shape))
    for name, fn in (("missing prev raises (flag on)", lambda: on.conditional_sample(cond, n_steps=1, verbose=False)),
                     ("prev on flag-off model raises", lambda: canon.conditional_sample(cond, n_steps=1, verbose=False, prev_action=pv)),
                     ("loss without prev raises (flag on)", lambda: on.loss(x, cond)),
                     ("bad prev shape raises", lambda: on.conditional_sample(cond, n_steps=1, verbose=False, prev_action=pv[:, :ad]))):
        try:
            fn(); ok = False
        except ValueError:
            ok = True
        check(name, ok)
    check("scope cleared after use", on._active_prev_action is None and canon._active_prev_action is None)


# ------------------------------------------------------------------ (d)
def test_d(ds_off, ds_on, corr_on):
    import numpy as np
    print("\n=== (d) dataset prev-action alignment ===", flush=True)
    ad = ds_on.action_dim
    rng = np.random.RandomState(0)
    pick = np.concatenate([rng.choice(len(ds_on), 3000, replace=False),
                           np.where(ds_on.indices[:, 1] == 0)[0][:200]])
    bad_prev = bad_same = bad_chain = n0 = 0
    for i in pick:
        p, s, _ = ds_on.indices[i]
        b_on, b_off = ds_on[i], ds_off[i]
        if not (np.array_equal(b_on.trajectories, b_off.trajectories)
                and all(np.array_equal(b_on.conditions[k], b_off.conditions[k]) for k in b_off.conditions)):
            bad_same += 1
        pv = b_on.prev_action
        if s > 0:
            ok = np.array_equal(pv[:ad], ds_on.fields.normed_actions[p, s - 1].astype(pv.dtype)) and pv[ad] == 1.0
            # previous window on the same path: its first (executed) action is our prev
            j = i - 1
            if not (tuple(ds_on.indices[j][:2]) == (p, s - 1)
                    and np.array_equal(ds_on[j].trajectories[0, :ad], pv[:ad])):
                bad_chain += 1
        else:
            n0 += 1
            ok = not pv.any()
        bad_prev += not ok
    check("prev == [normed_actions[path,start-1], 1] / zeros+invalid at start 0", bad_prev == 0,
          "{} windows ({} at start 0), {} bad".format(len(pick), n0, bad_prev))
    check("prev == first action of window (path, start-1)", bad_chain == 0, "{} bad".format(bad_chain))
    check("trajectories/conditions identical to flag-off dataset", bad_same == 0)
    check("flag-off dataset returns 2-field Batch", type(ds_off[0]).__name__ == "Batch")
    check("prev dtype float32 shape (ad+1,)", ds_on[5].prev_action.dtype == np.float32
          and ds_on[5].prev_action.shape == (ad + 1,))
    if corr_on is None:
        print("  (corrective buffer check skipped)")
        return
    ms = corr_on._max_start
    corr_eps = set(np.where(ms >= 0)[0].tolist())
    ci = [i for i in range(len(corr_on)) if corr_on.indices[i][0] in corr_eps]
    starts0 = [i for i in ci if corr_on.indices[i][1] == 0]
    later = [i for i in ci if corr_on.indices[i][1] > 0]
    ok0 = all(not corr_on[i].prev_action.any() for i in starts0)
    okl = all(np.array_equal(corr_on[i].prev_action[:ad],
                             corr_on.fields.normed_actions[corr_on.indices[i][0], corr_on.indices[i][1] - 1])
              and corr_on[i].prev_action[ad] == 1 for i in later[:2000])
    check("corrective: trigger-step windows (start 0) invalid", ok0 and len(starts0) > 0,
          "{} windows".format(len(starts0)))
    check("corrective: later teacher windows carry the stored teacher action", okl,
          "{} checked of {}".format(min(2000, len(later)), len(later)))
    frac = len(starts0) / max(len(ci), 1)
    print("    corrective windows: {} total, {:.1%} start at the trigger step (prev unavailable)".format(len(ci), frac))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe"); ap.add_argument("--root")
    ap.add_argument("--skip_corr", action="store_true")
    a = ap.parse_args()
    if a.probe:
        return probe_main(a.root, a.probe)
    assert os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", "run with CUDA_VISIBLE_DEVICES=''"
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        test_a(tmp)
    setup_path(os.path.join(ROOT, "diffuser"))
    _, ds_off = build(False)
    _, ds_on = build(True)
    test_d(ds_off, ds_on, None if a.skip_corr or not os.path.exists(os.path.join(ROOT, CORR))
           else _corr())
    test_bce(ds_off, ds_on)
    print("\n{} : {} failure(s) {}".format("ALL PASS" if not FAILS else "FAILED", len(FAILS), FAILS))
    return 1 if FAILS else 0


def _corr():
    sc = cfg("dataset_config")
    return sc._class(**dict(sc._dict, dataset_path=CORR, normalizer_dataset_path=ORIG, prev_action_cond=True))


if __name__ == "__main__":
    sys.exit(main() or 0)
