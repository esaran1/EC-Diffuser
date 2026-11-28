"""Causal-information and label-leakage audit for gates_fp150_relpose.json (CPU, before any training).
A1 inpainting: in training (_compute_flow_loss) and at inference (_conditional_sample) the particle parts of rows 0 and
   H-1 are the clean conditioning values (current scene, goal scene); actions of every row and particles of rows 1..H-2 are
   flow-generated. The aux token (row-0 action token) therefore sees the same information structure in both.
A2 labels: for 600 random windows, the AuxBatch trajectories / conditions equal the plain GoalDataset's exactly; the
   window's goal row is goals[p] (success) or observations[p, 149] (hindsight); the target equals the recomputation from
   sidecar poses[p, start] and the window's goal pose; the frozen DLP pose probe applied to the window's own row 0 and goal
   row reproduces the current / goal yaw used in the target (detects any index or goal mismatch).
A3 no leakage: the denoiser forward takes (x, cond, time) only; the aux head does not change the velocity output; with aux
   weight 0.0 the loss and every shared-parameter gradient equal those of the model without the head (same batch, noise,
   flow time); with 0.1 only the auxiliary term is added.
A4 warm start: the aux head parameters are declared new (warm_start_new_params); all other keys load strictly.
-> results/fp150_relpose_audit.json"""
import copy, json, os, pickle, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); ROOT = os.path.abspath(os.path.join(PT, "..", "..", ".."))
sys.path[:0] = [HERE, os.path.join(PT, "diag"), PT, os.path.join(ROOT, "diffuser"), ROOT]
os.environ["EC_LOAD_WEIGHTS_ONLY"] = "1"; torch.set_num_threads(16)
from fullpose_metric import wrap_angle  # noqa: E402
from orientation_probe_tf import Probe  # noqa: E402
from offline_rot_check import loader  # noqa: E402
OUT = os.path.join(PT, "results", "fp150_relpose_audit.json")


def main():
    R = {}; rs = np.random.RandomState(0)
    diff, nz = loader()("pusht_fp150/PushT_1C_dlp_adalnpint_H5_T4_seed42", "final")
    from diffuser.datasets.sequence import GoalDataset, AuxBatch
    from diffuser.models.pint import AdaLNPINTDenoiser
    from diffuser.models.flow_matching import ConditionalFlowMatching
    import diffuser.utils as utils
    pkl = os.path.join(PT, "data/fp150_r2_2000/panda_push_replay_buffer_dlp.pkl"); tp = os.path.join(PT, "data/fp150_r2_2000/relpose_targets.npz")
    kw = dict(dataset_path=pkl, horizon=5, max_path_length=150, max_n_episodes=5000, use_padding=True, normalizer="SafeLimitsNormalizer", particle_normalizer="ParticleLimitsNormalizer")
    d0 = GoalDataset(**kw); d1 = GoalDataset(**kw, aux_relpose_path=tp)
    Tz = np.load(tp); sc = np.load(os.path.join(PT, "data/fp150_r2_2000/fullpose_sidecar.npz")); po = sc["poses"][:, :, 0]
    ok = set(d1.successful_episode_idxes.tolist())
    probe = Probe(); probe.load_state_dict(torch.load(os.path.join(PT, "diag/orientation_probe_tf_current.pt"))); probe.eval()
    # ---- A2
    bad_eq = bad_goal = bad_tgt = 0; py_cur, py_goal, y_cur, y_goal = [], [], [], []
    for idx in rs.choice(len(d1), 600, replace=False):
        b0, b1 = d0[idx], d1[idx]; p, s, _ = d1.indices[idx]
        assert isinstance(b1, AuxBatch)
        bad_eq += int(not (np.array_equal(b0.trajectories, b1.trajectories) and all(np.array_equal(b0.conditions[k], b1.conditions[k]) for k in b0.conditions)))
        gref = d1.fields.normed_goals[p, 149] if p in ok else d1.fields.normed_observations[p, 149]
        bad_goal += int(not np.allclose(b1.trajectories[-1, d1.action_dim:], gref))
        gpose = sc["goal_pose"][p, 0] if p in ok else po[p, 149]; c = po[p, s]; dy = wrap_angle(gpose[2] - c[2])
        raw = np.array([np.cos(dy), np.sin(dy), gpose[0] - c[0], gpose[1] - c[1]]); bad_tgt += int(not np.allclose((raw - Tz["mean"]) / Tz["std"], b1.aux_target, atol=1e-4))
        row0 = nz.unnormalize(b1.conditions[0][None], "observations").reshape(40, 10); grow = nz.unnormalize(b1.conditions[4][None], "observations").reshape(40, 10)
        with torch.no_grad():
            P = probe(torch.from_numpy(np.stack([row0, grow]).astype(np.float32))).numpy()
        py_cur.append(np.arctan2(P[0, 1], P[0, 0])); py_goal.append(np.arctan2(P[1, 1], P[1, 0])); y_cur.append(c[2]); y_goal.append(gpose[2])
    ec, eg = np.abs(wrap_angle(np.array(py_cur) - np.array(y_cur))), np.abs(wrap_angle(np.array(py_goal) - np.array(y_goal)))
    R["A2_labels"] = dict(n_windows=600, batches_identical_to_plain_dataset_bad=bad_eq, goal_row_is_assigned_goal_bad=bad_goal, target_recompute_bad=bad_tgt,
                          probe_vs_target_current_yaw_median_rad=float(np.median(ec)), probe_vs_target_goal_yaw_median_rad=float(np.median(eg)),
                          probe_vs_target_goal_yaw_frac_lt_0p3=float((eg < 0.3).mean()), passed=bool(bad_eq == 0 and bad_goal == 0 and bad_tgt == 0 and np.median(eg) < 0.1 and np.median(ec) < 0.1))
    print("A2", R["A2_labels"], flush=True)
    # ---- models: baseline (no head) and the same weights with the head
    base = diff.model; mcfg = utils.serialization.load_config("data", "panda_push", "pusht_fp150/PushT_1C_dlp_adalnpint_H5_T4_seed42", "model_config.pkl")
    kwm = {k: v for k, v in mcfg._dict.items()}
    torch.manual_seed(123); aux_m = AdaLNPINTDenoiser(**kwm, aux_relpose_dim=4)
    miss, unexp = aux_m.load_state_dict(base.state_dict(), strict=False)
    R["A4_warm_start"] = dict(missing=sorted(miss), unexpected=list(unexp), declared_new=list(aux_m.warm_start_new_params),
                              passed=bool(set(miss) == set(aux_m.warm_start_new_params) and not unexp))
    dcfg = utils.serialization.load_config("data", "panda_push", "pusht_fp150/PushT_1C_dlp_adalnpint_H5_T4_seed42", "diffusion_config.pkl")
    kwd = {k: v for k, v in dcfg._dict.items()}
    W0 = ConditionalFlowMatching(copy.deepcopy(base), **kwd)                     # no head, aux None (canonical path)
    W1 = ConditionalFlowMatching(copy.deepcopy(aux_m), **kwd, aux_relpose_weight=0.0)
    W2 = ConditionalFlowMatching(copy.deepcopy(aux_m), **kwd, aux_relpose_weight=0.1)
    for W in (W0, W1, W2):
        W.loss_weight_matrix = diff.loss_weight_matrix.clone()
    idx = rs.choice(len(d1), 32, replace=False); bs = [d1[i] for i in idx]
    x = torch.from_numpy(np.stack([b.trajectories for b in bs])); cond = {k: torch.from_numpy(np.stack([b.conditions[k] for b in bs])) for k in bs[0].conditions}
    tgt = torch.from_numpy(np.stack([b.aux_target for b in bs]))
    # ---- A1 inpainting (training and inference)
    torch.manual_seed(5); _, _, det = W0._compute_flow_loss(x, cond, return_details=True); xt = det["xt"]; ad = W0.action_dim
    a1_train = dict(row0_particles_clean=bool(torch.equal(xt[:, 0, ad:], x[:, 0, ad:])), goal_row_particles_clean=bool(torch.equal(xt[:, 4, ad:], x[:, 4, ad:])),
                    rows1to3_particles_noisy=bool(not torch.allclose(xt[:, 1:4, ad:], x[:, 1:4, ad:])), actions_noisy=bool(not torch.allclose(xt[:, :, :ad], x[:, :, :ad])))
    with torch.no_grad():
        smp = W0.conditional_sample(cond, n_steps=4, sort_by_value=False, return_chain=True, verbose=False)
    ch = smp.chains
    a1_inf = dict(row0_and_goal_rows_equal_conditions_every_step=bool(all(torch.equal(ch[:, k, 0, ad:], cond[0]) and torch.equal(ch[:, k, 4, ad:], cond[4]) for k in range(ch.shape[1]))))
    R["A1_inpainting"] = dict(train=a1_train, inference=a1_inf, passed=bool(all(a1_train.values()) and all(a1_inf.values())))
    print("A1", R["A1_inpainting"], flush=True)
    # ---- A3 leakage / equivalence
    import inspect
    sig = list(inspect.signature(AdaLNPINTDenoiser.forward).parameters)
    t = torch.full((32,), 0.37) * 1000.0
    with torch.no_grad():
        o0 = W0.model(xt, cond, t); o1 = W1.model(xt, cond, t)
    def grads(W):
        W.zero_grad(); torch.manual_seed(77); l, info = W.loss(x, cond, tgt) if W.aux_relpose_weight is not None else W.loss(x, cond); l.backward()
        return float(l), {n: p_.grad.clone() for n, p_ in W.model.named_parameters() if p_.grad is not None}, info
    l0, g0, _ = grads(W0); l1, g1, i1 = grads(W1); l2, g2, i2 = grads(W2)
    shared = [n for n in g0]
    R["A3_leakage_equivalence"] = dict(forward_signature=sig, forward_output_identical_with_head=bool(torch.equal(o0, o1)),
                                       weight0_loss_equal=bool(l0 == l1), weight0_shared_grads_identical=bool(all(torch.equal(g0[n], g1[n]) for n in shared)),
                                       weight0_head_grad_zero=bool(all(float(g1[n].abs().max()) == 0.0 for n in g1 if n.startswith("aux_relpose_head"))),
                                       weight01_loss_minus_flow=float(l2 - l0), weight01_aux_term=float(0.1 * i2["aux_relpose_loss"]),
                                       aux_components_at_init=[float(i2[f"aux_relpose_c{j}"]) for j in range(4)],
                                       aux_target_never_input="aux_target enters only ConditionalFlowMatching.loss after the forward pass; the dataset's trajectories/conditions are identical to the plain dataset (A2)")
    R["A3_leakage_equivalence"]["passed"] = bool(R["A3_leakage_equivalence"]["forward_output_identical_with_head"] and R["A3_leakage_equivalence"]["weight0_loss_equal"]
                                                 and R["A3_leakage_equivalence"]["weight0_shared_grads_identical"] and R["A3_leakage_equivalence"]["weight0_head_grad_zero"]
                                                 and abs(R["A3_leakage_equivalence"]["weight01_loss_minus_flow"] - R["A3_leakage_equivalence"]["weight01_aux_term"]) < 1e-5)
    print("A3", R["A3_leakage_equivalence"], flush=True)
    R["all_passed"] = bool(all(R[k]["passed"] for k in ("A1_inpainting", "A2_labels", "A3_leakage_equivalence", "A4_warm_start")))
    json.dump(R, open(OUT, "w"), indent=1); print("ALL", R["all_passed"])


if __name__ == "__main__":
    main()
