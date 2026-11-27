"""CPU analysis of the full-pose PushT policy evaluation (gates_fp150_baseline.json) -> results/fp150_baseline.json.
Reuses expert_r1_check.analyse (same metrics as the expert validations) and adds the policy failure-mechanism rules
and difficult-start breakdowns registered in gates_fp150_baseline.json.
Usage: fp150_policy_analysis.py --headline data/fp150_eval_final_9990 [--curve 100000=data/... ...]"""
import argparse, json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import expert_r1_check as c  # noqa: E402
import fullpose_expert_r1 as r1  # noqa: E402
from goalfix_check import ee_to_T, wilson  # noqa: E402
from fullpose_metric import wrap_angle  # noqa: E402

OUT = os.path.join(HERE, "results", "fp150_baseline.json")
PHASES = ("POLICY", "PUSH")


def policy_mechanisms(D):
    d = np.load(os.path.join(D, "fullpose_sidecar.npz")); b = pickle.load(open(os.path.join(D, "panda_push_replay_buffer_dlp.pkl"), "rb"))
    A = b["actions"]; N, T = A.shape[:2]; ok = d["fp_success_t"][:, T]
    ee, po, gp = d["ee"], d["poses"][:, :, 0], d["goal_pose"][:, 0]
    pe = np.linalg.norm(po[..., :2] - gp[:, None, :2], axis=-1); ye = np.abs(wrap_angle(po[..., 2] - gp[:, None, 2]))
    e = np.maximum(pe / 0.02, ye / 0.3)
    cmd = A[..., :2] * 0.125; cn = np.linalg.norm(cmd, axis=-1); exe = ee[:, 1:] - ee[:, :-1]
    proj = (exe * cmd).sum(-1) / np.maximum(cn, 1e-9)
    tilt, zT = d["tilt"][..., 0], d["z"][..., 0]
    cls, rows = {}, []
    for i in np.where(~ok)[0]:
        a0 = T - 20
        dist50 = np.array([ee_to_T(ee[i, t], po[i, t, 0], po[i, t, 1], po[i, t, 2]) for t in range(T - 50, T)])
        big = cn[i, a0:T] >= 0.005
        if (tilt[i] > 0.1).any() or (zT[i] < 1.015).any():
            m = "tilt_or_offtable"
        elif (ee[i, a0:T, 0] < -0.18).mean() >= 0.5:
            m = "reachability"
        elif big.sum() and (proj[i, a0:T][big] < 0.3 * cn[i, a0:T][big]).mean() >= 0.5:
            m = "nonexecution"
        elif dist50.min() > 0.03:
            m = "no_contact"
        elif abs(e[i, T] - e[i, T - 20]) < 0.2 * e[i, T - 20]:
            m = "contact_stalled"
        else:
            m = "other"
        cls[m] = cls.get(m, 0) + 1
        rows.append(dict(ep=int(i), mech=m, pos_err=round(float(pe[i, T]), 4), yaw_err=round(float(ye[i, T]), 3),
                         e={t: round(float(e[i, t]), 2) for t in (0, 50, 100, 150)}, goal_xy=gp[i, :2].round(3).tolist()))
    st = po[:, 0]; base = np.array([r1.base_side_unreachable(x) for x in gp]); sx = st[:, 0] < -0.10
    k = lambda m: dict(n=int(m.sum()), success=float(ok[m].mean()) if m.any() else None, wilson95=wilson(int(ok[m].sum()), int(m.sum())))  # noqa: E731
    near_pos = pe[:, T] <= 0.02; near_yaw = ye[:, T] <= 0.3
    return dict(failure_mechanisms=cls, failures=rows,
                difficult=dict(base_side_goals=k(base), other_goals=k(~base), start_x_lt_m0p10=k(sx), start_x_ge_m0p10=k(~sx)),
                partial=dict(final_pos_ok_frac=float(near_pos.mean()), final_yaw_ok_frac=float(near_yaw.mean()),
                             pos_ok_but_yaw_fail=int((near_pos & ~near_yaw).sum()), yaw_ok_but_pos_fail=int((~near_pos & near_yaw).sum()),
                             final_pos_err_median_failed=float(np.median(pe[~ok, T])) if (~ok).any() else None,
                             final_yaw_err_median_failed=float(np.median(ye[~ok, T])) if (~ok).any() else None))


def one(D):
    D = os.path.join(HERE, D) if not os.path.isabs(D) else D
    o = c.analyse(D, PHASES); o.pop("phase_frac", None); o.pop("overshoot_push_steps", None); o.pop("gate_pass", None)
    o.pop("failure_mechanisms", None); o.pop("failures", None)
    o.update(policy_mechanisms(D))
    s = json.load(open(os.path.join(D, "summary.json")))
    o["policy_latency_ms"] = s.get("policy_latency_ms"); o["chunk_status"] = s.get("chunk_status"); o["eval_config"] = s.get("config")
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--headline", required=True); ap.add_argument("--curve", nargs="*", default=[])
    ap.add_argument("--out", default=OUT, help="default = the frozen baseline record; other experiments MUST pass their own")
    a = ap.parse_args(); out = a.out
    R = dict(preregistration="experiments/v2/pusht/gates_fp150_baseline.json", headline=one(a.headline),
             learning_curve_reported_only={kv.split("=")[0]: {k: v for k, v in one(kv.split("=")[1]).items()
                                                               if k in ("n", "success_150", "wilson95_150", "success_100", "final_pos_err", "final_yaw_err", "failure_mechanisms")}
                                           for kv in a.curve},
             expert_reference_unpaired=dict(r2_validation_9870=dict(success_150=0.859, n=128, wilson95=[0.7886, 0.9092]),
                                            r2_dataset_9900=dict(success_150=0.823, n=2000, wilson95=[0.8057, 0.8391]),
                                            note="expert success; NOT a policy result; different scenarios, PhysX not reproducible"))
    old = json.load(open(out)) if os.path.exists(out) else {}
    for k_ in ("notes", "gpu_h"):
        if k_ in old:
            R[k_] = old[k_]
    json.dump(R, open(out, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    h = R["headline"]
    for k_ in ("n", "success_150", "wilson95_150", "success_100", "final_pos_err", "final_yaw_err", "failure_mechanisms", "difficult", "partial",
               "success_by_tertile", "ineffective_commands", "policy_latency_ms", "episodes_with_tilt", "clamp_events"):
        print(k_, json.dumps(h.get(k_)))
    print("curve", json.dumps(R["learning_curve_reported_only"]))


if __name__ == "__main__":
    main()
