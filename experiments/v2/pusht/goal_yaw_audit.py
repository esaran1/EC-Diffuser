"""Goal-yaw shift audit for the full-pose PushT smoke collection (CPU only; reads existing files, no simulator).

Inputs : experiments/v2/pusht/data/smoke16/{fullpose_sidecar.npz, panda_push_replay_buffer_dlp.pkl}
Output : per-episode diagnostics (printed as JSON); merged into results/goal_yaw_audit.json by --write.

Per episode it reports the settled goal pose (sidecar goal_pose, from wrapper.goal_pos), the pre-settle sampled yaw
(sidecar goal_yaw_init_quat, from wrapper.goal_obs_dict = env.get_init_obj_state_dict()), the goal-scene EE row of
state_goals (the EE after get_random_goal's two "move back" steps, isaac_env_wrappers.py:453-466), its deviation from
the nominal unobstructed park pose, and the clearance between the T footprint and the straight EE sweep segment
EE_default -> EE_park (EE disc radius R_EE = 0.0245 m, fullpose_expert.py:47). The initial goal xy is NOT logged by
the collector, so clearance is evaluated at the settled xy with both the settled and the initial yaw.
Usage: python experiments/v2/pusht/goal_yaw_audit.py [--write]
"""
import json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from fullpose_metric import t_convex_parts, wrap_angle  # noqa: E402

DATA = os.path.join(HERE, "data", "smoke16")
EE_START = np.array([-0.002, 0.0])           # sidecar ee[:, 0] (episode start == franka default EE xy)
R_EE = 0.0245


def seg_dist(p, a, b):
    ab = b - a; t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def poly_seg_clearance(poly, a, b, n=200):
    """Min distance from segment a-b to a convex polygon (0 if they intersect); dense sampling is enough here."""
    best = np.inf
    for s in np.linspace(0, 1, n):
        p = a + s * (b - a)
        # inside test (CCW convex)
        e = np.roll(poly, -1, 0) - poly; r = p - poly
        if np.all(e[:, 0] * r[:, 1] - e[:, 1] * r[:, 0] >= 0):
            return 0.0
        for i in range(len(poly)):
            best = min(best, seg_dist(p, poly[i], poly[(i + 1) % len(poly)]))
    return best


def t_clearance(x, y, yaw, a, b):
    c, s = np.cos(yaw), np.sin(yaw); R = np.array([[c, -s], [s, c]])
    return min(poly_seg_clearance(P @ R.T + [x, y], a, b) for P in t_convex_parts())


def main(write=False):
    d = np.load(os.path.join(DATA, "fullpose_sidecar.npz"))
    buf = pickle.load(open(os.path.join(DATA, "panda_push_replay_buffer_dlp.pkl"), "rb"))
    sg = buf["state_goals"][:, 0]                         # (N, 2, 5): row 0 EE [x, y, aa_z], row 1 goal T
    gp, gi = d["goal_pose"][:, 0], d["goal_yaw_init_quat"][:, 0]
    shift = wrap_angle(gp[:, 2] - gi)
    shifted = np.abs(shift) > 1e-3
    ee_park = sg[:, 0, :3]
    nominal = np.median(ee_park[~shifted], 0)
    rows = []
    for e in range(len(gp)):
        park = ee_park[e, :2].astype(np.float64)
        rows.append(dict(
            episode=e, shifted=bool(shifted[e]), seed=int(d["seed"][e]),
            goal_settled_xy=gp[e, :2].round(4).tolist(), goal_yaw_settled=round(float(gp[e, 2]), 4),
            goal_yaw_init=round(float(gi[e]), 4), yaw_shift=round(float(shift[e]), 4),
            goal_state_row_matches_goal_pose=bool(np.allclose(sg[e, 1, :3], gp[e], atol=1e-4)),
            ee_park_xy_aa=ee_park[e].round(4).tolist(),
            ee_park_dev_from_nominal_m=round(float(np.linalg.norm(ee_park[e, :2] - nominal[:2])), 4),
            ee_park_aa_dev_from_nominal=round(float(ee_park[e, 2] - nominal[2]), 4),
            dist_goal_origin_to_ee_sweep_m=round(seg_dist(gp[e, :2], EE_START, park), 4),
            T_clear_of_sweep_settled_yaw_m=round(t_clearance(*gp[e], EE_START, park) - R_EE, 4),
            T_clear_of_sweep_init_yaw_settled_xy_m=round(t_clearance(gp[e, 0], gp[e, 1], gi[e], EE_START, park) - R_EE, 4),
            episode_t0_tilt=round(float(d["tilt"][e, 0, 0]), 4), episode_max_tilt=round(float(d["tilt"][e, :, 0].max()), 4),
            expert_fullpose_success_final=bool(d["fp_success_t"][e, -1]),
            final_pos_err=round(float(d["pos_err_t"][e, -1, 0]), 4), final_yaw_err=round(float(d["yaw_err_t"][e, -1, 0]), 4)))
    out = dict(nominal_ee_park=nominal.round(4).tolist(), ee_start=EE_START.tolist(), r_ee=R_EE,
               n_shifted=int(shifted.sum()),
               shifted_iff_ee_park_deviates=bool(np.all(shifted == np.array([r["ee_park_dev_from_nominal_m"] > 5e-4 or
                                                                             abs(r["ee_park_aa_dev_from_nominal"]) > 5e-3 for r in rows]))),
               rows=rows)
    print(json.dumps(out, indent=1))
    if write:
        p = os.path.join(HERE, "results", "goal_yaw_audit.json")
        res = json.load(open(p)) if os.path.exists(p) else {}
        res["per_episode_all"] = out
        json.dump(res, open(p, "w"), indent=1)
    return out


if __name__ == "__main__":
    main("--write" in sys.argv)
