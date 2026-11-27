"""CPU development analysis for fullpose_expert_r1 (gates_expert_r1.json) from the EXISTING gate runs only
(data/goalfix_gate128 = seed 9200, T=100; data/goalfix2_gate128_fp150 = seed 9700, T=150; original expert).
Per step: commanded EE displacement (action * 0.125 * 0.87), executed displacement (EE xy t -> t+1), EE-to-T
footprint distance; EE z (9700 run only); a_z range of the original 1T demos. -> results/expert_r1_dev.json"""
import json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..")); sys.path.insert(0, HERE)
from goalfix_check import ee_to_T  # noqa: E402


def main():
    EE, CMD, EXE, DST, EZ = [], [], [], [], []
    for D in ("data/goalfix_gate128", "data/goalfix2_gate128_fp150"):
        d = np.load(os.path.join(HERE, D, "fullpose_sidecar.npz")); b = pickle.load(open(os.path.join(HERE, D, "panda_push_replay_buffer_dlp.pkl"), "rb"))
        A = b["actions"][..., :2] * 0.125 * 0.87; ee = d["ee"]; po = d["poses"][:, :, 0]; N, T = A.shape[:2]
        dist = np.array([[ee_to_T(ee[i, t], po[i, t, 0], po[i, t, 1], po[i, t, 2]) for t in range(T)] for i in range(N)])
        EE.append(ee[:, :-1].reshape(-1, 2)); CMD.append(A.reshape(-1, 2)); EXE.append((ee[:, 1:] - ee[:, :-1]).reshape(-1, 2)); DST.append(dist.reshape(-1))
        if "ee_z" in d.files:
            EZ.append(np.c_[d["ee_z"][:, :-1].reshape(-1), dist.reshape(-1)])
    EE, CMD, EXE, DST, EZ = map(np.concatenate, (EE, CMD, EXE, DST, EZ))
    free = DST > 0.03; out = dict(source=["data/goalfix_gate128 (seed 9200)", "data/goalfix2_gate128_fp150 (seed 9700)"], n_steps=int(len(EE)))
    edges = [-0.30, -0.25, -0.21, -0.19, -0.17, -0.15, -0.10, 0.0, 0.10, 0.15, 0.19, 0.25, 0.30]
    ws = {}
    for ax, nm in ((0, "x"), (1, "y")):
        for sg, s in ((-1, "-"), (1, "+")):
            sel = free & (sg * CMD[:, ax] > 0.01); rows = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = sel & (EE[:, ax] >= lo) & (EE[:, ax] < hi)
                if m.sum() >= 5:
                    rows.append(dict(ee_range=[lo, hi], n=int(m.sum()), exec_ratio_median=round(float(np.median(EXE[m, ax] / CMD[m, ax])), 3)))
            ws["cmd_" + s + nm] = rows
    out["workspace_free_space_exec_ratio_by_ee_position"] = ws
    c = np.linalg.norm(CMD, axis=1); e = np.linalg.norm(EXE, axis=1); proj = (EXE * CMD).sum(1) / np.maximum(c, 1e-9); near = DST < 0.03
    bins = []
    for lo, hi in ((0.002, 0.006), (0.006, 0.010), (0.010, 0.015), (0.015, 0.025), (0.025, 0.040), (0.040, 0.070), (0.070, 0.2)):
        s = near & (c >= lo) & (c < hi)
        if s.sum():
            bins.append(dict(cmd_mm=[lo * 1e3, hi * 1e3], n_near_T=int(s.sum()), exec_ratio_median=round(float(np.median(proj[s] / c[s])), 3),
                             frac_exec_below_0p5mm=round(float(np.mean(e[s] < 5e-4)), 3)))
    out["push_effectiveness_near_T_by_command"] = bins
    out["ee_z_9700"] = dict(all_q01_q10_q50_q90_q99=np.percentile(EZ[:, 0], [1, 10, 50, 90, 99]).round(4).tolist(),
                            near_T_q01_q10_q50_q90=np.percentile(EZ[EZ[:, 1] < 0.03, 0], [1, 10, 50, 90]).round(4).tolist(),
                            note="fingertip boxes centred at the grip site, half height 6.5 mm; T top about 1.055 m; OSC z limits [1.045, 1.060]")
    dm = pickle.load(open(os.path.join(ROOT, "ecdiffuser-data/push_t/1T/panda_push_replay_buffer_dlp.pkl"), "rb"))["actions"][..., 2]
    out["demo_1T_a_z_quantiles_0_1_5_50_95_99_100"] = np.percentile(dm, [0, 1, 5, 50, 95, 99, 100]).round(3).tolist()
    json.dump(out, open(os.path.join(HERE, "results", "expert_r1_dev.json"), "w"), indent=1)
    print(json.dumps(out["push_effectiveness_near_T_by_command"]), out["ee_z_9700"], out["demo_1T_a_z_quantiles_0_1_5_50_95_99_100"])


if __name__ == "__main__":
    main()
