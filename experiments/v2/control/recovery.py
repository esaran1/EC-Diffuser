"""Recovery statistics computed identically for expert demonstrations and policy rollouts (CPU).
Inputs per episode: cube xy [T,n,2], rendered goal xy [n,2], EE xy [T,2] (all ground-truth simulator positions).
  * coverage/recoverability: P(cube ends within 4 cm | cube is d cm from its goal at step t), by (d bin, t bin)
  * adverse events: one-step increase of a cube's goal distance >= 4 cm. After the event: resulting distance,
    whether/when the cube returns within 4 cm, EE behaviour over the next 5 steps (approach to the cube's
    push point = 4 cm behind the cube on the goal->cube line), and episode outcome.
  * near-edge states: cube within 3 cm of the table edge."""
import numpy as np

TH = 0.04
DBINS = [0.04, 0.10, 0.15, 0.20, 0.30, 1.0]
TBINS = [0, 20, 40, 60, 80, 100]
HALF = (0.25, 0.30)


def _bin(v, edges):
    return int(np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2))


def stats(cubes, goals, ees, name):
    """cubes: list of [T,n,2]; goals: list of [n,2] (or [T,n,2]); ees: list of [T,2]."""
    nd, nt = len(DBINS) - 1, len(TBINS) - 1
    cnt = np.zeros((nd, nt)); ok = np.zeros((nd, nt))
    ev = []; edge_n = edge_ok = 0; ep_ok = []
    for c, g, e in zip(cubes, goals, ees):
        T, n = c.shape[:2]
        g = g if g.ndim == 3 else np.broadcast_to(g, (T,) + g.shape)
        dist = np.linalg.norm(c - g, axis=-1)                     # [T,n]
        fin_ok = dist[-1] <= TH; ep_ok.append(bool(fin_ok.all()))
        for t in range(T):
            for j in range(n):
                if dist[t, j] > DBINS[0]:
                    b, tb = _bin(dist[t, j], DBINS), _bin(t, TBINS)
                    cnt[b, tb] += 1; ok[b, tb] += fin_ok[j]
        near = (np.abs(c[..., 0]) > HALF[0] - 0.03) | (np.abs(c[..., 1]) > HALF[1] - 0.03)
        for j in range(n):
            if near[:, j].any():
                edge_n += 1; edge_ok += bool(fin_ok[j])
        inc = np.diff(dist, axis=0)                               # [T-1,n]
        for t, j in np.argwhere(inc >= 0.04):
            t1 = t + 1; after = dist[t1:, j]
            back = np.where(after <= TH)[0]
            push_pt = c[t1, j] + 0.04 * (c[t1, j] - g[t1, j]) / (np.linalg.norm(c[t1, j] - g[t1, j]) + 1e-9)
            k = min(T - 1, t1 + 5); emv = e[k] - e[t1]; want = push_pt - e[t1]
            ee_d = np.linalg.norm(e[t1:k + 1] - c[t1:k + 1, j], axis=-1)
            ev.append(dict(t=int(t1), jump=float(inc[t, j]), d_after=float(dist[t1, j]), recovered=len(back) > 0,
                           steps_to_recover=int(back[0]) if len(back) else -1, ep_solved=bool(fin_ok.all()),
                           cube_ok_end=bool(fin_ok[j]), max_d_after=float(after.max()),
                           ee_toward_pushpt_cos5=float(emv @ want / (np.linalg.norm(emv) * np.linalg.norm(want) + 1e-9)),
                           ee_reaches_cube_5=bool(ee_d.min() < 0.06),
                           progress_10=float(dist[t1, j] - dist[min(T - 1, t1 + 10), j]),
                           steps_left=int(T - t1)))
    P = np.where(cnt > 0, ok / np.maximum(cnt, 1), np.nan)
    out = dict(source=name, n_episodes=len(cubes), episode_success=float(np.mean(ep_ok)),
               dist_bins_m=DBINS, t_bins=TBINS,
               P_cube_solved_given_dist_t=[[None if np.isnan(x) else round(float(x), 3) for x in r] for r in P],
               n_given_dist_t=cnt.astype(int).tolist(),
               near_edge_cube_episodes=edge_n, near_edge_cube_solved=(edge_ok / edge_n) if edge_n else None,
               n_adverse_events=len(ev))
    if ev:
        E = {k: np.array([x[k] for x in ev]) for k in ev[0]}
        out["adverse"] = dict(
            d_after_quantiles=np.quantile(E["d_after"], [.25, .5, .75, .9]).round(3).tolist(),
            jump_quantiles=np.quantile(E["jump"], [.25, .5, .75, .9]).round(3).tolist(),
            t_quantiles=np.quantile(E["t"], [.25, .5, .75]).tolist(),
            frac_recovered=float(E["recovered"].mean()), frac_cube_ok_end=float(E["cube_ok_end"].mean()),
            steps_to_recover_median=float(np.median(E["steps_to_recover"][E["recovered"]])) if E["recovered"].any() else None,
            ee_toward_pushpt_cos5_median=float(np.median(E["ee_toward_pushpt_cos5"])),
            ee_reaches_cube_within5=float(E["ee_reaches_cube_5"].mean()),
            progress_10_median=float(np.median(E["progress_10"])),
            by_d_after=[dict(d_bin=[lo, hi], n=int(((E["d_after"] >= lo) & (E["d_after"] < hi)).sum()),
                             cube_ok_end=float(E["cube_ok_end"][(E["d_after"] >= lo) & (E["d_after"] < hi)].mean())
                             if ((E["d_after"] >= lo) & (E["d_after"] < hi)).any() else None)
                        for lo, hi in zip(DBINS[:-1], DBINS[1:])])
    return out, ev
