"""CPU action-feasibility analysis (pre-registered: feasibility/gates_actfeas.json). Existing logs only; no GPU.
Can inference-time information (DLP observation, observed motion history, own past commands) predict
  T1 non-executing commands, T2 reduced hand motion under contact, T3 transitions toward unreachable object states,
beyond simple (privileged) geometric baselines?  Episode-grouped CV; causal inputs; privileged state used for labels,
the reference baselines G/Gh and the probe-training targets (disjoint probe episodes) only.
Usage: <adp python> action_feasibility.py [pandapush|pusht|all] -> results/action_feasibility.json"""
import glob, json, os, pickle, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGB, HistGradientBoostingRegressor as HGBR
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(V2, "corrective"), os.path.join(V2, "pusht")]
RC = os.path.join(V2, "results/corrective"); RES = os.path.join(V2, "results/action_feasibility.json")
XMIN, D_PRE, OTHER, SOLVED = -0.17, 0.04, 0.046, 0.04
REACH = np.array([0.2675, 0.3175]); TABLE = np.array([0.25, 0.30]); ANG = np.radians([0, 10, -10, 20, -20, 30, -30, 40, -40, 50, -50, 60, -60])
SCALE, MIN_CMD, NONEXEC = 0.125, 0.005, 0.3
HP = dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=0.0, early_stopping=True, validation_fraction=0.1, random_state=0)
NB = 1000
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- encodings (inference-time information only)
def enc(obs, nview):
    """obs [..., P, 10] (x, y, sx, sy, depth, f1..f4, transp) -> permutation-invariant grid encoding per view."""
    sh = obs.shape[:-2]; P = obs.shape[-2]; o = obs.reshape(-1, P, 10); out = []
    for v in range(nview):
        q = o[:, v * P // nview:(v + 1) * P // nview]; w = q[..., 9]
        for G, cols in ((8, []), (4, [4, 5, 6, 7, 8])):
            ix = np.clip(((q[..., 0] + 1.1) / 2.2 * G).astype(int), 0, G - 1); iy = np.clip(((q[..., 1] + 1.1) / 2.2 * G).astype(int), 0, G - 1)
            cell = ix * G + iy; n = len(q); occ = np.zeros((n, G * G), np.float32)
            np.add.at(occ, (np.repeat(np.arange(n), q.shape[1]), cell.ravel()), w.ravel())
            if not cols:
                out.append(occ); continue
            for c in cols:
                s = np.zeros((n, G * G), np.float32); np.add.at(s, (np.repeat(np.arange(n), q.shape[1]), cell.ravel()), (w * q[..., c]).ravel())
                out.append(s / np.maximum(occ, 1e-3))
    return np.concatenate(out, -1).reshape(*sh, -1)


def lagged(x, k):
    """x [E, T, d] -> x shifted by k along T (zero-padded at the start)."""
    y = np.zeros_like(x); y[:, k:] = x[:, :-k]; return y


def build(task, ep):
    """ep: dict with obs [E,T,P,10], act [E,T,3], ee [E,T+1,2], probe ee^ [E,T,2], geo [E,T,g]; returns feature blocks [E,T,*]."""
    E, T = ep["act"].shape[:2]; a = np.clip(ep["act"], -1, 1).astype(np.float32); cmd = SCALE * a[..., :2]
    cm = np.linalg.norm(cmd, axis=-1, keepdims=True)
    C = np.concatenate([a, cm], -1)
    vis = ep["enc"]; d1 = vis - lagged(vis, 1); d1[:, 0] = 0; d2 = lagged(d1, 1)
    eh = ep["ehat"]; m1 = eh - lagged(eh, 1); m1[:, 0] = 0; m2 = lagged(m1, 1)
    valid = np.stack([(np.arange(T) >= k).astype(np.float32) for k in (1, 2, 3)], -1)[None].repeat(E, 0)
    ah = np.concatenate([lagged(a, 1), lagged(a, 2), lagged(a, 3), valid], -1)
    pc1 = lagged(cmd, 1); pc2 = lagged(cmd, 2)                         # previous commands, executed motion observed at t
    r_obs1 = (m1 * pc1).sum(-1) / np.maximum((pc1 ** 2).sum(-1), 1e-6); r_obs2 = (m2 * pc2).sum(-1) / np.maximum((pc2 ** 2).sum(-1), 1e-6)
    ex = ep["exec_full"]                                               # TRUE executed ratio of a_t (label source)
    r_true1 = lagged(ex[..., None], 1)[..., 0]; r_true2 = lagged(ex[..., None], 2)[..., 0]
    clipr = lambda r: np.clip(np.nan_to_num(r), -2, 3)[..., None]
    return dict(C=C, vis=vis, mot=np.concatenate([d1, d2, eh, m1, m2], -1), ah=ah,
                ahm=np.concatenate([clipr(r_obs1), clipr(r_obs2)], -1), geo=ep["geo"], gh=np.concatenate([clipr(r_true1), clipr(r_true2)], -1))


FSETS = {"C": ["C"], "V": ["C", "vis"], "VM": ["C", "vis", "mot"], "VA": ["C", "vis", "ah"], "VMA": ["C", "vis", "mot", "ah", "ahm"],
         "G": ["C", "geo"], "Gh": ["C", "geo", "gh"]}


# ---------------------------------------------------------------- PandaPush
def contact_vec(c, g, others):
    """vectorised prevention_feasibility.contact(...)[0]; c, g [N,2], others [N,K,2] -> recoverable [N]"""
    d = g - c; nd = np.linalg.norm(d, axis=-1); u = d / np.maximum(nd, 1e-9)[:, None]; ok = np.zeros(len(c), bool)
    for a in ANG:
        ca, sa = np.cos(a), np.sin(a); v = np.stack([ca * u[:, 0] - sa * u[:, 1], sa * u[:, 0] + ca * u[:, 1]], -1); P = c - v * D_PRE
        good = (P[:, 0] >= XMIN) & np.all(np.abs(P) <= REACH - 0.003, -1) & np.all(np.abs(c + v * 0.03) <= TABLE - 0.015, -1)
        for k in range(others.shape[1]):
            good &= np.linalg.norm(P - others[:, k], axis=-1) >= OTHER
        ok |= good
    return ok | (nd <= SOLVED)


def pp_load(pattern):
    fs = sorted(glob.glob(os.path.join(RC, pattern)))
    out = []
    for f in fs:
        Z = np.load(f); assert np.all(Z["mode"] == 0), f
        out.append(dict(file=os.path.basename(f), set=os.path.basename(f).split("_")[1], obs=Z["obs"][:, :100], act=Z["actions"], st=Z["states"].astype(np.float64),
                        gr=Z["goal_rendered"].astype(np.float64), succ=Z["success"].astype(bool)))
    return out


def pp_episode_arrays(D):
    st, gr = D["st"], D["gr"]; E, T1 = st.shape[:2]; T = T1 - 1; ee = st[:, :, 0]; cubes = st[:, :, 1:]
    cmd = SCALE * np.clip(D["act"][..., :2], -1, 1); disp = ee[:, 1:] - ee[:, :-1]
    ex = (disp * cmd).sum(-1) / np.maximum((cmd ** 2).sum(-1), 1e-9)
    on = np.all(np.abs(cubes) <= TABLE, -1)                                             # [E,T+1,3]
    dist = np.linalg.norm(cubes - ee[:, :, None], axis=-1); dist_on = np.where(on, dist, 9.0)
    near = dist_on[:, :-1].min(-1) < 0.06
    solved = np.linalg.norm(cubes - gr[:, None], axis=-1) <= SOLVED
    rec = np.zeros((E, T1, 3), bool)
    for j in range(3):
        oth = [k for k in range(3) if k != j]
        rec[:, :, j] = contact_vec(cubes[:, :, j].reshape(-1, 2), np.repeat(gr[:, None, j], T1, 1).reshape(-1, 2),
                                   cubes[:, :, oth].reshape(-1, 2, 2)).reshape(E, T1)
    bad = ~rec & on & ~solved                                                           # unrecoverable, unsolved, on table
    stay = np.zeros_like(bad)                                                           # bad for >= 5 consecutive steps (or to the end)
    for t in range(T1):
        stay[:, t] = bad[:, t:min(t + 5, T1)].all(1)
    entry = stay & ~np.concatenate([np.zeros((E, 1, 3), bool), bad[:, :-1]], 1)         # onset of a persistent unrecoverable stretch
    risk_pop = ~(bad[:, :-1].any(-1))                                                   # every unsolved on-table cube recoverable at t
    t3 = np.zeros((E, T), bool)
    for t in range(T):
        t3[:, t] = entry[:, t + 1:min(t + 11, T1)].any((1, 2))
    # privileged geometry reference (sorted by distance to the EE)
    rel = cubes[:, :-1] - ee[:, :-1, None]; order = np.argsort(dist_on[:, :-1], -1)
    rel_s = np.take_along_axis(rel, order[..., None], 2).reshape(E, T, 6)
    nd = np.take_along_axis(dist_on[:, :-1], order, -1)[..., :1]
    cn = np.take_along_axis(rel, order[..., :1, None], 2)[:, :, 0]
    cosn = ((cmd * cn).sum(-1) / np.maximum(np.linalg.norm(cmd, axis=-1) * np.linalg.norm(cn, axis=-1), 1e-9))[..., None]
    geo = np.concatenate([ee[:, :-1], rel_s, nd, cosn, (ee[:, :-1, 0:1] + cmd[..., 0:1])], -1).astype(np.float32)
    entries = [(e, int(t), int(j)) for e, t, j in zip(*np.nonzero(entry))]
    return dict(ee=ee, exec_full=ex.astype(np.float32), cm=np.linalg.norm(cmd, axis=-1), near=near, t3=t3, t3pop=risk_pop, geo=geo, entries=entries,
                cosn=cosn[..., 0], cmdx=cmd[..., 0], succ=D["succ"])


# ---------------------------------------------------------------- PushT
def pt_load(d, r1):
    B = pickle.load(open(os.path.join(V2, "pusht/data", d, "panda_push_replay_buffer_dlp.pkl"), "rb"))
    S = np.load(os.path.join(V2, "pusht/data", d, "fullpose_sidecar.npz"), allow_pickle=True)
    return dict(file=d, set=d, obs=B["observations"], act=B["actions"], ee=S["ee"], poses=S["poses"][:, :, 0], phase=S["phase"],
                succ=S["fp_success_t"][:, -1].astype(bool), r1=r1)


def pt_episode_arrays(D):
    import fullpose_expert as fe
    ee, P = D["ee"].astype(np.float64), D["poses"].astype(np.float64); E, T1 = ee.shape[:2]; T = T1 - 1
    cmd = SCALE * np.clip(D["act"][..., :2], -1, 1); disp = ee[:, 1:] - ee[:, :-1]
    ex = (disp * cmd).sum(-1) / np.maximum((cmd ** 2).sum(-1), 1e-9)

    def body(q, pose):
        d = q - pose[..., :2]; c, s = np.cos(-pose[..., 2]), np.sin(-pose[..., 2])
        return np.stack([c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1]], -1)
    sdf = fe.sdf_body(body(ee[:, :-1], P[:, :-1])); sdf_end = fe.sdf_body(body(ee[:, :-1] + cmd, P[:, :-1]))
    near = sdf < 0.03
    rel = P[:, :-1, :2] - ee[:, :-1]
    cosn = ((cmd * rel).sum(-1) / np.maximum(np.linalg.norm(cmd, axis=-1) * np.linalg.norm(rel, axis=-1), 1e-9))
    geo = np.concatenate([ee[:, :-1], rel, np.sin(P[:, :-1, 2:3]), np.cos(P[:, :-1, 2:3]), sdf[..., None], sdf_end[..., None], cosn[..., None],
                          ee[:, :-1, 0:1] + cmd[..., 0:1]], -1).astype(np.float32)
    t3 = np.zeros((E, T), bool); pop = np.ones((E, T), bool); entries = []
    if D["r1"]:
        un = D["phase"] == 5; onset = un & ~np.concatenate([np.zeros((E, 1), bool), un[:, :-1]], 1); pop = ~un
        for t in range(T):
            t3[:, t] = onset[:, t + 1:min(t + 11, T)].any(1)
        entries = [(e, int(t), 0) for e, t in zip(*np.nonzero(onset))]
    return dict(ee=ee, exec_full=ex.astype(np.float32), cm=np.linalg.norm(cmd, axis=-1), near=near, t3=t3, t3pop=pop, geo=geo, entries=entries,
                cosn=cosn, cmdx=cmd[..., 0], succ=D["succ"])


# ---------------------------------------------------------------- probe (obs -> EE xy), trained on disjoint episodes only
def fit_probe(P_enc, P_ee):
    X = P_enc.reshape(-1, P_enc.shape[-1]); Y = P_ee.reshape(-1, 2)
    idx = np.random.RandomState(0).permutation(len(X))[:150000]
    return [HGBR(max_iter=300, learning_rate=0.08, random_state=0).fit(X[idx], Y[idx, k]) for k in range(2)]


def apply_probe(pr, enc_):
    X = enc_.reshape(-1, enc_.shape[-1]); return np.stack([m.predict(X) for m in pr], -1).reshape(*enc_.shape[:-1], 2).astype(np.float32)


# ---------------------------------------------------------------- evaluation helpers
def auc_fast(y, p):
    from scipy.stats import rankdata
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def boot_auc(y, preds, groups, pairs, nb=NB):
    """cluster bootstrap over groups: AUROC CIs per model and of differences (pairs)."""
    ug, inv = np.unique(groups, return_inverse=True); rows = [np.nonzero(inv == g)[0] for g in range(len(ug))]
    rng = np.random.RandomState(7); A = {k: [] for k in preds}; Dd = {p: [] for p in pairs}
    from scipy.stats import rankdata
    for _ in range(nb):
        idx = np.concatenate([rows[g] for g in rng.randint(0, len(ug), len(ug))]); yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        v = {}
        for k, p in preds.items():
            rr = rankdata(p[idx]); n1 = yy.sum(); v[k] = (rr[yy].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1)); A[k].append(v[k])
        for a, b in pairs:
            Dd[(a, b)].append(v[a] - v[b])
    q = lambda L: [round(float(np.quantile(L, .05)), 4), round(float(np.quantile(L, .95)), 4)]
    return {k: q(L) for k, L in A.items()}, {"%s-%s" % p: q(L) for p, L in Dd.items()}


def stack(blocks, names, mask):
    return np.concatenate([blocks[n][mask] for n in names], -1).astype(np.float32)


def cv_predict(blocks, mask, y, groups, fsets, folds=5):
    out = {}
    gkf = GroupKFold(n_splits=folds)
    for name, bl in fsets.items():
        X = stack(blocks, bl, mask); p = np.zeros(len(y)); t0 = time.time()
        for tr, te in gkf.split(X, y, groups):
            m = HGB(**HP).fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
        out[name] = p; log("   ", name, X.shape, "AUROC %.4f" % auc_fast(y, p), "%.0fs" % (time.time() - t0))
    # simple geometric rule: logistic regression on the G block
    X = stack(blocks, FSETS["G"], mask); X = (X - X.mean(0)) / (X.std(0) + 1e-6); p = np.zeros(len(y))
    for tr, te in gkf.split(X, y, groups):
        p[te] = LogisticRegression(max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    out["G_logreg"] = p
    return out


def shift_predict(blocks, mtr, mte, ytr, yte, names=("VM", "VMA", "G", "Gh")):
    r = {}
    for n in names:
        m = HGB(**HP).fit(stack(blocks, FSETS[n], mtr), ytr); r[n] = round(float(auc_fast(yte, m.predict_proba(stack(blocks, FSETS[n], mte))[:, 1])), 4)
    return r


def summarize(y, preds, groups):
    pairs = [("VMA", "VM"), ("VM", "V"), ("VA", "V"), ("V", "C"), ("VMA", "G"), ("Gh", "G"), ("VMA", "Gh"), ("G", "G_logreg")]
    ci, dci = boot_auc(y, preds, groups, pairs)
    return dict(n=int(len(y)), base_rate=round(float(y.mean()), 4), n_groups=int(len(np.unique(groups))),
                auroc={k: round(float(auc_fast(y, p)), 4) for k, p in preds.items()}, auroc_ci90=ci,
                auprc={k: round(float(average_precision_score(y, p)), 4) for k, p in preds.items()},
                diff={"%s-%s" % (a, b): round(float(auc_fast(y, preds[a]) - auc_fast(y, preds[b])), 4) for a, b in pairs}, diff_ci90=dci)


def relevance(lab, pop, succ):
    """per-step positive rate in failed vs successful episodes (population steps)."""
    fail = ~succ
    rf = lab[fail][pop[fail]].mean() if pop[fail].any() else np.nan; rs = lab[succ][pop[succ]].mean() if pop[succ].any() else np.nan
    return dict(rate_failed=round(float(rf), 4), rate_success=round(float(rs), 4), ratio=round(float(rf / max(rs, 1e-9)), 2),
                n_failed_eps=int(fail.sum()), n_success_eps=int(succ.sum()))


def alternatives(A, mask, p, y):
    """top-decile predicted-risk states: executed ratio by command direction class (observational)."""
    thr = np.quantile(p, 0.9); top = p >= thr; ex = A["exec_full"][mask]; cosn = A["cosn"][mask]; cx = A["cmdx"][mask]
    cls = np.where(cosn > 0.5, "toward_obj", np.where(cosn < -0.5, "away_obj", "tangential"))
    cls = np.char.add(cls, np.where(cx < 0, "/-x", "/+x"))
    out = {"flagged_nonexec_median_exec": round(float(np.median(ex[top & y])), 3) if (top & y).any() else None, "n_top": int(top.sum()),
           "top_decile_precision": round(float(y[top].mean()), 3), "classes": {}}
    for c in np.unique(cls):
        s = top & (cls == c)
        out["classes"][str(c)] = dict(n=int(s.sum()), median_exec=round(float(np.median(ex[s])), 3) if s.any() else None,
                                      frac_nonexec=round(float(y[s].mean()), 3) if s.any() else None)
    ok = [c for c, v in out["classes"].items() if v["n"] >= 50 and v["median_exec"] is not None and v["median_exec"] >= 0.6]
    out["alternative_classes_exec_ge_0.6"] = ok
    out["criterion_b"] = bool(ok) and out["flagged_nonexec_median_exec"] is not None and out["flagged_nonexec_median_exec"] < 0.3
    return out


def t3_actionability(p, mask, A, E, T):
    """entry-level recall / alarm precision / lead / alarms per episode at the threshold with recall >= 0.5."""
    P = np.full((E, T), -1.0); P[mask] = p; ents = A["entries"]; lab = A["t3"]
    res = None
    for thr in np.quantile(p, np.linspace(0.995, 0.5, 100)):
        al = P >= thr; det, lead = 0, []
        for e, t, _ in ents:
            w = al[e, max(0, t - 10):t]
            if w.any():
                det += 1; lead.append(len(w) - int(np.argmax(w)))
        rec = det / max(len(ents), 1)
        if rec >= 0.5:
            onsets = (al & ~np.concatenate([np.zeros((E, 1), bool), al[:, :-1]], 1)).sum()
            res = dict(threshold=round(float(thr), 4), entry_recall=round(rec, 3), alarm_precision=round(float(lab[al & mask].mean()), 3),
                       median_lead_steps=float(np.median(lead)), alarms_per_episode=round(float(onsets / E), 3), n_entries=len(ents))
            break
    if res:
        res["criterion"] = res["alarm_precision"] >= 0.3 and res["median_lead_steps"] >= 3 and res["alarms_per_episode"] <= 1
    return res


def run_task(task, sets, probe_sets, shift):
    log("==", task)
    nview = 2
    # probe
    pe, py = [], []
    for D in probe_sets:
        e = enc(D["obs"], nview); pe.append(e.reshape(-1, e.shape[-1])); py.append((D["st"][:, :100, 0] if task == "pandapush" else D["ee"][:, :-1]).reshape(-1, 2))
    probe = fit_probe(np.concatenate(pe), np.concatenate(py)); log(" probe fit", sum(len(x) for x in pe))
    EP = []
    for D in sets:
        A = pp_episode_arrays(D) if task == "pandapush" else pt_episode_arrays(D)
        A["enc"] = enc(D["obs"], nview); A["ehat"] = apply_probe(probe, A["enc"]); A["act"] = D["act"]
        A["groups"] = np.array(["%s:%d" % (D["set"], e) for e in range(len(A["succ"]))]); A["src"] = D["file"]; EP.append(A)
    # concatenate episodes
    cat = lambda k: np.concatenate([A[k] for A in EP], 0)
    A = {k: cat(k) for k in ("exec_full", "cm", "near", "t3", "t3pop", "geo", "cosn", "cmdx", "succ", "enc", "ehat", "act", "groups")}
    A["ee"] = np.concatenate([x["ee"] for x in EP], 0); off = np.cumsum([0] + [len(x["succ"]) for x in EP])
    A["entries"] = [(e + off[i], t, j) for i, x in enumerate(EP) for e, t, j in x["entries"]]
    src = np.concatenate([[x["src"]] * len(x["succ"]) for x in EP])
    E, T = A["act"].shape[:2]; blocks = build(task, A)
    ehat_err = np.linalg.norm(A["ehat"] - A["ee"][:, :-1], axis=-1)
    tdisp = A["ee"][:, 1:-1] - A["ee"][:, :-2]; hdisp = A["ehat"][:, 1:] - A["ehat"][:, :-1]
    probe_q = dict(ee_abs_err_median_cm=round(float(np.median(ehat_err) * 100), 2), ee_abs_err_p90_cm=round(float(np.quantile(ehat_err, .9) * 100), 2),
                   disp_corr_x=round(float(np.corrcoef(tdisp[..., 0].ravel(), hdisp[..., 0].ravel())[0, 1]), 3),
                   disp_corr_y=round(float(np.corrcoef(tdisp[..., 1].ravel(), hdisp[..., 1].ravel())[0, 1]), 3),
                   disp_err_median_mm=round(float(np.median(np.linalg.norm(tdisp - hdisp, axis=-1)) * 1000), 2))
    log(" probe quality", probe_q)
    G = np.repeat(A["groups"][:, None], T, 1); out = dict(n_episodes=int(E), steps=int(T), probe=probe_q, sources=sorted(set(src.tolist())))
    exf = A["exec_full"]; big = A["cm"] >= MIN_CMD
    out["exec_ratio_summary"] = dict(free=dict(median=round(float(np.median(exf[big & ~A["near"]])), 3), frac_nonexec=round(float((exf[big & ~A["near"]] < NONEXEC).mean()), 4)),
                                     near=dict(median=round(float(np.median(exf[big & A["near"]])), 3), frac_nonexec=round(float((exf[big & A["near"]] < NONEXEC).mean()), 4)),
                                     persistence_P_nonexec_given_prev_nonexec=round(float(((exf[:, 1:] < NONEXEC) & big[:, 1:] & (exf[:, :-1] < NONEXEC) & big[:, :-1]).sum()
                                                                                      / max(((exf[:, :-1] < NONEXEC) & big[:, :-1] & big[:, 1:]).sum(), 1)), 3))
    targets = {"T1_nonexec": (big, exf < NONEXEC), "T2_nonexec_contact": (big & A["near"], exf < NONEXEC)}
    if A["t3"].any():
        targets["T3_unreachable_transition"] = (A["t3pop"], A["t3"])
    succ = np.repeat(A["succ"][:, None], T, 1)
    for tn, (mask, lab) in targets.items():
        y = lab[mask]; log(" target", tn, "n", int(mask.sum()), "pos", int(y.sum()))
        preds = cv_predict(blocks, mask, y, G[mask], FSETS)
        r = summarize(y, preds, G[mask]); r["failure_relevance"] = relevance(lab, mask, A["succ"])
        if tn.startswith("T3"):
            r["actionability_VMA"] = t3_actionability(preds["VMA"], mask, A, E, T); r["actionability_G_reference"] = t3_actionability(preds["G"], mask, A, E, T)
        else:
            r["alternatives_VMA_top_decile"] = alternatives(A, mask, preds["VMA"], y)
        if shift and not (task == "pusht" and tn.startswith("T3")):
            tr_src, te_src = shift
            S = np.repeat(src[:, None], T, 1); mtr = mask & np.isin(S, tr_src); mte = mask & np.isin(S, te_src)
            if lab[mtr].any() and lab[mte].any():
                r["shift_auroc"] = shift_predict(blocks, mtr, mte, lab[mtr], lab[mte]); r["shift_split"] = dict(train=list(tr_src), test=list(te_src))
        cr = r["auroc_ci90"]; dc = r["diff_ci90"]; best = "VMA"
        r["criteria"] = dict(
            reliable=bool(r["auroc"][best] >= 0.80 and cr[best][0] >= 0.75 and r.get("shift_auroc", {}).get(best, 0) >= 0.75),
            reliable_without_shift_test=bool(r["auroc"][best] >= 0.80 and cr[best][0] >= 0.75),
            incremental_action_history=bool(r["diff"]["VMA-VM"] >= 0.02 and dc["VMA-VM"][0] > 0),
            incremental_motion_history=bool(r["diff"]["VM-V"] >= 0.02 and dc["VM-V"][0] > 0),
            failure_relevant=bool(r["failure_relevance"]["ratio"] >= 1.5))
        if not tn.startswith("T3"):
            r["criteria"]["actionable"] = bool(r["criteria"]["failure_relevant"] and r["alternatives_VMA_top_decile"]["criterion_b"])
        else:
            r["criteria"]["actionable"] = bool(r["actionability_VMA"] and r["actionability_VMA"]["criterion"])
        out[tn] = r; log(" ", tn, json.dumps(r["auroc"]), json.dumps(r["criteria"]))
    return out


def main(which):
    R = json.load(open(RES)) if os.path.exists(RES) else {}
    R["prereg"] = "feasibility/gates_actfeas.json"
    if which in ("pandapush", "all"):
        sets = pp_load("dxc_D*_teacheroff_R1.npz") + pp_load("dxk_D*_teacheroff_R1.npz") + pp_load("hvo_H0*_teacheroff_R1.npz") + pp_load("pvo_P0*_teacheroff_R1.npz")
        probe = sum([pp_load(p) for p in ("cw47off_W*_teacheroff_R1.npz", "fv3*_W*_teacheroff_R1.npz", "sval_V*_teacheroff_R1.npz", "val_V*_teacheroff_R1.npz")], [])
        shift = ([D["file"] for D in sets if D["file"].startswith(("hvo", "pvo"))], [D["file"] for D in sets if D["file"].startswith("dxk")])
        R["pandapush"] = run_task("pandapush", sets, probe, shift); json.dump(R, open(RES, "w"), indent=1)
    if which in ("pusht", "all"):
        sets = [pt_load("goalfix2_gate128_fp150", False), pt_load("expert_r1_val128", True)]
        probe = [pt_load("goalfix_gate128", False)]
        R["pusht"] = run_task("pusht", sets, probe, (["goalfix2_gate128_fp150"], ["expert_r1_val128"])); json.dump(R, open(RES, "w"), indent=1)
    log("wrote", RES)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
