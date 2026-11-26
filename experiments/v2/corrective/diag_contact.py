"""Physical contact diagnosis from state-logged standalone rollouts (collect.py --teacher off; privileged xy read for
DIAGNOSIS ONLY). Usage: diag_contact.py TAG_A TAG_B SETS OUTNAME   (e.g. dxc dxk D0,D1,D2,D3 diag_contact_D)
Per step t and cube j (EE xy e_t, cube c_t^j, goal g^j; r = |e_t - c_t^j|; mv = |c_{t+1}^j - c_t^j|):
  approach  : r < 0.10 and r decreases by > 5 mm over the step
  close     : r < 0.06
  contact   : close AND mv > 3 mm  (cube physically moved while the hand was within 6 cm; the measured contact
              footprint makes hand-caused motion the only mechanism at this distance -- cube-cube pushes excluded by
              requiring the EE to be the nearest moving body: no other cube within 4.5 cm)
  displace  : contact AND mv > 1 cm
  productive: contact on an UNSOLVED cube AND its goal distance drops > 5 mm
  wrong_side: contact on an unsolved cube with the EE on its goal side (cos(e-c, g-c) > 0.3) AND goal distance rises
  outward   : contact on an unsolved cube AND its edge distance drops > 5 mm
Episode-level (unsolved cubes): contact bouts (maximal runs of contact steps on the same cube, gaps <= 1 merged),
recontact gap (steps from a bout's end to the next bout on the same cube), ineffective approaches (a close-run with
no productive step), cube switching (contact on cube k while the "stuck" cube j -- the worst cube at t=25 -- is
unsolved and k != j), and a failure category per failed episode:
  offtable              : a cube ends off the table
  no_contact_stuck      : the worst (stuck) cube receives no contact after step 25
  unproductive_contact  : the stuck cube is contacted after 25 but < 2 productive steps
  productive_not_sustained : >= 2 productive steps on the stuck cube after 25 but it ends > 4 cm
-> results/<OUTNAME>.json (per-tag aggregates, paired rescued/new comparison, example episode ids)"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE); OUT = os.path.join(V2, "results/corrective")
TABLE = np.array([0.25, 0.30]); SOLVED = 0.04
edge = lambda p: np.min(TABLE - np.abs(p), -1)


def bouts(mask):
    """runs of True (gaps <= 1 merged) -> list of (start, end_exclusive)"""
    idx = np.where(mask)[0]
    if not len(idx):
        return []
    out, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p > 2:
            out.append((s, p + 1)); s = i
        p = i
    out.append((s, p + 1)); return out


def episode(st, gr, act):
    """st [T+1,4,2] (EE, 3 cubes), gr [3,2], act [T,3] -> dict"""
    T = act.shape[0]; e, c = st[:, 0], st[:, 1:]
    r = np.linalg.norm(e[:, None] - c, axis=-1)                      # [T+1,3]
    mv = np.linalg.norm(c[1:] - c[:-1], axis=-1)                     # [T,3]
    dg = np.linalg.norm(c - gr[None], axis=-1); ed = edge(c)
    unsolved = dg[:-1] > SOLVED
    cc = np.linalg.norm(c[:, :, None] - c[:, None], axis=-1) + np.eye(3)[None] * 9
    no_cube_near = cc[:-1].min(-1) > 0.045
    rel = e[:-1, None] - c[:-1]; gdir = gr[None] - c[:-1]
    cosb = (rel * gdir).sum(-1) / np.maximum(np.linalg.norm(rel, axis=-1) * np.linalg.norm(gdir, axis=-1), 1e-9)
    close = r[:-1] < 0.06
    approach = (r[:-1] < 0.10) & (r[:-1] - r[1:] > 0.005)
    contact = close & (mv > 0.003) & no_cube_near
    displace = contact & (mv > 0.01)
    ddg = dg[1:] - dg[:-1]; ded = ed[1:] - ed[:-1]
    productive = contact & unsolved & (ddg < -0.005)
    wrong = contact & unsolved & (cosb > 0.3) & (ddg > 0)
    outward = contact & unsolved & (ded < -0.005)
    fin = dg[-1]; stuck = int(np.argmax(fin)); stuck25 = int(np.argmax(dg[25]))
    off = bool((edge(c[-1]) < 0).any()); succ = bool((fin <= SOLVED).all())
    # per-cube bouts on unsolved cubes
    nb, gaps, ineff, prod_bouts = 0, [], 0, 0
    for j in range(3):
        B = bouts(contact[:, j] & unsolved[:, j])
        nb += len(B); prod_bouts += sum(productive[s:t, j].any() for s, t in B)
        gaps += [B[k + 1][0] - B[k][1] for k in range(len(B) - 1)]
        for s, t in bouts(close[:, j] & unsolved[:, j]):
            ineff += not productive[s:t, j].any()
    late = slice(25, T)
    sc, sp = int(contact[late, stuck].sum()), int(productive[late, stuck].sum())
    switch = int((contact[late] & (np.arange(3) != stuck)[None]).any(1)[unsolved[late, stuck]].sum())
    cat = "success" if succ else "offtable" if off else "no_contact_stuck" if sc == 0 else "unproductive_contact" if sp < 2 else "productive_not_sustained"
    # time with the hand near (< 10 cm) the stuck cube while it is unsolved but never contacting it
    near_no = int(((r[:-1, stuck] < 0.10) & ~contact[:, stuck] & unsolved[:, stuck])[late].sum())
    return dict(success=succ, offtable=off, category=cat, stuck_cube=stuck, stuck_cube_t25=stuck25, stuck_changed=bool(stuck != stuck25), stuck_d25=float(dg[25, stuck]), final_maxd=float(fin.max()),
                approach_steps=int((approach & unsolved).sum()), close_steps=int((close & unsolved).sum()),
                contact_steps=int((contact & unsolved).sum()), displace_steps=int((displace & unsolved).sum()),
                productive_steps=int(productive.sum()), wrong_side_steps=int(wrong.sum()), outward_steps=int(outward.sum()),
                contact_bouts=nb, productive_bouts=int(prod_bouts), recontact_gap_median=float(np.median(gaps)) if gaps else None,
                ineffective_approaches=int(ineff), stuck_late_contact=sc, stuck_late_productive=sp, stuck_near_no_contact_late=near_no,
                switch_steps_while_stuck_unsolved=switch, ee_path_late_m=float(np.linalg.norm(np.diff(e[25:], axis=0), axis=-1).sum()))


def load(tag, sets):
    rows = []
    for s in sets:
        Z = np.load(os.path.join(OUT, "%s_%s_teacheroff_R1.npz" % (tag, s)))
        st, gr, a = Z["states"].astype(np.float64), Z["goal_rendered"].astype(np.float64), Z["actions"].astype(np.float64)
        for i in range(st.shape[0]):
            rows.append(dict(episode(st[i], gr[i], a[i]), set=s, ep=i, id="%s:%d" % (s, i)))
    return rows


NUM = ("approach_steps", "close_steps", "contact_steps", "displace_steps", "productive_steps", "wrong_side_steps", "outward_steps",
       "contact_bouts", "productive_bouts", "ineffective_approaches", "stuck_late_contact", "stuck_late_productive",
       "stuck_near_no_contact_late", "switch_steps_while_stuck_unsolved", "ee_path_late_m")


def agg(R):
    if not R:
        return dict(n=0)
    out = dict(n=len(R), success=float(np.mean([r["success"] for r in R])), offtable=float(np.mean([r["offtable"] for r in R])))
    for k in NUM:
        out[k] = round(float(np.mean([r[k] for r in R])), 3)
    g = [r["recontact_gap_median"] for r in R if r["recontact_gap_median"] is not None]
    out["recontact_gap_median"] = float(np.median(g)) if g else None
    out["productive_per_contact"] = round(sum(r["productive_steps"] for r in R) / max(sum(r["contact_steps"] for r in R), 1), 3)
    out["wrong_side_per_contact"] = round(sum(r["wrong_side_steps"] for r in R) / max(sum(r["contact_steps"] for r in R), 1), 3)
    cats = {}
    for r in R:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    out["categories"] = cats; return out


def main(ta, tb, sets, name):
    A, B = load(ta, sets), load(tb, sets); assert [r["id"] for r in A] == [r["id"] for r in B]
    sa, sb = np.array([r["success"] for r in A]), np.array([r["success"] for r in B])
    new, resc = sb & ~sa, ~sb & sa
    pick = lambda R, m: [r for r, k in zip(R, m) if k]
    res = dict(A=ta, B=tb, sets=sets, n=len(A), note="paired on identical scenarios/noise keys; physics realisations differ",
               all=dict(A=agg(A), B=agg(B)), failures=dict(A=agg(pick(A, ~sa)), B=agg(pick(B, ~sb))),
               new_failures=dict(A=agg(pick(A, new)), B_same=agg(pick(B, new)), ids=[r["id"] for r in pick(A, new)][:20]),
               rescued=dict(A_same=agg(pick(A, resc)), B=agg(pick(B, resc)), ids=[r["id"] for r in pick(A, resc)][:20]),
               both_success=dict(A=agg(pick(A, sa & sb)), B=agg(pick(B, sa & sb))))
    sys.path.insert(0, os.path.join(V2, "../submission")); import analyze as AN
    res["success_paired"] = AN.pair(sa, sb); res["offtable_paired"] = AN.pair(np.array([r["offtable"] for r in A]), np.array([r["offtable"] for r in B]))
    json.dump(dict(res, episodes=dict(A=A, B=B)), open(os.path.join(V2, "results", name + ".json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4])
