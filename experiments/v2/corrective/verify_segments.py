"""Physical verification of corrective segments from executed state traces (privileged xy; label selection only).
A segment (teacher steps t0..t1-1, target cube j) is VERIFIED iff all hold over the executed teacher steps:
  detour   : at the first PRODUCTIVE contact step (contact AND target goal distance drops > 2 mm; incidental contact
             before it, e.g. a departure brushing the cube, is allowed and recorded) the EE has LEFT the goal side (cos(e-c, g-c) < 0; the trigger had cos > 0.3)
             and the cube moves goal-ward and away from the hand (cos(mv, g-c) > 0.5 and cos(mv, c-e) > 0.5) -- i.e. the
             hand pushes from behind after going around (v3 rotates the push direction up to 80 deg, so a strict
             back-side cone would reject valid rotated pushes; definition fixed on corr3 TRAINING segments only)
  contact  : >= 1 step with |e-c| < 6 cm, target moved > 3 mm, no other cube within 4.5 cm of the target
  productive: sum over contact steps of the target's goal-distance DECREASE >= 1.5 cm (gain made while in contact,
             not a favourable final state) AND net goal gain t0->t1 >= 2 cm
  safe     : no target escape in segment; target edge distance does not drop > 1 cm before the first contact step;
             no harm (a cube solved at t0 is > 4 cm from goal at t1)
Usage (library): verify(states[T+1,4,2], goals[3,2], j, t0, t1) -> dict"""
import numpy as np
TABLE = np.array([0.25, 0.30])
edge = lambda p: np.min(TABLE - np.abs(p), -1)
_u = lambda v: v / max(np.linalg.norm(v), 1e-9)


def verify(st, gr, j, t0, t1):
    e, c = st[:, 0], st[:, 1 + j]; g = gr[j]
    others = [k for k in range(3) if k != j]
    first_contact, first_prod, contact_gain = None, None, 0.0
    for t in range(t0, t1):
        r = np.linalg.norm(e[t] - c[t]); mv = np.linalg.norm(c[t + 1] - c[t])
        clear = all(np.linalg.norm(st[t, 1 + k] - c[t]) > 0.045 for k in others)
        if r < 0.06 and mv > 0.003 and clear:
            if first_contact is None:
                first_contact = t
            dgain = np.linalg.norm(c[t] - g) - np.linalg.norm(c[t + 1] - g)
            contact_gain += max(0.0, dgain)
            if first_prod is None and dgain > 0.002:
                first_prod = t
    cos = lambda t: float(_u(e[t] - c[t]) @ _u(g - c[t]))
    back0 = cos(t0) < -0.3 and np.linalg.norm(e[t0] - c[t0]) < 0.06
    tc = first_contact if first_contact is not None else t1
    if first_prod is None:
        detour = False
    else:
        tp = first_prod; mvv = c[tp + 1] - c[tp]
        detour = cos(tp) < 0 and float(_u(mvv) @ _u(g - c[tp])) > 0.5 and float(_u(mvv) @ _u(c[tp] - e[tp])) > 0.5
    net = float(np.linalg.norm(c[t0] - g) - np.linalg.norm(c[t1] - g))
    escape = bool((edge(c[t0:t1 + 1]) < 0).any())
    unsafe_dis = bool(edge(c[t0]) - edge(c[tc]) > 0.01)
    solved0 = [k for k in others if np.linalg.norm(st[t0, 1 + k] - gr[k]) <= 0.04]
    harm = any(np.linalg.norm(st[t1, 1 + k] - gr[k]) > 0.04 for k in solved0)
    ok = dict(detour=bool(detour), contact=first_contact is not None, productive=bool(contact_gain >= 0.015 and net >= 0.02),
              safe=not (escape or unsafe_dis or harm))
    return dict(ok, verified=all(ok.values()), detour_vacuous=bool(back0), contact_gain=float(contact_gain), net_gain=net,
                first_contact=None if first_contact is None else int(first_contact - t0), first_productive=None if first_prod is None else int(first_prod - t0), escape=escape, unsafe_disengage=unsafe_dis, harm=bool(harm))
