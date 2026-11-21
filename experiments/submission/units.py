"""Unit naming/validity shared by sub_eval (GPU) and run.py (no Isaac import)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
# v3 = success vs rendered goal (official semantics); results/units holds the
# 520 v2 units scored against the intended scenario goal (do not mix).
UNITS = os.path.join(HERE, os.environ.get("SUB_UNITS", "results/units_v3"))
CALLS = {"euler": 1, "midpoint": 2, "rk4": 4}


def unit_name(ckpt, ne, nE, nfe, solver, prec, R, s, head="joint"):
    """head != joint: action from a separate head (e.g. id1 = inverse dynamics on the plan)."""
    h = "" if head in (None, "joint") else "_" + head
    return "{}_c{}_b{}_{}{}_{}{}_R{}_{}".format(ckpt, ne, nE, solver, nfe, prec, h, R, s)


def is_valid(name):
    p = os.path.join(UNITS, name + ".json")
    return os.path.exists(p) and json.load(open(p)).get("status") == "VALID"
