"""v2 program GPU spend: same lease-pair accounting as the closed programs
(tal_followup/uwm/program_spend.py) over experiments/v2/ logs only, own floor.
Stage-1 gate: baselines, looped pilot, inverse-dynamics control. Report before
exceeding it."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../policy_improvement/tal_followup/uwm"))
import program_spend as _ps  # noqa: E402
_ps.ROOT = HERE
_ps.FLOOR = os.path.join(HERE, "SPEND_FLOOR.txt")
PHASE3_START = 16.4414   # verified cumulative spend when the 30 GPU-h corrective-learning phase was authorised (2026-11-25)
PHASE3_BUDGET = 30.0
CAP = PHASE3_START + PHASE3_BUDGET   # = 46.4414 cumulative hard ceiling (earlier phases: 20.0; unused 3.56 not carried over)


def phase3_spent():
    return spent() - PHASE3_START


def spent():
    return _ps.spent()


if __name__ == "__main__":
    print("{:.4f}".format(spent()))
