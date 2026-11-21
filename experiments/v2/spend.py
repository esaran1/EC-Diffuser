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
CAP = 20.0   # hard ceiling for the looped-transformer program (directive §22)


def spent():
    return _ps.spent()


if __name__ == "__main__":
    print("{:.4f}".format(spent()))
