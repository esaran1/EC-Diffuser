"""submission/run.py with the v2 ledger (logs here, v2 spend/CAP)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../submission")]
import spend as v2spend  # noqa: E402
import run as R  # noqa: E402
R.LOG = os.path.join(HERE, "logs/run.log"); R.spent = v2spend.spent; R.CAP = v2spend.CAP
if __name__ == "__main__":
    sys.exit(R.main())
