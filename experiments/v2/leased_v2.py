"""One GPU command under the program lease, logged on the v2 ledger.
Usage: leased_v2.py STAGE "shell command" """
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../submission"), os.path.join(HERE, "../policy_improvement/loss_finetune/mechanism")]
import spend as v2spend  # noqa: E402
import run as R  # noqa: E402
from gpu_lease import run_guarded  # noqa: E402
R.LOG = os.path.join(HERE, "logs/run.log")
stage, cmd = sys.argv[1], sys.argv[2]
if v2spend.spent() > v2spend.CAP:
    R.log("STOP cap before {}: spent {:.4f} > {}".format(stage, v2spend.spent(), v2spend.CAP)); sys.exit(2)
for _ in range(120):
    rc = run_guarded(stage, R.ENV + cmd, log=R.log)
    if rc not in (3, 4, 5):
        sys.exit(rc)
    time.sleep(120)
sys.exit(rc)
