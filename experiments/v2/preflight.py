"""Preflight for GPU stages: fail BEFORE taking the lease if a stage would crash at load. Exit 0 = ok, 9 = failed.
Checks (any number, repeatable):
  --ckpt PREFIX/RUN:EPOCH   data/panda_push/PREFIX/RUN has dataset_config.pkl, model_config.pkl, diffusion_config.pkl and
                            state_EPOCH.pt (non-empty); RUN must be the full run directory (e.g. corr3_ext/3C_..._seed42)
  --file PATH               exists and is non-empty (relative to repo root)
  --controller PATH         exists and passes the agentic sandbox static check
  --config MODULE           diffuser config module imports (e.g. config.pandapush_corr4_seed42) and its warm-start /
                            dataset paths exist
  --after LOG:MARKER        upstream dependency: LOG contains MARKER
Usage: preflight.py --ckpt corr3_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42:final --controller experiments/v2/agentic/runs/gen1/round_1/controller.py"""
import importlib, os, sys
ROOT = "/home/jren313/EC-Diffuser-1"; os.chdir(ROOT); sys.path[:0] = [ROOT, os.path.join(ROOT, "diffuser"), os.path.join(ROOT, "experiments/v2/agentic/core")]


def check(kind, val):
    if kind == "--ckpt":
        path, _, ep = val.partition(":"); d = os.path.join("data/panda_push", path)
        if path.count("/") < 1:
            return "ckpt %s: not a full run directory (PREFIX/RUN)" % path
        miss = [f for f in ("dataset_config.pkl", "model_config.pkl", "diffusion_config.pkl", "state_%s.pt" % (ep or "final"))
                if not (os.path.isfile(os.path.join(d, f)) and os.path.getsize(os.path.join(d, f)) > 0)]
        return "ckpt %s missing %s" % (d, miss) if miss else None
    if kind == "--file":
        return None if os.path.isfile(val) and os.path.getsize(val) > 0 else "missing/empty file %s" % val
    if kind == "--controller":
        if not os.path.isfile(val):
            return "missing controller %s" % val
        import sandbox
        v = sandbox.static_check(open(val).read())
        return "controller %s fails static check: %s" % (val, v) if v else None
    if kind == "--config":
        b = importlib.import_module(val).base["diffusion"]; bad = []
        for k in ("warm_start_checkpoint", "dataset_path_override", "normalizer_dataset_path"):
            if b.get(k) and not os.path.isfile(b[k]):
                bad.append("%s=%s" % (k, b[k]))
        return "config %s: missing %s" % (val, bad) if bad else None
    if kind == "--after":
        log, _, marker = val.partition(":")
        return None if os.path.isfile(log) and marker in open(log).read() else "dependency not met: %r not in %s" % (marker, log)
    return "unknown check %s" % kind


def main(argv):
    errs = [e for k, v in zip(argv[::2], argv[1::2]) for e in [check(k, v)] if e]
    for e in errs:
        print("PREFLIGHT FAIL:", e)
    if not errs:
        print("PREFLIGHT OK (%d checks)" % (len(argv) // 2))
    return 9 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
