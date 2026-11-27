"""Deterministic process-parallel wrapper for the CPU full-pose experts (used by collect_fullpose.py --workers W).

Worker w owns envs e with e % W == w and keeps their expert objects for the whole batch; every step the parent sends
each worker its slice of (ee, poses, goals) and receives (actions, phases). The experts are deterministic numpy code
with per-env state only, so results are identical to the serial loop (checked in test_expert_r1.py). Workers use the
'spawn' start method and import only numpy / the expert modules (no Isaac Gym, no CUDA).
"""
import importlib
import multiprocessing as mp

import numpy as np


def _worker(conn, module, cls_name):
    mod = importlib.import_module(module)
    cls = getattr(mod, cls_name); experts = {}
    while True:
        msg = conn.recv()
        if msg[0] == "reset":
            _, ids, n_obj = msg
            experts = {e: cls(n_obj) for e in ids}
            conn.send(True)
        elif msg[0] == "act":
            _, ids, ee, poses, goals = msg
            out = [experts[e].act(ee[k], poses[k], goals[k]) for k, e in enumerate(ids)]
            conn.send(([o[0] for o in out], [o[1] for o in out]))
        elif msg[0] == "stats":
            conn.send({e: dict(getattr(x, "stats", {})) for e, x in experts.items()})
        elif msg[0] == "close":
            conn.close()
            return


class ExpertPool:
    def __init__(self, n_workers, module, cls_name, here=None):
        ctx = mp.get_context("spawn"); self.W = n_workers; self.conns, self.procs = [], []
        for _ in range(n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, module, cls_name), daemon=True); p.start()
            self.conns.append(a); self.procs.append(p)

    def reset(self, n_envs, n_obj=1):
        self.n = n_envs; self.ids = [list(range(w, n_envs, self.W)) for w in range(self.W)]
        for c, ids in zip(self.conns, self.ids):
            c.send(("reset", ids, n_obj))
        for c in self.conns:
            c.recv()

    def act(self, ee, poses, goals):
        for c, ids in zip(self.conns, self.ids):
            if ids:
                c.send(("act", ids, ee[ids], poses[ids], goals[ids]))
        a = np.zeros((self.n, 3), np.float32); ph = [None] * self.n
        for c, ids in zip(self.conns, self.ids):
            if ids:
                acts, phs = c.recv()
                for k, e in enumerate(ids):
                    a[e] = acts[k]; ph[e] = phs[k]
        return a, ph

    def stats(self):
        out = {}
        for c in self.conns:
            c.send(("stats",))
        for c in self.conns:
            out.update(c.recv())
        return [out[e] for e in range(self.n)]

    def close(self):
        for c in self.conns:
            try:
                c.send(("close",))
            except Exception:  # noqa: BLE001
                pass
        for p in self.procs:
            p.join(timeout=5)
