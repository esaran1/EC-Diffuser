"""CPU tests: the sandbox rejects forbidden code statically and at runtime, and accepts a trivial valid controller."""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import sandbox  # noqa: E402
TASK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tasks", "pandapush")
BAD = ["import os\nclass Controller: pass", "x = open('/tmp/x','w')", "import numpy as np\nnp.__builtins__", "__import__('socket')",
       "from subprocess import run"]
for b in BAD:
    assert sandbox.static_check(b), b
f = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
f.write("import numpy as np\nclass Controller:\n    def __init__(self, j):\n        self.t_reach=None; self.n=0\n    def act(self, ee, cubes, goals):\n        self.n += 1\n        return (None, 'no_reach') if self.n > 2 else (np.zeros(3), 'WAIT')\n"); f.close()
r = sandbox.run(f.name, "validator", TASK, dict(n=20, n_clutter=10)); assert r["ok"] and not r["result"]["gates"]["PASS"], r
g = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)   # passes static check but tries numpy file IO at runtime
g.write("import numpy as np\nnp.save('/tmp/sandbox_escape_test.npy', np.zeros(1))\nclass Controller: pass\n"); g.close()
r2 = sandbox.run(g.name, "validator", TASK, dict(n=5, n_clutter=5)); assert not r2["ok"] and not os.path.exists("/tmp/sandbox_escape_test.npy"), r2
print("PASS sandbox tests")
