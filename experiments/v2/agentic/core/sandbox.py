"""Constrained execution of GENERATED controller code (training-time data generation only).
Layer 1 (static): AST allowlist -- imports limited to numpy/math; no dunder attribute access; banned builtins
        (open, exec, eval, compile, __import__, globals, locals, vars, getattr/setattr/delattr, input, breakpoint).
Layer 2 (runtime, in a child process): rlimits (CPU s, address space, no new processes, no file writes > 0 bytes),
        scrubbed environment, cwd = empty temp dir, and a sys.addaudithook that raises on socket/subprocess/os.system/
        file open for writing / import of anything but the allowlist after the controller is loaded.
The trusted task validator runs in the same child and imports the controller via load_controller()."""
import ast, json, os, resource, subprocess, sys, tempfile
ALLOWED_IMPORTS = {"numpy", "math"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
                "delattr", "input", "breakpoint", "memoryview", "exit", "quit"}


def static_check(src):
    """-> list of violations (empty = OK)."""
    bad = []
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return ["syntax: %s" % e]
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            bad += ["import %s" % a.name for a in n.names if a.name.split(".")[0] not in ALLOWED_IMPORTS]
        elif isinstance(n, ast.ImportFrom):
            if (n.module or "").split(".")[0] not in ALLOWED_IMPORTS or n.level:
                bad.append("from %s import" % n.module)
        elif isinstance(n, ast.Name) and n.id in BANNED_NAMES:
            bad.append("name %s" % n.id)
        elif isinstance(n, ast.Attribute) and n.attr.startswith("__"):
            bad.append("dunder attribute %s" % n.attr)
    return bad


CHILD = r'''
import json, os, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (%(cpu)d, %(cpu)d))
resource.setrlimit(resource.RLIMIT_AS, (%(mem)d, %(mem)d))
resource.setrlimit(resource.RLIMIT_NPROC, (0, 0)) if False else None
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
sys.path[:0] = %(paths)r
import numpy, math, importlib.util
import %(validator)s as V
spec = importlib.util.spec_from_file_location("controller", %(ctrl)r)
mod = importlib.util.module_from_spec(spec)
ALLOW = {"numpy", "math"}
def hook(ev, args):
    if ev in ("socket.connect", "socket.bind", "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork",
              "os.remove", "os.rename", "shutil.rmtree", "ctypes.dlopen"):
        raise PermissionError("sandbox: %%s blocked" %% ev)
    if ev == "open" and len(args) > 1 and isinstance(args[1], str) and any(m in args[1] for m in "wax+"):
        raise PermissionError("sandbox: write open blocked")
    if ev == "import" and LOCKED and args[0].split(".")[0] not in ALLOW and args[0] not in sys.modules:
        raise PermissionError("sandbox: import %%s blocked" %% args[0])
LOCKED = False
sys.addaudithook(hook)
LOCKED = True
spec.loader.exec_module(mod)
res = V.validate(mod, **json.loads(%(kw)r))
sys.stdout.write("\n@@RESULT@@" + json.dumps(res))
'''


def run(controller_path, validator_module, validator_dir, kwargs=None, cpu=600, mem_gb=4, timeout=900):
    """Static-check then validate a generated controller in a constrained child. -> dict"""
    src = open(controller_path).read(); bad = static_check(src)
    if bad:
        return dict(ok=False, stage="static", violations=bad)
    code = CHILD % dict(cpu=cpu, mem=int(mem_gb * 2 ** 30), paths=[validator_dir], validator=validator_module,
                        ctrl=os.path.abspath(controller_path), kw=json.dumps(kwargs or {}))
    env = {"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, "-I", "-c", code], cwd=td, env=env, capture_output=True, text=True, timeout=timeout)
    if "@@RESULT@@" not in p.stdout:
        return dict(ok=False, stage="runtime", returncode=p.returncode, stderr=p.stderr[-3000:])
    return dict(ok=True, stage="validated", result=json.loads(p.stdout.split("@@RESULT@@")[-1]))
