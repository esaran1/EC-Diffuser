"""CPU test of the additive full-pose hook in isaac_env_wrappers.check_success (PushT branch): legacy return values
are unchanged and fullpose_success_frac requires position AND yaw (clipped yaw = failure). Calls the method on a stub
object (no Isaac Gym)."""
import ast, os, types
import numpy as np
SRC = os.path.join(os.path.dirname(__file__), "../../../isaac_env_wrappers.py")
tree = ast.parse(open(SRC).read())
fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "check_success")
ns = {"np": np}; exec(compile(ast.Module(body=[fn], type_ignores=[]), SRC, "exec"), ns)
stub = types.SimpleNamespace(random_obj_num=False, push_t=True, num_goal_objects=2, num_objects=2, ori_threshold=0.3)
goal = np.array([[[0.0, 0.0, 0.5], [0.1, 0.1, -3.0]]])
cases = {  # achieved -> (legacy frac, fullpose frac)
    "both exact": (goal.copy(), 1.0, 1.0),
    "yaw ok, pos off 5cm": (goal + np.array([[[0.05, 0, 0], [0, 0, 0]]]), 1.0, 0.5),
    "pos ok, yaw off 0.5": (goal + np.array([[[0, 0, 0.5], [0, 0, 0]]]), 0.5, 0.5),
    "wrap: -3.0 vs 3.2": (goal + np.array([[[0, 0, 0], [0.005, 0, 2 * np.pi - 0.08]]]) - np.array([[[0, 0, 0], [0, 0, 0]]]), 1.0, 1.0),
}
for name, (a, leg, fp) in cases.items():
    if name.startswith("wrap"):
        a = goal.copy(); a[0, 1, 2] = 3.14 - 2 * np.pi + 2 * np.pi; a[0, 1, 2] = 3.14 - 0.0; goal2 = goal.copy(); goal2[0, 1, 2] = -3.1
        r = ns["check_success"](stub, None, None, info=dict(position=a, goal_pos=goal2))
    else:
        r = ns["check_success"](stub, None, None, info=dict(position=a, goal_pos=goal))
    assert abs(r[0][0] - leg) < 1e-9 and abs(stub.fullpose_success_frac[0] - fp) < 1e-9, (name, r[0], stub.fullpose_success_frac)
a = goal.copy(); a[0, 0, 2] = 3.15; g2 = goal.copy(); g2[0, 0, 2] = 3.0
ns["check_success"](stub, None, None, info=dict(position=a, goal_pos=g2)); assert stub.fullpose_success_frac[0] == 0.5, "clipped yaw fails"
print("PASS fullpose hook")
