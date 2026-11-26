"""Read-only record of the goal scene AS CAPTURED (gates_goalfix.json, criterion B).

IsaacPandaPushGoalSB3Wrapper.get_random_goal / get_set_goal store env.goal_obs_dict = the SAMPLED object states
(taken before the two 'move arm back' steps), but the goal image, DLP goal, goal_pos and goal_state_obs all come from
the scene after those steps. Without goalArmPark the arm can knock the goal T in between (results/goal_yaw_audit.json,
sim_check), so a full-pose score must take the goal quaternion from the captured scene, not from goal_obs_dict.

install(wrapper) wraps both goal methods of one wrapper instance; after every goal construction
wrapper._goal_capture holds (numpy, float64):
  quat     (num_envs, num_objects, 4)  env.states[f"{key}_quat"] right after capture (raw sim quaternion, xyzw)
  pos      (num_envs, num_objects, 3)  env.states[f"{key}_pos"] at capture
  ee       (num_envs, 3)               env.states["eef_pos"] at capture
  presweep_quat (num_envs, num_objects, 4)  wrapper.goal_obs_dict quaternions (the sampled, pre-sweep states)
Nothing in the env or the returned goal changes. `after(wrapper, goal_obs_dict)` (optional) runs after the record and
before the goal is returned (used by goalfix_check.py for settle-step logging)."""
import numpy as np


def _record(wrapper):
    inner = wrapper.env
    keys = list(inner._obj_state_dict.keys())
    st = inner.states
    return dict(keys=keys,
                quat=np.stack([st[f"{k}_quat"].detach().cpu().numpy() for k in keys], 1).astype(np.float64),
                pos=np.stack([st[f"{k}_pos"].detach().cpu().numpy() for k in keys], 1).astype(np.float64),
                ee=st["eef_pos"].detach().cpu().numpy().astype(np.float64),
                presweep_quat=np.stack([wrapper.goal_obs_dict[k][:, 3:7].detach().cpu().numpy() for k in keys], 1).astype(np.float64))


def install(wrapper, after=None):
    """Idempotent per instance. Returns the wrapper."""
    if getattr(wrapper, "_goal_capture_installed", False):
        return wrapper
    orig_random, orig_set = wrapper.get_random_goal, wrapper.get_set_goal

    def get_random_goal():
        g = orig_random()
        wrapper._goal_capture = _record(wrapper)
        if after is not None:
            after(wrapper, g)
        return g

    def get_set_goal(goal_states_dict):
        g = orig_set(goal_states_dict)
        wrapper._goal_capture = _record(wrapper)
        if after is not None:
            after(wrapper, g)
        return g

    wrapper.get_random_goal, wrapper.get_set_goal = get_random_goal, get_set_goal
    wrapper._goal_capture_installed = True
    return wrapper


def goal_quats(wrapper, n_goal, which="captured"):
    """(num_envs, n_goal, 4) goal quaternions of the first n_goal objects: 'captured' (goal scene) or
    'presweep_legacy' (wrapper.goal_obs_dict, the column eval_fullpose.py used to score as fp_quat)."""
    rec = wrapper._goal_capture
    return (rec["quat"] if which == "captured" else rec["presweep_quat"])[:, :n_goal]
