# Proposed opt-in env patch for full-pose PushT data collection (NOT applied)
All changes are gated by new keys (default = legacy), so existing datasets, checkpoints and the orientation-only
benchmark are unaffected. Line numbers refer to the current tree.

**P1. Unclipped yaw** (`isaac_panda_push_env.py:604-610`, flag `env.fullPoseObs: False`).
Canonicalise the quaternion sign of every object before `quat2axisangle`. Leave the EE alone.
```python
q = self._obj_state_dict[key][:, 3:7]
if self.cfg["env"].get("fullPoseObs", False):
    q = q * torch.where(q[:, 3:4] < 0, -1.0, 1.0)          # w >= 0  ->  angle in [0, pi], |aa_z| <= pi < 3.15
f"{key}_ori": quat2axisangle(q.clone()),
```
This leaves every w >= 0 state unchanged (96-97 % of the demo T-steps). It removes the 3-5 % of states clamped
at +-3.15, so the `clipped` branch of the check_success hook stops firing. It is exact only while the T stays
flat (aa_z == yaw); the collector should also log `yaw_from_quat_xyzw(states[key_quat])` and the tilt.

**P2. Settable yaw** (`_set_init_states`, l.741-745). It currently writes only `[:2]` and inherits the quaternion
from the previous random reset. Accept an (n, 3) array `[x, y, yaw]`, and keep the old behaviour for (n, 2):
```python
s = torch.as_tensor(states[key], dtype=torch.float, device=self.device)
self._init_obj_state_dict[key][env_ids, :2] = s[:, :2]
if s.shape[-1] >= 3:
    self._init_obj_state_dict[key][env_ids, 2] = self._table_surface_pos[2] + self.cube_size / 2
    self._init_obj_state_dict[key][env_ids, 3:7] = axisangle2quat(torch.nn.functional.pad(s[:, 2:3], (2, 0)))  # (0,0,yaw); env l.55
    self._init_obj_state_dict[key][env_ids, 7:] = 0.0
```
Fixed eval sets and goal sets (`wrapper.reset(set_init_states=..., set_goal_states=...)`) then become
reproducible in full pose. `experiments/scripts/isaacgym_control.record_episode_set` must store yaw too.

**P3. Spawn distance** (`_reset_init_cube_state`, l.847-848, key `env.pushTMinDist`, legacy 0.099 m).
The T reaches 0.0757 m from its origin and the EE disc is about 0.0245 m. Two T origins 0.099 m apart can
therefore interpenetrate, and the EE can spawn touching a T. Proposed values: 0.17 m between Ts (no overlap for
any yaws, plus a 1.8 cm EE gap) and 0.11 m from the EE default position. This needs a per-pair minimum
(EE row vs T rows) instead of the single `min_dists` scalar. Goal scenes use the same sampler, so goal Ts are
covered too.

**P4. Episode length** (`env_config/push_n_t/IsaacPandaPushConfig.yaml:11`; or `--max_episode_length`, which
`eval_utils.setup_isaac_env` already honours). In the kinematic stand-in the 1T expert's first-success time is a
median of about 20 steps and a p90 of about 30 (see readiness.json). PhysX will be slower. Collect with headroom:
1T 100, 2T 200, 3T 300 steps. Also report the legacy lengths (50/100/150) for comparability.

**P5. Info key for collection/eval** (`isaac_env_wrappers.py:316-320`, additive). The check_success hook already
sets `self.fullpose_success_frac` and `self.fullpose_pos_dist`. Additionally add
`vec_info["fullpose_success_frac"] = self.fullpose_success_frac` (and `fullpose_pos_dist`) when `self.push_t`,
so evaluators can read them from `infos` like `goal_success_frac`.

**P6. Goal colours / matching.** Collect and evaluate full pose with `numColors = numGoalObjects = numObjects`
(distinct colours, index matching valid). The README mode `--push_t_num_color 1` tiles one goal pose over every T
(`check_success`, l.420-423). There, full-pose success for n > 1 is infeasible by construction, because the Ts
cannot share one position.

**P7. Collector (new file, no env change).** No data-collection code ships in the repo (`collectData` has no .py
user). The collector would loop over these steps:
1. `wrapper.reset()`.
2. Privileged state per step: xy = `obs[..., :2]` of the state rows, yaw = `yaw_from_quat_xyzw(env.states[f"{key}_quat"])`,
   EE = `env.states["eef_pos"][:, :2]`; goal poses from `wrapper.goal_obs_dict` (quaternions).
3. `FullPoseExpert.act` for each env -> `wrapper.step(a)`.
4. Store the keys and shapes of `ecdiffuser-data/push_t/<n>T/panda_push_replay_buffer_dlp.pkl`. The DLP
   particles come from the same encoder: `latent_rep_chkpts/dlp_push_T` for 1T, `dlp_push_3T` for n > 1.
5. Re-run `analyze_demos.py` as the acceptance gate (>= 80 % full-pose demos, clamp fraction 0).
