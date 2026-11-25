# Proprioceptive force logging (proposal, NOT applied; OFF by default)
Flag `logForce` (env cfg) / `--log_force` (collect.py). With the flag off the code paths are byte-identical.
Layout of `force_log` (50 floats/env): tau_cmd_last[7] | tau_ext_mean[7] | F_ext_mean[6] | dof_force_last[9] | goal_resid[3] | q[9] | qd[9].
Causal: filled during the 19 substeps of action t-1, read at the top of step t before action t is sampled; zeros after reset (t=0 valid=0).

## isaac_panda_push_env.py
```python
# __init__, next to the other cfg["env"].get(...) lines (~l.131):
self.log_force = self.cfg["env"].get("logForce", False)
# _create_envs, right after `franka_actor = self.gym.create_actor(...)` (~l.457):
if self.log_force: self.gym.enable_actor_dof_force_sensors(env_ptr, franka_actor)
# end of init_data():
if self.log_force:
    self._dof_force = gymtorch.wrap_tensor(self.gym.acquire_dof_force_tensor(self.sim)).view(self.num_envs, -1)
    self.force_log = torch.zeros(self.num_envs, 50, device=self.device)
# new method:
def _force_residual(self, qd_prev, mm_prev, tau_prev):   # M*qdd - tau_cmd (gravity disabled on asset, Coriolis neglected)
    qdd = (self._qd[:, :7] - qd_prev) / self.sim_timestep
    return (mm_prev @ qdd.unsqueeze(-1)).squeeze(-1) - tau_prev
# step(): replace nothing; add the lines marked +
    acc = torch.zeros(self.num_envs, 7, device=self.device)                      # +
    for i in range(int(self.control_timestep / self.sim_timestep)):              # (19 iterations)
        self._refresh()
        if self.log_force and i > 0: acc += self._force_residual(qd_p, mm_p, tau_p)  # +
        u_arm = self.controller.compute_control(self.get_control_dict())
        self._arm_control[:, :] = u_arm
        if self.log_force: qd_p, mm_p, tau_p = self._qd[:, :7].clone(), self._mm.clone(), self._arm_control.clone()  # +
        self.gym.set_dof_actuation_force_tensor(...); ...; self.gym.simulate(self.sim)
    if self.log_force:                                                           # + (read-only refreshes)
        self.gym.refresh_dof_state_tensor(self.sim); self.gym.refresh_dof_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        tau_ext = (acc + self._force_residual(qd_p, mm_p, tau_p)) / (i + 1)
        J = self._j_eef; Mi = torch.inverse(mm_p.cpu()).to(self.device)
        Lam = torch.inverse(J @ Mi @ J.transpose(1, 2))
        F_ext = (Lam @ J @ Mi @ tau_ext.unsqueeze(-1)).squeeze(-1)            # dyn.-consistent J^T pseudo-inverse
        resid = self.controller.goal_pos - self._eef_state[:, :3]
        self.force_log[:] = torch.cat([tau_p, tau_ext, F_ext, self._dof_force[:, :9], resid, self._q[:, :9], self._qd[:, :9]], -1)
    self.post_physics_step()
# reset(), first line:  if self.log_force: self.force_log.zero_()
```

## diffuser/diffuser/eval_utils.py setup_isaac_env: `isaac_env_cfg['env']['logForce'] = bool(getattr(args, 'log_force', False))`

## experiments/v2/corrective/collect.py
```python
ap.add_argument("--log_force", action="store_true")                 # main(); then: args.log_force = cli.log_force (before setup_isaac_env)
force_a = np.zeros((n_ep, T, 50), np.float32); fvalid = np.zeros((n_ep, T), np.int8)   # rollout(), with the other arrays
# inside `for t in range(T):`, first line (before conditional_sample => causal):
if getattr(inner, "log_force", False): force_a[bs:bs + na, t] = inner.force_log.cpu().numpy()[:na]; fvalid[bs:bs + na, t] = t > 0
# return dict: add  force=force_a, force_valid=fvalid  (+ meta: log_force=cli.log_force, force_layout string)
```

## Privileged labels (separate flag, validation only, never policy input)
sim.physx.contact_collection 0 -> 1; `acquire_net_contact_force_tensor` + `refresh_net_contact_force_tensor` after the loop;
index panda_hand / panda_leftfinger / panda_rightfinger and cube bodies (`get_actor_rigid_body_index(..., DOMAIN_ENV)`).

## Required checks before trusting it (GPU, after lease)
1. off vs off on one 16-env scenario batch -> determinism floor; 2. on vs off -> obs/eef/cube trajectories within floor;
3. static press test: F_ext vs privileged contact force on fingers.
