"""Inference-time movement cap + substep probe for the IsaacPandaPush OSC interface.

Action semantics (traced; see ledger S5_action_semantics):
  policy a (3, unnormalised) -> wrapper appends [0,0,0,-1] (no rotation, gripper closed)
  -> env clamps every dim to [-1, 1] (clipActions=1, actionScale unused for OSC)
  -> OSCController.scale_command: dpos = 0.125 m * a  (input [-1,1] -> output [-0.125, 0.125] m per axis)
  -> goal_pos = CURRENT MEASURED eef pos + dpos, clamped to table limits
     (x +-0.2675, y +-0.3175, z in [table+0.02, table+0.035] -> z is pinned to a 1.5 cm band)
  -> 20 physics substeps (control 3 Hz, sim 60 Hz) of OSC torque control (kp 150) toward goal_pos.
So the physical command is a world-frame Cartesian target DISPLACEMENT of the end-effector relative to its
current measured position, re-anchored every control step (no accumulation across steps). The meaningful
constrained variable is the planar commanded displacement ||dpos_xy|| = 0.125 * ||clip(a)_xy||; z is
already bounded by the controller's position limits and is left unchanged.
"""
import numpy as np

OSC_M_PER_UNIT = 0.125          # panda_controller OSC output_max / input_max
EPS = 1e-9


def cap_xy(a, d_max_m):
    """Norm-preserving cap of the commanded planar EE displacement.
    a: (B, 3) unnormalised policy action (env units). d_max_m: None (disabled -> returns `a` itself) or metres.
    Clamps to [-1, 1] first, exactly as the env does, so the capped direction is the EXECUTED direction."""
    if d_max_m is None:
        return a
    out = np.clip(np.asarray(a, np.float32), -1.0, 1.0).copy()
    d = OSC_M_PER_UNIT * np.linalg.norm(out[:, :2], axis=-1)
    lim = np.broadcast_to(np.asarray(d_max_m, np.float32), d.shape)
    f = np.where(d > lim, lim / np.maximum(d, EPS), 1.0).astype(np.float32)   # rows within the cap are untouched
    out[:, :2] *= f[:, None]
    return out


def parse_head(hd):
    """4th config field tokens joined by '-': 'joint' | 'tau0.5' | 'cap3.0' (cm) | 'probe' | 'rep1' (no-op label) | 'med8' (8-plan medoid) | combos, or an ID head name."""
    opts = dict(tau=1.0, cap_m=None, probe=False, id_head=None, rep=None, med_k=1, cand_k=1)
    if hd in (None, "joint"):
        return opts
    for tok in hd.split("-"):
        if tok.startswith("tau"):
            opts["tau"] = float(tok[3:])
        elif tok.startswith("cap"):
            opts["cap_m"] = float(tok[3:]) / 100.0
        elif tok == "probe":
            opts["probe"] = True
        elif tok.startswith("med"):              # K-sample plan consensus (medoid), see medoid_index
            opts["med_k"] = int(tok[3:])
        elif tok.startswith("cand"):             # log K candidates, EXECUTE candidate 0 (baseline action)
            opts["cand_k"] = int(tok[4:])
        elif tok.startswith("rep"):              # replicate label only: identical code path (determinism checks)
            opts["rep"] = int(tok[3:])
        else:
            assert opts["id_head"] is None, hd
            opts["id_head"] = tok
    return opts


class SimProbe:
    """Records EE / cube state at every physics substep of an env.step without changing the simulation:
    a proxy around inner.gym intercepts simulate() and copies the tensors that the env's own _refresh()
    just updated (no extra refresh / simulate calls). Record k of a step = state before substep k, i.e.
    record 0 = state at the start of the control step. Active only between begin() and end()."""

    def __init__(self, inner):
        self.inner, self.real = inner, inner.gym
        self.active, self.buf, self.goal = False, [], None
        probe = self

        class _Proxy:
            def __getattr__(self, n):
                return getattr(probe.real, n)

            def simulate(self, sim):
                if probe.active:
                    probe._record()
                return probe.real.simulate(sim)
        inner.gym = _Proxy()
        self.keys = list(inner._obj_state_dict)

    def _record(self):
        i = self.inner
        cubes = [i._obj_state_dict[k] for k in self.keys]                  # (nE, 13) views
        self.buf.append((i._eef_state[:, :3].clone(), i._eef_state[:, 7:10].clone(),
                         [c[:, :3].clone() for c in cubes], [c[:, 7:10].clone() for c in cubes]))
        if self.goal is None:
            self.goal = self.inner.controller.goal_pos.clone()             # OSC target set in pre_physics_step

    def begin(self):
        self.active, self.buf, self.goal = True, [], None

    def end(self):
        """-> dict of numpy arrays for this control step: ee_pos (nE,K,3), ee_vel, cube_pos (nE,K,n,3), cube_vel, goal_pos (nE,3)."""
        self.active = False
        import torch
        ee = torch.stack([b[0] for b in self.buf], 1); ev = torch.stack([b[1] for b in self.buf], 1)
        cp = torch.stack([torch.stack(b[2], 1) for b in self.buf], 1); cv = torch.stack([torch.stack(b[3], 1) for b in self.buf], 1)
        return dict(ee_pos=ee.cpu().numpy(), ee_vel=ev.cpu().numpy(), cube_pos=cp.cpu().numpy(),
                    cube_vel=cv.cpu().numpy(), goal_pos=self.goal.cpu().numpy())

    def uninstall(self):
        self.inner.gym = self.real


def consensus_noise_realization(R, k):
    """Noise realization id of consensus sample k: sample 0 is the baseline draw itself (so K=1 == baseline)."""
    return R if k == 0 else 1000 * k + R


def medoid_index(plans):
    """plans: [K, B, L] (normalised planned action sequences). Returns [B] index of the medoid plan: the sample
    with the smallest summed L2 distance to the other K-1 samples (ties -> lowest k, i.e. the baseline sample)."""
    import torch
    d = torch.cdist(plans.permute(1, 0, 2).float(), plans.permute(1, 0, 2).float())   # [B, K, K]
    return d.sum(-1).argmin(-1)
