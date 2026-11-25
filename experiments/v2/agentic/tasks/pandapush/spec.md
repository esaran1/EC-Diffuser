# Task spec: PandaPush-3 corrective controller (training-time data generation only)
## World (privileged simulator state available to the controller; never to the deployed policy)
- Table top: |x| <= 0.25 m, |y| <= 0.30 m. A cube whose centre leaves this box falls off and is unrecoverable.
- End-effector (EE) reach box: |x| <= 0.2675, |y| <= 0.3175 (commands outside are clipped).
- 3 cubes, side 3.5 cm, planar xy positions `cubes[3,2]`; goals `goals[3,2]`. A cube is solved when within 4 cm of its goal.
- EE position `ee[2]` (the hand is a ~2 cm finger pad at fixed height; it pushes cubes it touches).
## Action interface (identical to the learned policy; no teleporting, no physics shortcuts)
- Action a = [ax, ay, az] in [-1, 1]^3, az must be 0. Target = EE + 0.125 m * a_xy; the operational-space controller
  executes ~85-91% of the commanded displacement within one control step, along an approximately straight line.
## Measured contact facts (from policy rollouts in this simulator)
- P(cube moves > 3 mm during a step | min EE-cube-centre distance over the step):
  2-3 cm: 0.81, 3-3.5: 0.64, 3.5-4: 0.38, 4-4.5: 0.15, 4.5-5: 0.04, 5-5.5: 0.01.
- A cube is pushed along the EE motion direction when contacted; pushing a cube from the side between it and its goal
  drives it away from the goal.
## When you are invoked (trigger, already implemented by the framework)
- Target cube j is unsolved, < 10 cm from the table edge, still on the table, and the EE is within 6 cm of it on its GOAL
  side (cos(EE - cube, goal - cube) > 0.3): the learned policy is about to push it the wrong way, often off the table.
## Your job
Write `controller.py` defining
```python
class Controller:
    def __init__(self, j: int): ...           # j = index of the target cube
    t_reach: int | None                       # control step index at which you first start pushing the target toward its goal
    def act(self, ee, cubes, goals):          # numpy float arrays [2], [3,2], [3,2]; called once per control step
        return action, status                 # action: np.array([ax, ay, 0.]) in [-1,1]  or None when finished
```
Return `None` as the action when finished, with status one of: "pushed" (made at least ~3 push steps of progress),
"solved" (target within ~1.5 cm of goal), "no_reach" (failed to reach a pushing position within 12 steps),
"infeasible" (no safe push exists, e.g. cube too close to the edge to get behind it), "blocked" (no collision-free
motion), "timeout". While running, status may be any short phase string. Hand control back quickly: total
intervention <= ~17 steps.
## Requirements (validated automatically, gates fixed)
1. Never drive into the target from its goal side (no commanded motion toward the cube while the EE is within 5 cm of it on its goal side).
2. Never push the target off the table (escape <= 1%); do not move other cubes while repositioning (<= 2% of episodes); do not disturb solved cubes (<= 2%).
3. Reach a pushing position (behind the cube w.r.t. its goal) within 12 steps in >= 85% of trigger states; blocked+infeasible <= 15%.
4. Make goal progress once pushing (median > 0). Stay inside the reach box.
5. Allowed imports: numpy, math only. No file, network, process or system access. Deterministic.
