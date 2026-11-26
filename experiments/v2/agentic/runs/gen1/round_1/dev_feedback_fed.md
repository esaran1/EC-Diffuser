

# Simulator DEVELOPMENT feedback for round 0 (physics rollouts on development scenarios V0-V3 only)
Round 0 was run as the corrective controller inside the real physics simulator (the learned policy drives; your
controller takes over at each trigger state; at most 17 steps; then the policy resumes). 150 triggers. Automated
summary (geometry classes computed at the trigger state: `geometrically_feasible` = an edge-safe push point exists
within 80 deg of goal-ward, inside the reach box, with no other cube within 5 cm of it):
```json
{
 "n_triggers": 150,
 "status_counts": {
  "solved": 13,
  "pushed": 80,
  "no_reach": 19,
  "infeasible": 37,
  "null": 1
 },
 "reach12": 0.6466666666666666,
 "declined_partition": {
  "no_reach": {
   "geometrically_feasible": 18,
   "unrecoverable": 1
  },
  "infeasible": {
   "geometrically_feasible": 32,
   "unrecoverable": 5
  }
 },
 "declined_geometrically_feasible_frac": 0.8928571428571429,
 "geometry_all_triggers": {
  "unrecoverable": 7,
  "no_edge_safe_push": 0,
  "push_point_occluded": 0,
  "geometrically_feasible": 143
 },
 "reached": {
  "n": 97,
  "push_steps_median": 3.0,
  "goal_gain_median": 0.04500669479578481,
  "gain_per_push_step_median": 0.01818691861840649,
  "motion_cos_median": 0.964639787192457
 },
 "goal_gain_all_triggers_median": 0.025209979299726168
}
```
Where declines happen (automated attribution of round 0's own candidate filters, recomputed at the trigger states):
- 35 of 37 `infeasible` verdicts are returned at step 0 by `_select` (no push candidate survives).
  In 29 of them every candidate is rejected by the target-SWEEP clearance test (another cube within 4.7-5.2 cm of the
  straight 8 cm sweep of the target cube, or of the EE sweep); in 6 the push point itself is within 5 cm of another cube.
  The task geometry admits an edge-safe, unoccluded push point in 32 of the 37.
- All 19 `no_reach` segments used the full 12-step reach budget (target edge distance median 5.9 cm).
- Reached segments: median 3 push steps, median goal gain 4.5 cm, 1.8 cm per push step, cube-motion/goal cosine 0.96:
  pushes are well aimed but short.
In the physics rollouts escape and harm were rare (they are not the problem); the problems are declined corrections
on feasible states, reach-budget exhaustion, and short pushes.
Example declined trigger states (ee, cubes, goals in metres; target index):
```json
{
"geometrically_feasible": [
{
"ee": [
-0.1879,
0.0764
],
"cubes": [
[
-0.2178,
0.0305
],
[
-0.0988,
0.1338
],
[
0.129,
-0.1361
]
],
"goals": [
[
-0.1774,
0.0496
],
[
0.1383,
-0.0727
],
[
0.0514,
0.0883
]
],
"target": 0,
"status": "no_reach",
"steps": 10
},
{
"ee": [
-0.1307,
-0.0207
],
"cubes": [
[
-0.1516,
-0.0525
],
[
0.1068,
0.003
],
[
-0.1624,
0.0082
]
],
"goals": [
[
-0.1654,
-0.0342
],
[
0.1158,
0.0144
],
[
-0.1114,
-0.1351
]
],
"target": 2,
"status": "infeasible",
"steps": 3
},
{
"ee": [
0.1539,
-0.0119
],
"cubes": [
[
-0.2317,
0.246
],
[
0.1847,
0.0214
],
[
0.1494,
0.0253
]
],
"goals": [
[
-0.1774,
0.0496
],
[
0.1383,
-0.0727
],
[
0.0514,
0.0883
]
],
"target": 1,
"status": "infeasible",
"steps": 0
},
{
"ee": [
-0.108,
0.1938
],
"cubes": [
[
-0.0454,
0.2289
],
[
0.0903,
-0.0418
],
[
-0.083,
0.221
]
],
"goals": [
[
-0.0922,
-0.1254
],
[
0.0564,
-0.1924
],
[
-0.0829,
0.1752
]
],
"target": 2,
"status": "infeasible",
"steps": 0
},
{
"ee": [
0.1678,
-0.0186
],
"cubes": [
[
0.132,
-0.0648
],
[
0.0903,
-0.0418
],
[
0.1752,
-0.0518
]
],
"goals": [
[
-0.0922,
-0.1254
],
[
0.0564,
-0.1924
],
[
-0.0829,
0.1752
]
],
"target": 2,
"status": "infeasible",
"steps": 0
},
{
"ee": [
0.1443,
-0.1292
],
"cubes": [
[
0.149,
-0.0729
],
[
-0.071,
0.1453
],
[
0.1695,
-0.1084
]
],
"goals": [
[
0.1092,
0.0766
],
[
-0.0523,
0.0849
],
[
0.1171,
-0.086
]
],
"target": 2,
"status": "infeasible",
"steps": 0
},
{
"ee": [
0.0858,
0.1638
],
"cubes": [
[
0.0607,
0.1768
],
[
0.0937,
0.2107
],
[
0.1577,
-0.0443
]
],
"goals": [
[
0.0301,
0.1652
],
[
0.1091,
0.1589
],
[
0.0927,
-0.0605
]
],
"target": 1,
"status": "infeasible",
"steps": 0
},
{
"ee": [
-0.0656,
0.2014
],
"cubes": [
[
-0.0415,
0.1759
],
[
0.074,
0.1561
],
[
-0.0208,
0.2082
]
],
"goals": [
[
-0.0142,
0.1664
],
[
0.0978,
0.1749
],
[
-0.0687,
0.0614
]
],
"target": 2,
"status": "infeasible",
"steps": 0
}
]
}
```
# Confirmation criteria (evaluated once on fresh scenarios; all triggers are the denominator)
productive correction (target ends >= 2 cm closer to its goal, no target escape, no harm to solved cubes) >= 60%;
reach push contact within 12 steps (or solve) >= 70%; escape <= 5%; harm <= 10%; safe disengage >= 90%;
hybrid episode success > policy-only. The interface/contract and the sandbox rules are unchanged.
This is round 1 (one revision). Revise the controller using the task specification and this feedback. Keep what is
safe; do not trade safety for reach. Explain the changes in a comment at the top.
