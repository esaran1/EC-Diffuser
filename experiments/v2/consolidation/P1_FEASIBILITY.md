# P1 feasibility (CPU only, 0 GPU-h): outcome-model-guided contact selection

The protocol was recorded before the analysis (`consolidation/plan_p1_feasibility.json`). Results are in `results/p1_feasibility.json`.

**Verdict: P1 is closed.** The registered rule is not met. No deployable reranker was trained.

## Setup

- **Candidates.** 16 independent noise draws per state from the frozen policy, first action only.
  - PushT: 600 held-out difficult states of the 500k baseline (seed 9990), split into three classes:
    - S1: position within 3 cm, yaw off by more than 0.5 rad;
    - S2: stalled contact;
    - S3: executed with the wrong torque.
  - PandaPush: 249 difficult ctl10k states from its own D0–D7 logs.
- **Physical usefulness** comes from an outcome model trained on executed transitions of *other* runs and validated on held-out executed transitions.
  - PushT: AUROC 0.95 for productive steps, Spearman 0.56 near contact.
  - PandaPush: AUROC 0.97, Spearman 0.92 near contact.
- **The oracle is cross-fitted:** candidates are picked by a model trained on one half of the training runs and scored by a model trained on the other half.
- **The deployable selector** sees DLP only.
  - PushT: DLP-probe estimates of T, goal and EE pose. The EE probe's held-out median error is 0.52 cm.
  - PandaPush: DLP grid encodings.

## Results (K = 16; K = 8 is similar)

| | PushT | PandaPush |
|---|---|---|
| States with at least one goal-correct torque / goal-directed push | 87% (near contact) | 12% |
| Mean share of goal-correct candidates | 0.38 (below chance) | 0.11 |
| Both torque directions present among candidates | 86% | — |
| Diversity: mean pairwise distance vs mean command size (action units) | 0.16 vs 0.22 | 0.10 vs 0.53 (near-identical) |
| States with at least one physically useful candidate (validated model) | 22% | 18% |
| Oracle gain over a random candidate (cross-fitted) | +0.14 normalised progress per step | +0.35 cm-units |
| Oracle pick useful | 22% of states | 18% |
| Share of the oracle gain the DLP-only selector recovers | 81% | 52% |
| Executed action's actual progress | 0.02 | −2.1 (escapes included) |

**Inference cost.** K candidates multiply sampling compute roughly K-fold. On PandaPush the recorded K = 8 run took 276 ms per step against 34 ms (8.1×).

**Coverage versus selection.**
- In PushT, both torque directions appear among the candidates, but few candidates make physical progress within one step.
- In PandaPush, the candidates mostly repeat the same action.
- The bottleneck is what the policy generates. The DLP selector would recover most of the oracle's gain in PushT, but that gain is small.

**Limits.**
- Progress is measured one step ahead; the multi-step value of repositioning is not measured.
- Oracle figures are upper bounds, not policy results.

## P2 premise (descriptive, logged states)

When the policy's hand is on the goal-correct torque side, yaw error over the next 5 steps:

| | Correct side | Wrong side |
|---|---|---|
| Policy, mean change | −0.08 rad (30% improve by > 0.1) | +0.05 rad (14%) |
| Expert, mean change | −0.26 rad (60%) | −0.17 rad (42%) |

Contact side matters, but it does not explain the whole gap.

## Minimal P2 diagnostic (not run; needs approval; about 0.25 GPU-h)

**Contact handoff.**
- **Trigger:** a PushT episode run by the frozen policy reaches S1.
- **Treatment:** the r2 expert takes over only to approach its own planned contact point, for at most 12 steps, then hands back.
- **Control:** the same takeover targeting the mirrored contact on the opposite side.
- **Measures:** after hand-back, the policy's 30-step yaw progress, the share of its rotations toward the goal, and full-pose success at step 150.
- **Size:** 192 episodes per arm on a fresh seed.
- **Status:** this is a hybrid diagnostic, never a policy result.
- **Interpretation:** if correct placement does not produce useful goal-directed rotation by the policy, contact selection is not sufficient, and P2 should not be built.
