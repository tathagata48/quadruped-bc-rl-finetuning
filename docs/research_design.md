# Research design (fixed before running the fine-tuning experiments)

**Topic:** Research on Imitation Learning and RL Fine-tuning for a Quadruped Maneuver
**Question:** When a behaviour-cloned (BC) trotting policy is fine-tuned with PPO to run faster, does it
*forget* the natural gait it learned from demonstrations, and which reward design prevents that while
still increasing speed?

## 1. Pipeline

1. **Reference motion** - dog trot clip from Peng et al. (2020) `motion_imitation`, Laikago robot.
2. **Expert (tool, not studied)** - privileged PPO policy that tracks the clip with residual actions.
3. **BC policy (pre-training)** - an absolute-action policy cloned from expert rollouts (with DAgger-style relabelling).
4. **RL fine-tuning (studied)** - PPO starting from the BC weights, objective = run faster.

## 2. Variants (only the reward differs)

| ID | Reward during fine-tuning | Idea |
|---|---|---|
| `V0_task` | forward velocity + alive − lateral drift − torque − action rate | plain fine-tuning (forgetting expected) |
| `V1_style` | V0 + λ·imitation (pose + end-effector, phase-locked) | constant style reward |
| `V2_style_decay` | V0 + λ(t)·imitation, λ decays linearly to 0 by 50 % of training | anchor first, then free |
| `V3_anchor` | V0 + β·exp(−‖a − π_BC(s)‖²/σ²) | stay close to the frozen BC policy's actions |
| `V_scratch` (control) | V0, but PPO starts from **random weights** (no imitation learning) | what does BC pre-training buy? |

Same network, initial weights (the BC policy), PPO hyper-parameters, environment steps and seeds for all variants.

## 3. Hypotheses

* **H1 (forgetting exists).** `V0_task` increases forward speed relative to BC, but its gait-naturalness
  error rises significantly above the BC level, and most of the rise happens early in fine-tuning.
* **H2 (anchoring prevents forgetting).** `V1_style` and `V3_anchor` keep gait-naturalness error within
  25 % of the BC level while still increasing speed above BC.
* **H3 (decay re-introduces forgetting).** In `V2_style_decay` the naturalness error stays low while
  λ > 0 and rises after the anchor is removed - i.e. the anchor must persist, not just initialise.

* **H4 (value of imitation learning).** With the same reward and budget, PPO from scratch (`V_scratch`) reaches
  lower speed and a much higher gait-naturalness error than every BC-initialised variant.

## 4. Metrics (evaluated on deterministic policies, 10 episodes × 10 s each)

* **Speed** (primary) - distance travelled in the 10 s episode / 10 s [m/s]; a fall ends the episode early, so
  falling counts as slow. Steady-state velocity after 2 s is reported as a secondary measure.
* **Gait-naturalness error** (phase-free) - minimum over cyclic phase shifts and cadence of the mean squared
  joint-angle error between one policy gait cycle and the reference cycle. Lower = more natural.
* **Trot index** - fraction of time diagonal leg pairs (FR-RL, FL-RR) have the same contact state.
* **Duty factor** - stance fraction per foot (reference ≈ value from the clip).
* **Cost of transport** - mechanical energy / (m·g·distance).
* **Fall rate** - fraction of episodes terminated early.

## 5. Statistics

* *Addendum before the main runs:* the `V_scratch` control (H4) and the distance-based speed definition were
  added after the calibration pilot and before any reported run.
* 3 seeds per variant (seed = PPO seed + environment seed). *Changed from 5 before any main run because of the CPU compute budget (one run ≈ 1.5 h on the author's laptop); reported as a limitation.*
* Report mean ± 95 % bootstrap CI over seeds; compare variants with Welch's t-test (α = 0.05),
  Holm correction across the pairwise comparisons per metric.
* "Forgetting curve": naturalness error vs fine-tuning steps (checkpoints every 10 % of training).
* Pareto plot: speed vs naturalness error, one point per seed.

## 6. Threats to validity (addressed in the report)

* Expert quality bounds BC quality - report the expert's own tracking metrics.
* Equal budgets: every variant gets identical environment steps and wall-clock-independent settings.
* Reward-scale confound: λ and β are fixed before the main runs from a small pilot on seed 99 (not reported seeds).
* Simulation only (PyBullet); no claim about hardware.
