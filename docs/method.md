# Method (technical description of the repository)

## 1. Robot, simulator and control

* **Robot:** Laikago quadruped (25.6 kg, 12 actuated joints: abduction, hip, knee per leg), URDF
  `laikago/laikago_toes_limits.urdf` from `pybullet_data`.
* **Simulation:** PyBullet, 240 Hz, ground friction 1.0.
* **Low-level control:** joint-space PD, τ = kp(q* − q) − kd·q̇, kp = 220, kd = 2, |τ| ≤ 40 N·m,
  evaluated at every physics step; the policy sets q* at 30 Hz (8 physics steps per action).
* **Termination:** base height < 0.22 m, |roll| or |pitch| > 0.8 rad, or any non-foot link touching the ground.
* **Observation (47-D):** gravity direction in the body frame (3), body angular velocity (3), body linear
  velocity (3), joint angles relative to the nominal pose (12), joint velocities (12), previous action (12),
  gait clock sin/cos of the reference phase (2).

## 2. Reference motion

The `dog_trot` clip (Peng et al. 2020) is 33 frames at 60 Hz (0.53 s per cycle, 1.75 m/s). Frames are
interpolated linearly (joints, root position) and by slerp (root orientation); when the clip wraps, the
root translation of one cycle is added so the reference keeps moving forward.

## 3. Stage 1 - expert (a tool to generate demonstrations)

Residual policy: q* = q_ref(t + Δt) + 0.3·a, a ∈ [−1, 1]^12. DeepMimic-style imitation reward

r = 0.5 r_pose + 0.05 r_joint-vel + 0.2 r_end-effector + 0.15 r_root + 0.1 r_root-vel,

each term an exponential of a squared tracking error. Reference-state initialisation (random phase) and
early termination are used. Tracking a dynamic trot open-loop with PD control fails within ~1 s, and
learning it from scratch needs ~10⁸ samples in the original work. To make it affordable on a CPU, an
**assistive-force curriculum** is used: during training a virtual torque −α(K_p·[roll, pitch] + K_d·ω)
acts on the base, with α annealed linearly from 0.3 to 0 over the first 60 % of training. The expert is
evaluated, and used, without any assistance.

## 4. Stage 2 - behaviour cloning (`imitation` library: BC + DAgger)

The studied policy uses **absolute** actions, q* = q_nom + 0.8·a (q_nom = mean pose of the clip), so it can
later be fine-tuned with any reward. The expert acts in residual mode, so it is wrapped as an `imitation`
expert policy (`ResidualExpertAdapter`, a `NonTrainablePolicy`) whose label is the expert's joint target
converted to an absolute action. The label is a function of the student's observation only: the gait clock
gives the reference phase, and the previous-action slot gives the previous joint target.

Training uses `imitation.algorithms.dagger.SimpleDAggerTrainer` with `bc.BC`: round 0 collects pure expert
demonstrations (β = 1), later rounds execute the student with probability 1 − β (β = 1, 2/3, 1/3, 0, ...)
and relabel the visited states with the expert. After every round, BC (negative log-likelihood + small
entropy bonus) is trained on all aggregated data. Total: 90k environment steps, 15k per round (6 rounds).
The policy is an SB3 `ActorCriticPolicy` (MLP 256-256, tanh), copied into a PPO model so that stage 3
starts from exactly these weights.

## 5. Stage 3 - RL fine-tuning (the studied intervention)

PPO from the BC weights. All variants: identical PPO settings, exploration noise (log σ = −1.5),
1 M environment steps, critic warm-up (≈40k steps with the actor frozen, so the randomly initialised value
function does not destroy the BC policy in the first updates), 10 checkpoints for the forgetting curves.
Shared task reward: forward velocity (clipped at 4 m/s) + 0.5 alive − 0.2 (lateral velocity² + yaw rate²)
− torque² penalty − action-rate penalty. Variants add:

* `V1_style`: 0.5 r_pose + 0.3 r_end-effector (phase-locked to the reference clock);
* `V2_style_decay`: the same, linearly decayed to 0 at 50 % of training;
* `V3_anchor`: 0.8·exp(−‖a − π_BC(s)‖² / 0.5²), with π_BC the frozen BC policy.
* `V_scratch` (control): the `V0` reward, but PPO starts from random weights of the same architecture.

## 6. Metrics

* **Gait-naturalness error** - min over cadence ratio c ∈ [0.5, 2.5] and phase offset φ of the mean squared
  joint-angle error between the rollout (after a 2 s transient) and the reference cycle replayed at
  cadence c and phase φ. Invariant to phase and to stepping faster or slower; sensitive to gait *shape*.
  Verified on synthetic data (`tests/test_core.py`): a shifted, 1.4× faster reference gives ≈ 0 error and
  the correct cadence; random joint trajectories give > 50× larger error.
* **Trot index** - fraction of time both diagonal leg pairs have equal contact states (reference: 0.75).
* **Duty factor, stride frequency, cost of transport, fall rate, speed** - see `src/quadft/metrics.py`.
