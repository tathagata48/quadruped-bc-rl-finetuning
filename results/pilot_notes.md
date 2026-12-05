# Pilot run (calibration only - seed 99, excluded from the reported seeds)

`V0_task`, 500k fine-tuning steps, evaluated with `scripts/evaluate.py` (4 episodes, deterministic).

| checkpoint | speed [m/s] | gait error [rad²] | trot index | fall rate |
|---|---|---|---|---|
| BC (start, 10 ep.) | 1.61 | 0.0010 | 0.85 | 0.0 |
| 100k | 1.72 | 0.0093 | 0.79 | 0.0 |
| 350k | 1.52 | 0.0436 | 0.10 | 1.0 |
| 450k | 1.70 | 0.0290 | 0.52 | 0.0 |
| 500k (final) | 1.46 | 0.0317 | 0.47 | 0.0 |

Observations used to fix the main protocol:
* Forgetting appears quickly (gait error ×9 after 100k steps, ×30 later) - H1 is testable with this budget.
* The speed gain is small and noisy at 500k steps, with a transient phase of falls -> main runs use 1M steps.

# Pilot 2 (Dec 5) - calibration of V1/V2/V3 (seed 99, excluded from the reported seeds)

## Reward-term magnitudes under the BC policy (`python scripts/measure_reward_terms.py`)

| | deterministic BC | BC + exploration noise (std 0.223) |
|---|---|---|
| falls (8 episodes) | 0 / 8 | **8 / 8** |
| task reward per step | 2.046 | 1.447 |
| V1/V2 style term (0.5 pose + 0.3 end-eff) | 0.758 (27.0 %) | 0.091 (5.9 %) |
| V3 anchor term (0.8, sigma 0.5) | 0.800 (28.1 %) | 0.102 (6.6 %) |

Decision: the style and anchor terms carry the same share of the reward in both conditions, so the
pre-registered weights were kept unchanged (no outcome-based tuning).
Observation: the PPO exploration noise alone makes the BC policy fall within 10 s. This is the same for
every variant, and it explains part of the early speed drop seen in all fine-tuning curves.

## Stability check, 300k steps (5 deterministic episodes per checkpoint)

| checkpoint | V1 speed | V1 gait err | V1 trot | V1 falls | V3 speed | V3 gait err | V3 trot | V3 falls |
|---|---|---|---|---|---|---|---|---|
| 100k | 1.01 | 0.0080 | 0.79 | 0.2 | 1.40 | 0.0091 | 0.82 | 0.2 |
| 200k | 1.14 | 0.0153 | 0.77 | 0.0 | 0.85 | 0.0166 | 0.77 | 0.2 |
| 300k | 1.52 | 0.0214 | 0.48 | 0.0 | 1.02 | 0.0220 | 0.73 | 0.2 |

Both variants train without errors. One seed and 5 episodes: these numbers are not results.
Run time: V3 is roughly 2x slower than V1 because every simulation step also runs the frozen BC network.
