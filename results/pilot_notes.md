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
