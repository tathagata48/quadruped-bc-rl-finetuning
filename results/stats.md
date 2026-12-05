| Variant | n | progress_speed | gait_error | trot_index | cot | fall_rate | stride_freq |
|---|---|---|---|---|---|---|---|
| BC (start) | - | 1.615 | 0.001 | 0.842 | 1.099 | 0.000 | 1.866 |
| V0 task only | 3 | 2.082 [2.001, 2.127] | 0.053 [0.050, 0.060] | 0.314 [0.289, 0.359] | 2.329 [2.137, 2.646] | 0.000 [0.000, 0.000] | 4.364 [4.112, 4.569] |
| PPO from scratch (no IL) | 3 | 1.555 [0.772, 2.110] | 0.100 [0.095, 0.104] | 0.162 [0.107, 0.239] | 2.670 [2.468, 2.802] | 0.233 [0.000, 0.600] | 5.580 [3.937, 6.451] |

Pairwise Welch t-tests on final checkpoints (Holm-corrected p per metric):

| metric | comparison | mean diff | p (Holm) |
|---|---|---|---|
| progress_speed | V0_task − V_scratch | +0.527 | 0.3203 |
| gait_error | V0_task − V_scratch | -0.047 | 0.0006 |
| cot | V0_task − V_scratch | -0.341 | 0.1591 |
