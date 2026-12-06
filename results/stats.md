| Variant | n | progress_speed | gait_error | trot_index | cot | fall_rate | stride_freq |
|---|---|---|---|---|---|---|---|
| BC (start) | - | 1.615 | 0.001 | 0.842 | 1.099 | 0.000 | 1.866 |
| V0 task only | 3 | 2.082 [2.001, 2.127] | 0.053 [0.050, 0.060] | 0.314 [0.289, 0.359] | 2.329 [2.137, 2.646] | 0.000 [0.000, 0.000] | 4.364 [4.112, 4.569] |
| V1 + style | 3 | 2.046 [1.854, 2.192] | 0.046 [0.043, 0.051] | 0.331 [0.294, 0.382] | 2.050 [1.841, 2.283] | 0.000 [0.000, 0.000] | 4.254 [4.169, 4.394] |
| V2 + decaying style | 3 | 2.070 [1.884, 2.239] | 0.051 [0.048, 0.055] | 0.349 [0.321, 0.378] | 2.424 [2.148, 2.667] | 0.000 [0.000, 0.000] | 4.322 [3.825, 4.644] |
| V3 + BC anchor | 3 | 1.895 [1.767, 2.072] | 0.045 [0.041, 0.048] | 0.292 [0.215, 0.378] | 2.287 [2.164, 2.361] | 0.033 [0.000, 0.100] | 4.530 [4.235, 5.100] |
| PPO from scratch (no IL) | 3 | 1.555 [0.772, 2.110] | 0.100 [0.095, 0.104] | 0.162 [0.107, 0.239] | 2.670 [2.468, 2.802] | 0.233 [0.000, 0.600] | 5.580 [3.937, 6.451] |

Pairwise Welch t-tests on final checkpoints (Holm-corrected p per metric):

| metric | comparison | mean diff | p (Holm) |
|---|---|---|---|
| progress_speed | V0_task − V1_style | +0.036 | 1.0000 |
| progress_speed | V0_task − V2_style_decay | +0.011 | 1.0000 |
| progress_speed | V0_task − V3_anchor | +0.187 | 1.0000 |
| progress_speed | V0_task − V_scratch | +0.527 | 1.0000 |
| progress_speed | V1_style − V2_style_decay | -0.024 | 1.0000 |
| progress_speed | V1_style − V3_anchor | +0.151 | 1.0000 |
| progress_speed | V1_style − V_scratch | +0.491 | 1.0000 |
| progress_speed | V2_style_decay − V3_anchor | +0.176 | 1.0000 |
| progress_speed | V2_style_decay − V_scratch | +0.516 | 1.0000 |
| progress_speed | V3_anchor − V_scratch | +0.340 | 1.0000 |
| gait_error | V0_task − V1_style | +0.007 | 0.7646 |
| gait_error | V0_task − V2_style_decay | +0.003 | 1.0000 |
| gait_error | V0_task − V3_anchor | +0.008 | 0.7646 |
| gait_error | V0_task − V_scratch | -0.047 | 0.0043 |
| gait_error | V1_style − V2_style_decay | -0.005 | 0.7646 |
| gait_error | V1_style − V3_anchor | +0.001 | 1.0000 |
| gait_error | V1_style − V_scratch | -0.054 | 0.0009 |
| gait_error | V2_style_decay − V3_anchor | +0.005 | 0.7646 |
| gait_error | V2_style_decay − V_scratch | -0.049 | 0.0009 |
| gait_error | V3_anchor − V_scratch | -0.055 | 0.0009 |
| cot | V0_task − V1_style | +0.279 | 1.0000 |
| cot | V0_task − V2_style_decay | -0.095 | 1.0000 |
| cot | V0_task − V3_anchor | +0.042 | 1.0000 |
| cot | V0_task − V_scratch | -0.341 | 1.0000 |
| cot | V1_style − V2_style_decay | -0.374 | 1.0000 |
| cot | V1_style − V3_anchor | -0.237 | 1.0000 |
| cot | V1_style − V_scratch | -0.620 | 0.2121 |
| cot | V2_style_decay − V3_anchor | +0.137 | 1.0000 |
| cot | V2_style_decay − V_scratch | -0.246 | 1.0000 |
| cot | V3_anchor − V_scratch | -0.383 | 0.3908 |
