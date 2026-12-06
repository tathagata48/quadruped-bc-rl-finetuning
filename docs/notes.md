# Learning notes

## Day 1 (Dec 3)
- Set up WSL2 Ubuntu, venv and pinned dependencies (imitation 1.0.1 needs SB3 2.2.1 + gymnasium 0.29.1).
- Weights/logs are in .gitignore -> they go to a GitHub Release, not git.
- Day 3: replaying the reference with PD control falls after ~28 steps (~1 s) -> the expert needs RL

## Dec 5 - first fine-tuning results (V0_task, V_scratch; 3 seeds each, 1M steps)

Run time: ~1 h 40 min per run on the laptop (WSL2, 2.8 GB RAM), 6 runs overnight.

| | BC (start) | V0 task only | V_scratch (no IL) |
|---|---|---|---|
| speed [m/s] | 1.62 | 2.08 [2.00, 2.13] | 1.56 [0.77, 2.11] |
| gait error | 0.001 | 0.053 [0.050, 0.060] | 0.100 [0.095, 0.104] |
| trot index | 0.84 | 0.31 | 0.16 |
| cost of transport | 1.10 | 2.33 | 2.67 |
| stride freq [Hz] | 1.87 | 4.36 | 5.58 |
| fall rate | 0 | 0 | 0.23 |

H1 (forgetting) - supported:
- V0 got ~29 % faster than BC but lost the natural gait: gait error ~50x the BC level,
  trot index 0.84 -> 0.31, twice the energy per metre, stepping 2.3x faster.
- When does the gait error rise (early or gradually)? -> from forgetting_curves.png: ...

H4 (value of imitation learning) - partly supported:
- Gait clearly worse without IL: gait error 0.100 vs 0.053 (Welch, Holm p = 0.0006).
- Speed lower on average (1.56 vs 2.08) but not significant (p = 0.32): large spread between seeds.
- Scratch is less reliable: 23 % falls vs 0 % for V0.
- Surprise: scratch DID learn to move forward in 1M steps - I expected it not to walk at all.

Measurement check:
- The gait-error cadence search was limited to 2.5x the reference; scratch steps at ~3x.
  Widened to 4x and recomputed: scratch 0.104 -> 0.100, V0 unchanged -> conclusions hold.

Warnings seen:
- "Mean of empty slice" during analysis = checkpoints where all episodes fell within 2 s
  (mostly early scratch checkpoints) -> gait metrics NaN by design, speed/fall rate still valid.

Videos (seed 0):
- BC: ...
- V0: ...
- V_scratch: ...

Limitations to mention:
- Only 3 seeds -> wide CIs, low power; "not significant" = not enough evidence.

### Forgetting curves + videos (Dec 5)
- Speed: V0 first DROPS (1.6 -> ~0.56 m/s at 200k), recovers, passes BC only after ~700k, 2.08 at 1M (still rising).
- Gait error V0 rises roughly linearly (0.014 @100k, 0.024 @200k, 0.053 @1M) -> "most forgetting early" NOT supported for gait shape.
- Trot index collapses early (0.84 -> 0.61 in first 100k), then slides to ~0.31 -> rhythm breaks early, joint shape drifts gradually.
- Scratch: no gait metrics before 200k (falls < 2 s); gets LESS natural as it gets faster (0.065 -> 0.10).
- Pareto: all fine-tuned runs far right of BC; nothing fast AND natural -> question for V1-V3. V0 seeds tight, scratch scattered.
- Videos: BC = compact regular trot like the dog. V0 = wide sprawled stance, legs thrown far forward/back/sideways, lower body, irregular -> scrambling/lunging, not a trot. Scratch = stiff straight "stilt" legs, body turned vs travel direction, bouncing, tips at the end.

### Full results, all 5 variants (Dec 6)
- All BC-initialised variants dip in speed early, then recover to ~1.9-2.1 m/s. Dip depth: V0 0.56 > V2 ~0.78 > V3 ~0.88 > V1 ~1.24 -> style reward softens the early collapse most.
- Gait error: V0 highest throughout; V1/V3 consistently slightly lower from ~200k (small, n.s. at the end, p=0.76).
- V2 tracks V1/V3 while style is on (<500k), then rises towards V0 after it fades -> H3 qualitatively consistent, not significant.
- Trot index: V0 loses rhythm fastest (0.61 at 100k vs ~0.65-0.71 for V1-V3); all reach ~0.3 later -> protections delay, don't prevent.
- Pareto: no run near BC; V3 most natural but slower; V1 best single run (0.044, 2.19 m/s); scratch far right.
- Mechanism: protective terms ~6 % of reward under noise; BC gait falls 8/8 even at noise std 0.05 -> RL must change the gait to survive exploration.
- H1 supported, H2 not supported (at tested weights), H3 inconclusive/qualitatively consistent, H4 supported for gait quality, not for speed.

### Videos V1/V2/V3 (seed 0, Dec 6)
- V1, V2, V3 look like V0: wide sprawled stance, legs reaching far forward/back, level low body, irregular scrambling stride - not the BC diagonal trot.
- Differences between V1-V3 and V0 are not visible by eye; they only show in the metrics (gait error slightly lower).
- V3 seed 0 episode 0 falls after ~2.8 s (the one fall in V3's 30 evaluation episodes, fall rate 0.033) -> use seed 1 for the demo video.
