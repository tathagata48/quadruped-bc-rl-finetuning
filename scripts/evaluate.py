"""Evaluate a saved policy (expert, BC or fine-tuned checkpoint) with the study's gait metrics.

Usage:
  python scripts/evaluate.py --policy models/bc/bc_policy.zip --mode absolute
  python scripts/evaluate.py --policy models/finetune/V0_task/seed0/final.zip --out results/x.json
  python scripts/evaluate.py --reference          # metrics of the kinematic reference itself
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from stable_baselines3 import PPO

from quadft.common import repo_path
from quadft.env import QuadrupedEnv
from quadft.metrics import duty_factor, gait_naturalness_error, reference_cycle, stride_frequency, trot_index

CLIP = "data/motions/dog_trot.txt"
WARMUP_STEPS = 60          # ignore the first 2 s (transient from the reset state)


def run_episodes(policy_fn, mode, n_episodes=10, episode_steps=300, record_video=None):
  env = QuadrupedEnv(repo_path(CLIP), action_mode=mode, episode_steps=episode_steps, random_init_phase=False)
  ref_cyc = reference_cycle(env.clip)
  rows, frames = [], []
  for ep in range(n_episodes):
    t0 = env.clip.duration * ep / n_episodes
    obs, _ = env.reset(seed=1000 + ep, options={"t0": t0})
    done, fell = False, False
    while not done:
      obs, _, term, trunc, info = env.step(policy_fn(env, obs))
      if record_video is not None and ep == 0 and env.steps % 2 == 0:
        frames.append(env.render())
      done, fell = term or trunc, term
    st = info["episode_stats"]
    q = np.array(env.ep["q"])[WARMUP_STEPS:]
    c = np.array(env.ep["contacts"])[WARMUP_STEPS:]
    vx = np.array(env.ep["vx"])[WARMUP_STEPS:]
    if len(q) >= 30:
      gne, cad, _ = gait_naturalness_error(q, env.ctrl_dt, env.clip.duration, ref_cyc)
    else:
      gne, cad = np.nan, np.nan
    rows.append({"episode": ep, "fell": bool(fell), "steps": st["steps"], "speed": st["speed"],
                 "progress_speed": st["distance"] / (episode_steps * env.ctrl_dt),
                 "steady_speed": float(vx.mean()) if len(vx) else np.nan, "distance": st["distance"],
                 "cot": st["cot"], "gait_error": gne, "cadence_ratio": cad,
                 "trot_index": trot_index(c), "duty_factor": duty_factor(c).tolist(),
                 "stride_freq": stride_frequency(c, env.ctrl_dt)})
  env.close()
  if record_video is not None and frames:
    import imageio
    imageio.mimsave(record_video, frames, fps=15)
  return rows


def summarize(rows):
  keys = ["speed", "progress_speed", "steady_speed", "distance", "cot", "gait_error", "cadence_ratio", "trot_index", "stride_freq"]
  s = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
  s["fall_rate"] = float(np.mean([r["fell"] for r in rows]))
  s["duty_factor"] = np.nanmean([r["duty_factor"] for r in rows], axis=0).tolist()
  return s


def policy_from_zip(path):
  model = PPO.load(path, device="cpu")
  return lambda env, obs: model.predict(obs, deterministic=True)[0]


def reference_metrics():
  """Metrics of the kinematic reference (contacts from toe height), for calibration of the scales."""
  env = QuadrupedEnv(repo_path(CLIP), random_init_phase=False)
  ts = np.arange(0, 10, env.ctrl_dt)
  q, c = [], []
  for t in ts:
    r = env.clip.state(t)
    env._set_pose(r.root_pos, r.root_quat, r.joints)
    q.append(r.joints)
    c.append([env.bc.getLinkState(env.robot, toe)[0][2] < 0.03 for toe in env.toes])
  q, c = np.array(q), np.array(c)
  gne, cad, _ = gait_naturalness_error(q, env.ctrl_dt, env.clip.duration, reference_cycle(env.clip))
  return {"speed": env.clip.mean_speed, "gait_error": gne, "cadence_ratio": cad, "trot_index": trot_index(c),
          "duty_factor": duty_factor(c).tolist(), "stride_freq": stride_frequency(c, env.ctrl_dt)}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--policy")
  ap.add_argument("--mode", default="absolute", choices=["absolute", "residual"])
  ap.add_argument("--episodes", type=int, default=10)
  ap.add_argument("--reference", action="store_true")
  ap.add_argument("--video")
  ap.add_argument("--out")
  args = ap.parse_args()
  if args.reference:
    res = {"summary": reference_metrics()}
  else:
    rows = run_episodes(policy_from_zip(repo_path(args.policy)), args.mode, args.episodes, record_video=args.video)
    res = {"policy": args.policy, "summary": summarize(rows), "episodes": rows}
  print(json.dumps(res["summary"], indent=2))
  if args.out:
    os.makedirs(os.path.dirname(repo_path(args.out)) or ".", exist_ok=True)
    json.dump(res, open(repo_path(args.out), "w"), indent=2)


if __name__ == "__main__":
  main()
