"""Calibration helper: mean value of every reward term while the BC policy acts.

Runs the BC policy deterministically and with the PPO exploration noise used during fine-tuning, and
prints the share of the per-step reward that the style (V1/V2) and anchor (V3) terms would contribute.
Used once, before the main runs, to check that the protective terms are balanced (see config/finetune.yaml).

Usage: python scripts/measure_reward_terms.py [--episodes 8] [--seed 99]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from stable_baselines3 import PPO

from quadft.common import load_config, load_policy_fn, repo_path
from quadft.env import REWARD_TERMS, QuadrupedEnv


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--config", default="config/finetune.yaml")
  ap.add_argument("--episodes", type=int, default=8)
  ap.add_argument("--seed", type=int, default=99)
  args = ap.parse_args()
  cfg = load_config(repo_path(args.config))
  bc_path = repo_path(cfg["bc_path"])
  bc = PPO.load(bc_path, device="cpu")
  env = QuadrupedEnv(repo_path(cfg["clip"]), action_mode="absolute", episode_steps=cfg["env"]["episode_steps"],
                     reward_weights={k: 1.0 for k in REWARD_TERMS}, anchor_policy=load_policy_fn(bc_path),
                     anchor_sigma=cfg["env"]["anchor_sigma"])
  std = float(np.exp(cfg["ppo"]["log_std_init"]))
  rng = np.random.default_rng(args.seed)
  for noisy in (False, True):
    rec, falls = {k: [] for k in REWARD_TERMS}, 0
    for ep in range(args.episodes):
      obs, _ = env.reset(seed=args.seed * 100 + ep)
      while True:
        a = bc.predict(obs, deterministic=True)[0]
        if noisy:
          a = a + rng.normal(0.0, std, a.shape)
        obs, _, term, trunc, info = env.step(a)
        for k in REWARD_TERMS:
          rec[k].append(info["terms"][k])
        if term or trunc:
          falls += int(term)
          break
    mean = {k: float(np.mean(v)) for k, v in rec.items()}
    task = sum(w * mean[k] for k, w in cfg["task_reward"].items())
    print(f"\nBC policy, {'with exploration noise (std %.3f)' % std if noisy else 'deterministic'}: "
          f"falls {falls}/{args.episodes}")
    for k in REWARD_TERMS:
      print(f"  {k:12s} {mean[k]:+.4f}")
    print(f"  task reward per step = {task:.3f}")
    for name, var in cfg["variants"].items():
      extra = var.get("extra_reward", {})
      if extra:
        e = sum(w * mean[k] for k, w in extra.items())
        print(f"  {name:15s} extra per step = {e:.3f}  ({e / (task + e):.1%} of total)")


if __name__ == "__main__":
  main()
