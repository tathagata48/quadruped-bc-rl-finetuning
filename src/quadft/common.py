"""Shared helpers: config loading, env factory, seeding."""
import os
import random

import numpy as np
import torch
import yaml

from .env import QuadrupedEnv

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load_config(path, overrides=None):
  with open(path) as f:
    cfg = yaml.safe_load(f)
  for k, v in (overrides or {}).items():      # "a.b.c=value" style overrides
    node = cfg
    keys = k.split(".")
    for kk in keys[:-1]:
      node = node.setdefault(kk, {})
    node[keys[-1]] = yaml.safe_load(v)
  return cfg


def repo_path(p):
  return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


def make_env(cfg, seed=0, anchor_policy=None, **extra):
  def _f():
    kw = dict(cfg.get("env", {}))
    kw.update(extra)
    env = QuadrupedEnv(repo_path(cfg["clip"]), anchor_policy=anchor_policy, seed=seed, **kw)
    env.reset(seed=seed)
    return env
  return _f


def set_seed(seed):
  random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_policy_fn(path):
  """Deterministic numpy policy from a saved SB3 PPO zip (used as the frozen BC anchor)."""
  from stable_baselines3 import PPO
  model = PPO.load(path, device="cpu")
  model.policy.set_training_mode(False)

  def act(obs):
    a, _ = model.predict(obs, deterministic=True)
    return np.clip(a, -1, 1)
  return act
