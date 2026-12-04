"""Stage 1 - train a privileged expert that imitates the reference trot.

Usage: python scripts/train_expert.py --config config/expert.yaml [--set ppo.total_timesteps=1000000]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from quadft.common import load_config, make_env, repo_path, set_seed


class AssistCurriculum(BaseCallback):
  """Linearly anneal the virtual stabiliser from `start` to 0 over `end_frac` of training."""
  def __init__(self, start, end_frac, total):
    super().__init__(); self.start, self.end, self.total = start, end_frac * total, total

  def _on_step(self):
    a = self.start * max(0.0, 1.0 - self.num_timesteps / self.end)
    if self.n_calls % 256 == 0:
      self.training_env.env_method("set_assist", a)
      self.logger.record("curriculum/assist", a)
    return True


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--config", default="config/expert.yaml")
  ap.add_argument("--set", nargs="*", default=[], help="overrides like ppo.total_timesteps=1e6")
  args = ap.parse_args()
  cfg = load_config(repo_path(args.config), dict(s.split("=", 1) for s in args.set))
  set_seed(cfg["seed"])
  torch.set_num_threads(1)
  pc = cfg["ppo"]
  out = repo_path(cfg["out_dir"]); os.makedirs(out, exist_ok=True)
  fns = [lambda i=i: Monitor(make_env(cfg, seed=cfg["seed"] * 100 + i)()) for i in range(pc["n_envs"])]
  venv = SubprocVecEnv(fns) if pc["n_envs"] > 1 else DummyVecEnv(fns)
  model = PPO("MlpPolicy", venv, n_steps=pc["n_steps"], batch_size=pc["batch_size"], n_epochs=pc["n_epochs"],
              learning_rate=pc["learning_rate"], gamma=pc["gamma"], gae_lambda=pc["gae_lambda"],
              clip_range=pc["clip_range"], ent_coef=pc["ent_coef"], seed=cfg["seed"], verbose=1,
              policy_kwargs=dict(net_arch=pc["net_arch"], log_std_init=pc["log_std_init"]),
              tensorboard_log=os.path.join(out, "tb"))
  total = int(pc["total_timesteps"])
  cur = cfg.get("curriculum", {})
  cbs = [CheckpointCallback(500_000 // pc["n_envs"], os.path.join(out, "ckpt"), name_prefix="expert")]
  if cur.get("assist_start", 0) > 0:
    cbs.append(AssistCurriculum(cur["assist_start"], cur["assist_end_frac"], total))
  model.learn(total_timesteps=total, callback=CallbackList(cbs))
  model.save(os.path.join(out, "expert"))
  print("saved", os.path.join(out, "expert.zip"))


if __name__ == "__main__":
  main()
