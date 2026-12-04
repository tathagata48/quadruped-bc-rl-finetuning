"""Stage 3 - PPO fine-tuning of the BC policy for speed, under one of the reward-design variants.

Every variant starts from the same BC weights, uses the same PPO settings, critic warm-up and number of
environment steps; only the reward weights differ (see config/finetune.yaml).

Usage:
  python scripts/finetune.py --variant V0_task --seed 0
  python scripts/finetune.py --variant V3_anchor --seed 2 --set ppo.total_timesteps=500000
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from quadft.common import load_config, load_policy_fn, make_env, repo_path, set_seed


class StyleDecay(BaseCallback):
  """Linearly decays the imitation (style) weights to 0 by `end_frac` of fine-tuning (variant V2)."""
  def __init__(self, weights, end_frac, total):
    super().__init__(); self.w0, self.end = dict(weights), end_frac * total

  def _on_step(self):
    if self.n_calls % 256 == 0:
      k = max(0.0, 1.0 - self.num_timesteps / self.end)
      for term, w in self.w0.items():
        self.training_env.env_method("set_weight", term, w * k)
      self.logger.record("curriculum/style_scale", k)
    return True


class PeriodicSave(BaseCallback):
  def __init__(self, every, path):
    super().__init__(); self.every, self.path, self.next = every, path, every

  def _on_step(self):
    if self.num_timesteps >= self.next:
      self.model.save(os.path.join(self.path, f"step_{self.next:08d}"))
      self.next += self.every
    return True


def set_actor_trainable(policy, flag):
  for prm in list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters()) + [policy.log_std]:
    prm.requires_grad_(flag)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--config", default="config/finetune.yaml")
  ap.add_argument("--variant", required=True, help="V0_task, V1_style, V2_style_decay, V3_anchor or V_scratch")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--set", nargs="*", default=[])
  args = ap.parse_args()
  cfg = load_config(repo_path(args.config), dict(s.split("=", 1) for s in args.set))
  var = cfg["variants"][args.variant]
  set_seed(args.seed); torch.set_num_threads(1)
  pc = cfg["ppo"]
  out = repo_path(os.path.join(cfg["out_dir"], args.variant, f"seed{args.seed}"))
  os.makedirs(os.path.join(out, "ckpt"), exist_ok=True)

  weights = dict(cfg["task_reward"]); weights.update(var.get("extra_reward", {}))
  bc_path = repo_path(cfg["bc_path"])
  needs_anchor = weights.get("anchor", 0) > 0

  def env_fn(i):
    def _f():
      anchor = load_policy_fn(bc_path) if needs_anchor else None
      return Monitor(make_env(cfg, seed=args.seed * 100 + i, anchor_policy=anchor, reward_weights=weights)())
    return _f
  venv = SubprocVecEnv([env_fn(i) for i in range(pc["n_envs"])]) if pc["n_envs"] > 1 else DummyVecEnv([env_fn(0)])

  hp = dict(learning_rate=pc["learning_rate"], n_steps=pc["n_steps"], batch_size=pc["batch_size"],
            n_epochs=pc["n_epochs"], gamma=pc["gamma"], gae_lambda=pc["gae_lambda"], clip_range=pc["clip_range"],
            ent_coef=pc["ent_coef"], tensorboard_log=os.path.join(out, "tb"))
  if var.get("init", "bc") == "scratch":        # control: no imitation learning, random initial weights
    model = PPO("MlpPolicy", venv, device="cpu", seed=args.seed,
                policy_kwargs=dict(net_arch=pc["net_arch"], log_std_init=pc["log_std_init"]), **hp)
  else:                                         # all other variants start from the BC policy
    model = PPO.load(bc_path, env=venv, device="cpu", seed=args.seed,
                     custom_objects=dict(hp, lr_schedule=lambda _: pc["learning_rate"],
                                         clip_range=lambda _: pc["clip_range"]))
  with torch.no_grad():                         # identical exploration noise for every variant
    model.policy.log_std.fill_(pc["log_std_init"])
  model.save(os.path.join(out, "ckpt", "step_00000000"))

  # critic warm-up: the BC policy has no value function for the new reward -> fit V first, actor frozen
  if pc["critic_warmup_steps"] > 0:
    set_actor_trainable(model.policy, False)
    model.learn(total_timesteps=pc["critic_warmup_steps"], tb_log_name="warmup", reset_num_timesteps=True)
    set_actor_trainable(model.policy, True)

  total = int(pc["total_timesteps"])
  cbs = [PeriodicSave(total // cfg["n_checkpoints"], os.path.join(out, "ckpt"))]
  if "style_decay_end_frac" in var:
    style = {k: v for k, v in var["extra_reward"].items() if k in ("pose", "end_eff", "joint_vel")}
    cbs.append(StyleDecay(style, var["style_decay_end_frac"], total))
  model.learn(total_timesteps=total, callback=CallbackList(cbs), tb_log_name="finetune", reset_num_timesteps=True)
  model.save(os.path.join(out, "final"))
  json.dump({"variant": args.variant, "seed": args.seed, "reward_weights": weights, "ppo": pc},
            open(os.path.join(out, "run_config.json"), "w"), indent=2)
  print("saved", out)


if __name__ == "__main__":
  main()
