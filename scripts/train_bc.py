"""Stage 2 - behaviour cloning of the expert trot with the `imitation` library (BC + DAgger on SB3).

The studied policy acts in *absolute* mode (joint targets = nominal pose + 0.8 a). The expert acts in
*residual* mode around the reference clip. `ResidualExpertAdapter` turns the expert into an `imitation`
expert policy in the student's action space. Its label depends on the observation only: the gait clock in
the observation gives the reference phase, and the previous-action slot gives the previous joint target.

Pipeline: round 0 = pure expert demonstrations (beta = 1), then DAgger rounds with decreasing beta, each
followed by BC training (imitation.algorithms.bc.BC) on all aggregated data. The resulting policy is
stored inside an SB3 PPO model so that stage 3 continues from exactly these weights.

Usage: python scripts/train_bc.py --config config/bc.yaml
"""
import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch
from imitation.algorithms import bc
from imitation.algorithms.dagger import LinearBetaSchedule, SimpleDAggerTrainer
from imitation.data.wrappers import RolloutInfoWrapper
from imitation.policies.base import NonTrainablePolicy
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import DummyVecEnv

from quadft.common import load_config, make_env, repo_path, set_seed
from quadft.motion import MotionClip

OBS_PREV_ACTION = slice(33, 45)
OBS_PHASE = slice(45, 47)


class ResidualExpertAdapter(NonTrainablePolicy):
  """Residual-mode PPO expert exposed as an absolute-action expert for BC/DAgger."""

  def __init__(self, expert, env):
    super().__init__(env.observation_space, env.action_space)
    self.expert = expert
    self.clip = env.clip
    self.dt = env.ctrl_dt
    self.nominal = env.nominal_pose
    self.abs_scale, self.res_scale = env.absolute_scale, env.residual_scale

  def _choose_action(self, obs):
    s, c = obs[OBS_PHASE]
    t = (np.arctan2(s, c) / (2 * np.pi) % 1.0) * self.clip.duration
    prev_target = self.nominal + self.abs_scale * obs[OBS_PREV_ACTION]
    o = obs.copy()
    o[OBS_PREV_ACTION] = np.clip((prev_target - self.clip.state(t).joints) / self.res_scale, -1, 1)
    a_res, _ = self.expert.predict(o, deterministic=True)
    q_tgt = self.clip.state(t + self.dt).joints + self.res_scale * np.clip(a_res, -1, 1)
    return np.clip((q_tgt - self.nominal) / self.abs_scale, -1, 1).astype(np.float32)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--config", default="config/bc.yaml")
  ap.add_argument("--set", nargs="*", default=[])
  args = ap.parse_args()
  cfg = load_config(repo_path(args.config), dict(s.split("=", 1) for s in args.set))
  set_seed(cfg["seed"]); torch.set_num_threads(2)
  rng = np.random.default_rng(cfg["seed"])
  b = cfg["bc"]
  out = repo_path(cfg["out_dir"]); os.makedirs(out, exist_ok=True)

  venv = DummyVecEnv([lambda: RolloutInfoWrapper(make_env(cfg, seed=cfg["seed"])())])
  probe = make_env(cfg, seed=cfg["seed"])()
  expert = ResidualExpertAdapter(PPO.load(repo_path(cfg["expert_path"]), device="cpu"), probe)

  policy = ActorCriticPolicy(venv.observation_space, venv.action_space, lr_schedule=lambda _: b["lr"],
                             net_arch=b["net_arch"], log_std_init=b["log_std_init"])
  bc_trainer = bc.BC(observation_space=venv.observation_space, action_space=venv.action_space, rng=rng,
                     policy=policy, batch_size=b["batch_size"], optimizer_kwargs={"lr": b["lr"]},
                     ent_weight=b["ent_weight"], l2_weight=0.0)
  with tempfile.TemporaryDirectory() as scratch:
    dagger = SimpleDAggerTrainer(venv=venv, scratch_dir=scratch, expert_policy=expert, bc_trainer=bc_trainer,
                                 rng=rng, beta_schedule=LinearBetaSchedule(b["dagger_rampdown_rounds"]))
    dagger.train(total_timesteps=b["total_timesteps"], rollout_round_min_episodes=1,
                 rollout_round_min_timesteps=b["round_timesteps"], bc_train_kwargs={"n_epochs": b["epochs"]})
    n_rounds = dagger.round_num

  # store the cloned policy inside an SB3 PPO model (same architecture) for stage 3
  ppo = PPO("MlpPolicy", DummyVecEnv([make_env(cfg, seed=cfg["seed"])]), seed=cfg["seed"], device="cpu",
            policy_kwargs=dict(net_arch=b["net_arch"], log_std_init=b["log_std_init"]))
  ppo.policy.load_state_dict(bc_trainer.policy.state_dict())
  ppo.save(os.path.join(out, "bc_policy"))
  json.dump({"dagger_rounds": n_rounds, "total_timesteps": b["total_timesteps"],
             "round_timesteps": b["round_timesteps"]}, open(os.path.join(out, "bc_info.json"), "w"), indent=2)
  print(f"saved {os.path.join(out, 'bc_policy.zip')} after {n_rounds} DAgger rounds")


if __name__ == "__main__":
  main()
