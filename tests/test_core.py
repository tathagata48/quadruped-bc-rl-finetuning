"""Fast sanity tests: python -m pytest -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from quadft.env import QuadrupedEnv, REWARD_TERMS
from quadft.metrics import gait_naturalness_error, reference_cycle, trot_index
from quadft.motion import MotionClip

CLIP = os.path.join(os.path.dirname(__file__), "..", "data", "motions", "dog_trot.txt")


def test_clip_is_continuous_across_wrap():
  c = MotionClip(CLIP)
  a, b = c.state(c.duration - 1e-4), c.state(c.duration + 1e-4)
  # the original clip is not perfectly cyclic in joint space: last vs first frame differ by <= 0.16 rad
  assert np.abs(a.joints - b.joints).max() < 0.2
  assert np.linalg.norm(a.root_pos[:2] - b.root_pos[:2]) < 1e-2      # cycle offset applied


def test_time_scale_slows_reference():
  assert MotionClip(CLIP, 2.0).mean_speed == pytest.approx(MotionClip(CLIP).mean_speed / 2, rel=1e-6)


def test_gait_error_is_phase_and_cadence_invariant():
  c = MotionClip(CLIP)
  ref = reference_cycle(c)
  dt = 1 / 30
  q = np.array([c.state(0.37 + 1.4 * k * dt).joints for k in range(90)])    # shifted, 1.4x faster
  err, cad, _ = gait_naturalness_error(q, dt, c.duration, ref)
  assert err < 2e-3 and cad == pytest.approx(1.4, abs=0.06)
  rnd = np.random.default_rng(0).normal(0, 0.5, (90, 12))
  assert gait_naturalness_error(rnd, dt, c.duration, ref)[0] > 50 * err


def test_trot_index_extremes():
  trot = np.array([[1, 0, 0, 1], [0, 1, 1, 0]] * 10)
  pronk = np.array([[1, 1, 0, 0], [0, 0, 1, 1]] * 10)
  assert trot_index(trot) == 1.0 and trot_index(pronk) == 0.0


def test_env_step_and_reward_terms():
  env = QuadrupedEnv(CLIP, action_mode="absolute", episode_steps=5)
  obs, _ = env.reset(seed=0)
  assert obs.shape == env.observation_space.shape
  for _ in range(5):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    assert set(info["terms"]) == set(REWARD_TERMS) and np.isfinite(r)
    if term or trunc:
      break
  assert "episode_stats" in info
  env.close()
