"""Reference motion clips (motion_imitation format, Laikago URDF joint space).

Each frame: root position (3), root quaternion xyzw (4), 12 joint angles.
Clips are cyclic; the root translation accumulated over one cycle is added
when the clip wraps, so the reference keeps moving forward.
"""
import json
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp


@dataclass
class RefState:
  root_pos: np.ndarray    # (3,) world, cycle offset applied
  root_quat: np.ndarray   # (4,) xyzw
  joints: np.ndarray      # (12,)
  root_vel: np.ndarray    # (3,) world
  joint_vel: np.ndarray   # (12,)


class MotionClip:
  def __init__(self, path, time_scale=1.0):
    """time_scale > 1 plays the clip slower (same poses, longer cycle, lower speed)."""
    d = json.load(open(path))
    self.frames = np.asarray(d["Frames"], dtype=np.float64)
    self.dt = float(d["FrameDuration"]) * time_scale
    self.n = len(self.frames)
    self.duration = (self.n - 1) * self.dt
    self.cycle_offset = self.frames[-1, :3] - self.frames[0, :3]
    self.cycle_offset[2] = 0.0
    q = self.frames[:, 3:7]
    for i in range(1, self.n):            # keep quaternions on one hemisphere
      if np.dot(q[i], q[i - 1]) < 0:
        q[i] = -q[i]
    self._slerp = Slerp(np.arange(self.n) * self.dt, R.from_quat(q))
    self.mean_speed = float(np.linalg.norm(self.cycle_offset[:2]) / self.duration)

  def _interp(self, t_in_cycle):
    f = np.clip(t_in_cycle / self.dt, 0, self.n - 1 - 1e-9)
    i = int(np.floor(f)); a = f - i
    fr0, fr1 = self.frames[i], self.frames[i + 1]
    pos = (1 - a) * fr0[:3] + a * fr1[:3]
    joints = (1 - a) * fr0[7:] + a * fr1[7:]
    quat = self._slerp([t_in_cycle]).as_quat()[0]
    return pos, quat, joints

  def phase(self, t):
    return (t % self.duration) / self.duration

  def state(self, t, eps=1e-3):
    cyc = np.floor(t / self.duration)
    tc = t - cyc * self.duration
    pos, quat, joints = self._interp(tc)
    pos = pos + cyc * self.cycle_offset
    t2 = t + eps
    cyc2 = np.floor(t2 / self.duration); tc2 = t2 - cyc2 * self.duration
    pos2, _, joints2 = self._interp(tc2)
    pos2 = pos2 + cyc2 * self.cycle_offset
    return RefState(pos, quat, joints, (pos2 - pos) / eps, (joints2 - joints) / eps)
