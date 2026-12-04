"""Laikago quadruped Gymnasium environment (PyBullet) for imitation and RL fine-tuning.

Two action modes:
  * "residual": joint targets = reference pose + scale * a   (privileged expert that tracks the clip)
  * "absolute": joint targets = nominal pose  + scale * a   (the studied policy: BC pre-training, PPO fine-tuning)

The reward is a weighted sum of named terms (see `REWARD_TERMS`). Every experiment variant is just a
different set of weights, so the comparison changes nothing but the reward design.
"""
import os

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from pybullet_utils import bullet_client
from scipy.spatial.transform import Rotation as R

from .motion import MotionClip

URDF = "laikago/laikago_toes_limits.urdf"
R0 = R.from_quat([0.5, 0.5, 0.5, 0.5])          # URDF base rotation of the nominal (heading +x) pose
REWARD_TERMS = ("pose", "joint_vel", "end_eff", "root", "root_vel",   # imitation (phase-locked)
                "forward_vel", "lateral", "alive",                     # task
                "torque", "action_rate",                                # regularisers (penalties)
                "anchor")                                              # closeness to the frozen BC policy


class QuadrupedEnv(gym.Env):
  metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

  def __init__(self, clip_path, action_mode="absolute", reward_weights=None, episode_steps=300,
               sim_dt=1.0 / 240.0, substeps=8, kp=220.0, kd=2.0, max_torque=40.0,
               residual_scale=0.3, absolute_scale=0.8, random_init_phase=True,
               max_forward_vel=4.0, time_scale=1.0, assist=0.0, assist_kp=400.0, assist_kd=40.0, anchor_policy=None, anchor_sigma=0.5, render_mode=None, seed=None):
    super().__init__()
    self.clip = MotionClip(clip_path, time_scale)
    self.action_mode = action_mode
    self.w = {k: 0.0 for k in REWARD_TERMS}
    self.w.update(reward_weights or {"pose": 0.5, "joint_vel": 0.05, "end_eff": 0.2, "root": 0.15, "root_vel": 0.1})
    unknown = set(self.w) - set(REWARD_TERMS)
    assert not unknown, f"unknown reward terms {unknown}"
    self.episode_steps, self.sim_dt, self.substeps = episode_steps, sim_dt, substeps
    self.ctrl_dt = sim_dt * substeps
    self.kp, self.kd, self.max_torque = kp, kd, max_torque
    self.residual_scale, self.absolute_scale = residual_scale, absolute_scale
    self.random_init_phase, self.max_forward_vel = random_init_phase, max_forward_vel
    self.anchor_policy, self.anchor_sigma = anchor_policy, anchor_sigma
    self.assist, self.assist_kp, self.assist_kd = assist, assist_kp, assist_kd
    self.render_mode = render_mode
    self.nominal_pose = self.clip.frames[:, 7:].mean(0)

    self.bc = bullet_client.BulletClient(connection_mode=p.DIRECT)
    self.bc.setAdditionalSearchPath(pybullet_data.getDataPath())
    self._build_world()
    self._precompute_reference_feet()

    obs_dim = 3 + 3 + 3 + 12 + 12 + 12 + 2
    self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
    self.action_space = gym.spaces.Box(-1.0, 1.0, (12,), np.float32)
    self._seed = seed

  # ------------------------------------------------------------------ world
  def _build_world(self):
    bc = self.bc
    bc.resetSimulation()
    bc.setGravity(0, 0, -9.8)
    bc.setTimeStep(self.sim_dt)
    bc.setPhysicsEngineParameter(numSolverIterations=10)
    self.ground = bc.loadURDF("plane.urdf")
    bc.changeDynamics(self.ground, -1, lateralFriction=1.0)
    self.robot = bc.loadURDF(URDF, [0, 0, 0.5], R0.as_quat(), useFixedBase=False)
    names = [bc.getJointInfo(self.robot, j)[1].decode() for j in range(bc.getNumJoints(self.robot))]
    self.motors = [j for j in range(len(names)) if bc.getJointInfo(self.robot, j)[2] == p.JOINT_REVOLUTE]
    self.toes = [j for j, n in enumerate(names) if n.startswith("jtoe")]
    for t in self.toes:
      bc.changeDynamics(self.robot, t, lateralFriction=1.0)
    bc.setJointMotorControlArray(self.robot, self.motors, p.VELOCITY_CONTROL, forces=[0.0] * 12)
    self.mass = sum(bc.getDynamicsInfo(self.robot, j)[0] for j in range(-1, len(names)))

  def _precompute_reference_feet(self, n=240):
    """Toe positions relative to the root (heading frame) along one reference cycle."""
    ts = np.linspace(0, self.clip.duration, n, endpoint=False)
    feet = []
    for t in ts:
      ref = self.clip.state(t)
      self._set_pose(ref.root_pos, ref.root_quat, ref.joints)
      feet.append(self._feet_rel())
    self._ref_feet_t, self._ref_feet = ts, np.array(feet)

  def _ref_feet_at(self, t):
    tc = t % self.clip.duration
    i = int(tc / self.clip.duration * len(self._ref_feet_t)) % len(self._ref_feet_t)
    return self._ref_feet[i]

  def _set_pose(self, pos, quat, joints, lin_vel=(0, 0, 0), joint_vel=None):
    self.bc.resetBasePositionAndOrientation(self.robot, pos, quat)
    self.bc.resetBaseVelocity(self.robot, lin_vel, [0, 0, 0])
    jv = np.zeros(12) if joint_vel is None else joint_vel
    for k, j in enumerate(self.motors):
      self.bc.resetJointState(self.robot, j, joints[k], jv[k])

  # ------------------------------------------------------------------ state
  def _base(self):
    pos, quat = self.bc.getBasePositionAndOrientation(self.robot)
    lin, ang = self.bc.getBaseVelocity(self.robot)
    body = R.from_quat(quat) * R0.inv()              # identity when in the nominal pose
    return np.array(pos), np.array(quat), body, np.array(lin), np.array(ang)

  def _joints(self):
    st = self.bc.getJointStates(self.robot, self.motors)
    return np.array([s[0] for s in st]), np.array([s[1] for s in st])

  def _feet_rel(self):
    pos, _, body, _, _ = self._base()
    yaw = R.from_euler("z", body.as_euler("zyx")[0])
    feet = np.array([self.bc.getLinkState(self.robot, t)[0] for t in self.toes])
    return yaw.inv().apply(feet - pos)

  def _foot_contacts(self):
    c = np.zeros(4, dtype=bool)
    for cp in self.bc.getContactPoints(self.robot, self.ground):
      if cp[3] in self.toes:
        c[self.toes.index(cp[3])] = True
    return c

  def _body_contact(self):
    for cp in self.bc.getContactPoints(self.robot, self.ground):
      if cp[3] not in self.toes and cp[3] not in [t - 1 for t in self.toes]:
        return True
    return False

  def _obs(self):
    _, _, body, lin, ang = self._base()
    q, dq = self._joints()
    g = body.inv().apply([0, 0, -1.0])
    ph = 2 * np.pi * self.clip.phase(self.t)
    return np.concatenate([g, body.inv().apply(ang) * 0.25, body.inv().apply(lin), q - self.nominal_pose,
                           dq * 0.05, self.last_action, [np.sin(ph), np.cos(ph)]]).astype(np.float32)

  # ------------------------------------------------------------------ gym API
  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    opts = options or {}
    t0 = opts.get("t0", self.np_random.uniform(0, self.clip.duration) if self.random_init_phase else 0.0)
    self.t, self.steps = float(t0), 0
    ref = self.clip.state(self.t)
    pos = ref.root_pos.copy(); pos[:2] = 0.0
    self._set_pose(pos, ref.root_quat, ref.joints, lin_vel=ref.root_vel, joint_vel=ref.joint_vel)
    # previous action consistent with "the last joint target was the reference pose"
    self.last_action = (np.zeros(12) if self.action_mode == "residual"
                        else self.action_from_targets(ref.joints))
    self.last_q_target = ref.joints.copy()
    self.last_torque = np.zeros(12)
    self.prev_x = pos[0]
    self.ep = {"x0": pos[0], "energy": 0.0, "contacts": [], "q": [], "phase": [], "vx": []}
    return self._obs(), {}

  def targets_from_action(self, a):
    a = np.clip(a, -1, 1)
    if self.action_mode == "residual":
      return self.clip.state(self.t + self.ctrl_dt).joints + self.residual_scale * a
    return self.nominal_pose + self.absolute_scale * a

  def action_from_targets(self, q_target):
    """Inverse of `targets_from_action` in absolute mode (used to label BC data)."""
    return np.clip((q_target - self.nominal_pose) / self.absolute_scale, -1, 1)

  def step(self, action):
    action = np.asarray(action, dtype=np.float64)
    obs_before = self._obs() if self.w["anchor"] > 0 else None
    q_tgt = self.targets_from_action(action)
    energy, torque_sq = 0.0, 0.0
    for _ in range(self.substeps):
      q, dq = self._joints()
      tau = np.clip(self.kp * (q_tgt - q) - self.kd * dq, -self.max_torque, self.max_torque)
      self.bc.setJointMotorControlArray(self.robot, self.motors, p.TORQUE_CONTROL, forces=tau)
      if self.assist > 0:
        self._apply_assist()
      self.bc.stepSimulation()
      energy += np.sum(np.abs(tau * dq)) * self.sim_dt
      torque_sq += np.sum(tau ** 2) / self.substeps
    self.t += self.ctrl_dt
    self.steps += 1

    pos, quat, body, lin, ang = self._base()
    q, dq = self._joints()
    ref = self.clip.state(self.t)
    roll, pitch = body.as_euler("xyz")[:2]
    terminated = bool(pos[2] < 0.22 or abs(roll) > 0.8 or abs(pitch) > 0.8 or self._body_contact())
    truncated = self.steps >= self.episode_steps

    r = {}
    r["pose"] = np.exp(-5.0 * np.sum((q - ref.joints) ** 2))
    r["joint_vel"] = np.exp(-0.1 * np.sum((dq - ref.joint_vel) ** 2))
    r["end_eff"] = np.exp(-40.0 * np.sum((self._feet_rel() - self._ref_feet_at(self.t)) ** 2))
    ori_err = (R.from_quat(quat) * R.from_quat(ref.root_quat).inv()).magnitude()
    r["root"] = np.exp(-20.0 * (pos[2] - ref.root_pos[2]) ** 2 - 10.0 * ori_err ** 2)
    r["root_vel"] = np.exp(-2.0 * np.sum((lin[:2] - ref.root_vel[:2]) ** 2))
    vx = (pos[0] - self.prev_x) / self.ctrl_dt
    self.prev_x = pos[0]
    r["forward_vel"] = float(np.clip(vx, -1.0, self.max_forward_vel))
    r["lateral"] = -(lin[1] ** 2 + (body.inv().apply(ang)[2]) ** 2)
    r["alive"] = 1.0
    r["torque"] = -torque_sq * 1e-4
    r["action_rate"] = -np.sum((action - self.last_action) ** 2)
    if self.w["anchor"] > 0:
      a_bc = self.anchor_policy(obs_before)
      r["anchor"] = np.exp(-np.sum((action - a_bc) ** 2) / self.anchor_sigma ** 2)
    else:
      r["anchor"] = 0.0
    reward = float(sum(self.w[k] * r[k] for k in REWARD_TERMS))

    self.last_action = np.clip(action, -1, 1)
    self.last_q_target = q_tgt
    contacts = self._foot_contacts()
    self.ep["energy"] += energy
    self.ep["contacts"].append(contacts)
    self.ep["q"].append(q.copy())
    self.ep["phase"].append(self.clip.phase(self.t))
    self.ep["vx"].append(vx)
    info = {"terms": r, "x": pos[0], "q_target": q_tgt, "contacts": contacts}
    if terminated or truncated:
      info["episode_stats"] = self.episode_stats(pos[0])
    return self._obs(), reward, terminated, truncated, info

  def episode_stats(self, x_end):
    T = max(self.steps, 1) * self.ctrl_dt
    dist = x_end - self.ep["x0"]
    speed = dist / T
    cot = self.ep["energy"] / (self.mass * 9.81 * max(abs(dist), 1e-3))
    return {"speed": speed, "distance": dist, "duration": T, "cot": cot, "steps": self.steps}

  def _apply_assist(self):
    """Curriculum helper (training only): virtual roll/pitch stabiliser on the base, scaled by `assist`."""
    _, _, body, _, ang = self._base()
    roll, pitch, _ = body.as_euler("xyz")
    w = body.inv().apply(ang)
    tq_body = -self.assist * np.array([self.assist_kp * roll + self.assist_kd * w[0],
                                       self.assist_kp * pitch + self.assist_kd * w[1], 0.0])
    self.bc.applyExternalTorque(self.robot, -1, body.apply(tq_body).tolist(), p.WORLD_FRAME)

  def set_assist(self, value):
    self.assist = float(value)

  def set_weight(self, term, value):
    assert term in REWARD_TERMS
    self.w[term] = float(value)

  # ------------------------------------------------------------------ render
  def render(self, width=480, height=320):
    pos, _, _, _, _ = self._base()
    view = self.bc.computeViewMatrixFromYawPitchRoll(pos, 1.4, 50, -20, 0, 2)
    proj = self.bc.computeProjectionMatrixFOV(60, width / height, 0.1, 20)
    img = self.bc.getCameraImage(width, height, view, proj, renderer=p.ER_TINY_RENDERER)[2]
    return np.reshape(img, (height, width, 4))[:, :, :3].astype(np.uint8)

  def close(self):
    try:
      self.bc.disconnect()
    except Exception:
      pass
