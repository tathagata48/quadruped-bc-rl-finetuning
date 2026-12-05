"""Gait metrics used in the study (all computed from simulated rollouts)."""
import numpy as np

LEGS = ("FR", "FL", "RR", "RL")


def reference_cycle(clip, n=480):
  """Joint angles of one reference cycle sampled uniformly in phase, shape (n, 12)."""
  ts = np.linspace(0, clip.duration, n, endpoint=False)
  return np.array([clip.state(t).joints for t in ts])


def gait_naturalness_error(q, ctrl_dt, clip_duration, ref_cycle, cadences=np.linspace(0.5, 4.0, 71), n_phase=48):
  """Phase- and cadence-free shape error between a joint trajectory and the reference cycle.

  min over cadence c (reference cycles per reference-cycle duration) and phase offset phi of
      mean_k mean_j (q[k, j] - q_ref(phi + c * k * dt / T))^2
  q: (K, 12) joint angles at the control rate. Returns (error [rad^2], best cadence, best phase).
  """
  K, n = len(q), len(ref_cycle)
  k = np.arange(K)
  best = (np.inf, None, None)
  for c in cadences:
    base = c * k * ctrl_dt / clip_duration                      # (K,)
    phis = np.arange(n_phase) / n_phase                        # (P,)
    idx = (np.floor(((phis[:, None] + base[None, :]) % 1.0) * n).astype(int)) % n   # (P, K)
    err = ((ref_cycle[idx] - q[None]) ** 2).mean(axis=(1, 2))  # (P,)
    i = int(np.argmin(err))
    if err[i] < best[0]:
      best = (float(err[i]), float(c), float(phis[i]))
  return best


def trot_index(contacts):
  """Fraction of time where diagonal legs (FR-RL and FL-RR) share contact state AND the two diagonals differ."""
  c = np.asarray(contacts, dtype=bool)
  if len(c) == 0:
    return np.nan
  diag = (c[:, 0] == c[:, 3]) & (c[:, 1] == c[:, 2])
  return float(np.mean(diag))


def duty_factor(contacts):
  c = np.asarray(contacts, dtype=float)
  return c.mean(axis=0) if len(c) else np.full(4, np.nan)


def stride_frequency(contacts, ctrl_dt):
  """Touch-downs per second averaged over legs (rising edges of contact)."""
  c = np.asarray(contacts, dtype=int)
  if len(c) < 2:
    return np.nan
  td = ((c[1:] - c[:-1]) == 1).sum(axis=0)
  return float(td.mean() / (len(c) * ctrl_dt))
