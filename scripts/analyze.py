"""Aggregate evaluations of all fine-tuning runs: tables, statistics and figures.

1. Evaluates every checkpoint of every run (cached in results/raw/<variant>/seed<k>/<ckpt>.json).
2. Writes results/summary_final.csv, results/stats.md and figures in docs/figures/.

Usage: python scripts/analyze.py [--episodes 10] [--variants V0_task V1_style ...] [--no-eval]
"""
import argparse
import glob
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from evaluate import policy_from_zip, run_episodes, summarize
from quadft.common import repo_path

VARIANTS = ["V0_task", "V1_style", "V2_style_decay", "V3_anchor", "V_scratch"]
LABELS = {"V0_task": "V0 task only", "V1_style": "V1 + style", "V2_style_decay": "V2 + decaying style",
          "V3_anchor": "V3 + BC anchor", "V_scratch": "PPO from scratch (no IL)", "BC": "BC (before fine-tuning)"}
COLORS = {"V0_task": "#eb6834", "V1_style": "#2a78d6", "V2_style_decay": "#eda100", "V3_anchor": "#1baf7a", "V_scratch": "#e87ba4",
          "BC": "#52514e"}
METRICS = ["progress_speed", "gait_error", "trot_index", "cot", "fall_rate", "stride_freq"]


def evaluate_all(variants, episodes, do_eval):
  recs = []
  for v in variants:
    for run in sorted(glob.glob(repo_path(f"models/finetune/{v}/seed*"))):
      seed = int(run.rsplit("seed", 1)[1])
      ckpts = sorted(glob.glob(os.path.join(run, "ckpt", "step_*.zip")))
      for ck in ckpts:
        step = int(os.path.basename(ck)[5:-4])
        cache = repo_path(f"results/raw/{v}/seed{seed}/step_{step:08d}.json")
        if os.path.exists(cache):
          s = json.load(open(cache))["summary"]
        elif do_eval:
          rows = run_episodes(policy_from_zip(ck), "absolute", episodes)
          s = summarize(rows)
          os.makedirs(os.path.dirname(cache), exist_ok=True)
          json.dump({"policy": ck, "summary": s, "episodes": rows}, open(cache, "w"), indent=2)
        else:
          continue
        recs.append({"variant": v, "seed": seed, "step": step, **{m: s[m] for m in METRICS}})
  return pd.DataFrame(recs)


def bootstrap_ci(x, n=5000, rng=np.random.default_rng(0)):
  x = np.asarray(x, float); x = x[~np.isnan(x)]
  if len(x) < 2:
    return (np.nan, np.nan)
  bs = rng.choice(x, (n, len(x))).mean(1)
  return tuple(np.percentile(bs, [2.5, 97.5]))


def holm(pvals):
  order = np.argsort(pvals); m = len(pvals); adj = np.empty(m); running = 0
  for rank, i in enumerate(order):
    running = max(running, min(1.0, (m - rank) * pvals[i])); adj[i] = running
  return adj


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--episodes", type=int, default=10)
  ap.add_argument("--variants", nargs="*", default=VARIANTS)
  ap.add_argument("--no-eval", action="store_true")
  args = ap.parse_args()
  os.makedirs(repo_path("docs/figures"), exist_ok=True)
  df = evaluate_all(args.variants, args.episodes, not args.no_eval)
  if df.empty:
    print("no checkpoints found"); return
  df.to_csv(repo_path("results/all_checkpoints.csv"), index=False)
  bc = json.load(open(repo_path("results/bc.json")))["summary"] if os.path.exists(repo_path("results/bc.json")) else None
  final = df[df.step == df.groupby(["variant", "seed"]).step.transform("max")]
  final.to_csv(repo_path("results/summary_final.csv"), index=False)

  # ---- table: mean [95% CI] per variant
  lines = ["| Variant | n | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 2) + "|"]
  if bc:
    lines.append("| BC (start) | - | " + " | ".join(f"{bc[m]:.3f}" for m in METRICS) + " |")
  for v in args.variants:
    sub = final[final.variant == v]
    if sub.empty:
      continue
    cells = []
    for m in METRICS:
      lo, hi = bootstrap_ci(sub[m]); cells.append(f"{sub[m].mean():.3f} [{lo:.3f}, {hi:.3f}]")
    lines.append(f"| {LABELS[v]} | {len(sub)} | " + " | ".join(cells) + " |")

  # ---- pairwise Welch tests, Holm-corrected per metric
  lines += ["", "Pairwise Welch t-tests on final checkpoints (Holm-corrected p per metric):", "",
            "| metric | comparison | mean diff | p (Holm) |", "|---|---|---|---|"]
  present = [v for v in args.variants if v in set(final.variant)]
  for m in ["progress_speed", "gait_error", "cot"]:
    pairs = list(itertools.combinations(present, 2)); ps, diffs = [], []
    for a, b in pairs:
      xa, xb = final[final.variant == a][m].dropna(), final[final.variant == b][m].dropna()
      ps.append(stats.ttest_ind(xa, xb, equal_var=False).pvalue if len(xa) > 1 and len(xb) > 1 else np.nan)
      diffs.append(xa.mean() - xb.mean())
    ps = np.array(ps); adj = holm(np.nan_to_num(ps, nan=1.0))
    for (a, b), d, p in zip(pairs, diffs, adj):
      lines.append(f"| {m} | {a} − {b} | {d:+.3f} | {p:.4f} |")
  open(repo_path("results/stats.md"), "w").write("\n".join(lines) + "\n")
  print("\n".join(lines))

  # ---- figure 1: forgetting curves
  fig, axs = plt.subplots(1, 3, figsize=(15, 4))
  for v in present:
    g = df[df.variant == v].groupby("step")
    for ax, m in zip(axs, ["progress_speed", "gait_error", "trot_index"]):
      mu, sd = g[m].mean(), g[m].std()
      ax.plot(mu.index / 1e6, mu.values, color=COLORS[v], label=LABELS[v], lw=2)
      ax.fill_between(mu.index / 1e6, (mu - sd).values, (mu + sd).values, color=COLORS[v], alpha=0.15, lw=0)
  titles = {"progress_speed": "speed = distance / 10 s [m/s]", "gait_error": "gait-naturalness error [rad²] (lower = natural)",
            "trot_index": "trot index"}
  for ax, m in zip(axs, ["progress_speed", "gait_error", "trot_index"]):
    if bc:
      ax.axhline(bc[m], color=COLORS["BC"], ls=":", lw=1.5, label=LABELS["BC"])
    ax.set_title(titles[m], fontsize=10); ax.set_xlabel("fine-tuning steps [M]"); ax.grid(alpha=0.3)
  axs[0].legend(fontsize=8, frameon=False)
  plt.tight_layout(); plt.savefig(repo_path("docs/figures/forgetting_curves.png"), dpi=150); plt.close()

  # ---- figure 2: Pareto speed vs naturalness (final checkpoints, one point per seed)
  fig, ax = plt.subplots(figsize=(6.5, 4.5))
  for v in present:
    sub = final[final.variant == v]
    ax.scatter(sub.gait_error, sub.progress_speed, color=COLORS[v], s=45, label=LABELS[v], edgecolor="white", lw=1)
  if bc:
    ax.scatter([bc["gait_error"]], [bc["progress_speed"]], marker="*", s=180, color=COLORS["BC"], label=LABELS["BC"])
  ax.set_xlabel("gait-naturalness error [rad²]  (← more natural)"); ax.set_ylabel("speed = distance / 10 s [m/s]")
  ax.grid(alpha=0.3); ax.legend(fontsize=8, frameon=False)
  plt.tight_layout(); plt.savefig(repo_path("docs/figures/pareto_speed_vs_naturalness.png"), dpi=150); plt.close()
  print("figures written to docs/figures/")


if __name__ == "__main__":
  main()
