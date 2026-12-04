#!/usr/bin/env bash
# Full study: stage 1 -> stage 2 -> 5 variants x 5 seeds -> analysis. Re-running skips finished runs.
# Usage: bash scripts/run_all.sh [seeds...]          e.g.  bash scripts/run_all.sh 0 1 2
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS=${*:-"0 1 2 3 4"}
[ -f models/expert/expert.zip ] || python scripts/train_expert.py --config config/expert.yaml
[ -f models/bc/bc_policy.zip ]  || python scripts/train_bc.py --config config/bc.yaml
[ -f results/bc.json ] || python scripts/evaluate.py --policy models/bc/bc_policy.zip --out results/bc.json
for seed in $SEEDS; do
  for v in V0_task V1_style V2_style_decay V3_anchor V_scratch; do
    if [ -f "models/finetune/$v/seed$seed/final.zip" ]; then echo "skip $v seed$seed"; continue; fi
    python scripts/finetune.py --variant "$v" --seed "$seed"
  done
done
python scripts/analyze.py
