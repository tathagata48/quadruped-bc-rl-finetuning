#!/usr/bin/env bash
# One-shot setup on a fresh Ubuntu 22.04 (or WSL2) machine. Usage: bash install.sh
set -euo pipefail
cd "$(dirname "$0")"
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential ffmpeg git
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build (~200 MB instead of ~2 GB)
pip install -r requirements.txt
python -m pytest -q tests
echo "Done. Activate the environment with:  source .venv/bin/activate"
