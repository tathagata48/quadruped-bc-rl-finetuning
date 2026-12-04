# Does RL fine-tuning make a quadruped forget its natural gait?

**Course project - Machine Learning in Robotics (ITMO, 2026)**
**Topic:** *Research on Imitation Learning and RL Fine-tuning for a Quadruped Maneuver*

## Participants

| Name | ISU | Group | Responsibilities |
|---|---|---|---|
| Tathagata Chowdhury | 503278 | R4237c | everything (solo project) |

**AI assistance.** Few parts of the code and documentation were developed with the help of an AI assistant (Claude, Anthropic). All experiments were run, checked and analysed by the author.

## Research summary

Learning quadruped locomotion from scratch with RL is sample-inefficient. A common pipeline is
**(1) behaviour cloning (BC)** of a natural gait from demonstrations, then **(2) RL fine-tuning (PPO)**
for a task such as running faster. During step 2 the policy can drift away from the demonstrated gait
("catastrophic forgetting"): it may become faster by adopting an unnatural, jerky or energetically
wasteful gait.

This project measures that forgetting and tests which **reward design** prevents it while still
increasing speed. Four fine-tuning variants share the same initial BC policy, PPO settings, budget and
seeds; only the reward differs:

| Variant | Reward |
|---|---|
| `V0_task` | speed + survival − drift − torque − action rate |
| `V1_style` | `V0` + constant imitation (style) reward |
| `V2_style_decay` | `V0` + imitation reward decaying to 0 halfway through training |
| `V3_anchor` | `V0` + reward for staying close to the frozen BC policy's actions |
| `V_scratch` | control: `V0` reward, PPO from random weights (no imitation learning) |

Hypotheses, metrics and statistics were fixed in advance: [docs/research_design.md](docs/research_design.md).
A detailed description of the theory and the pipeline is in [docs/method.md](docs/method.md) *(added in a later milestone)*.

### Pipeline

```
reference dog trot (mocap, Laikago)                       stage 3 (studied)
          │                                             ┌───────────────────────────┐
          ▼                                             │ PPO fine-tuning for speed │
 stage 1: expert PPO  ──rollouts──▶ stage 2: BC + DAgger ─▶│ 4 reward designs × 5 seeds│──▶ gait metrics
 (residual actions,               (absolute actions,    └───────────────────────────┘
  assist curriculum)               natural trot)
```

* **Simulator:** PyBullet, Laikago URDF, 240 Hz physics, 30 Hz PD position control (kp = 220, kd = 2, |τ| ≤ 40 N·m).
* **Expert:** PPO policy that tracks the reference clip (DeepMimic-style reward). To make this affordable on a CPU,
  training starts with a virtual roll/pitch stabiliser on the base that is annealed to zero over 60 % of training
  (assistive-force curriculum). The final expert runs without assistance.
* **BC:** the studied policy outputs absolute joint targets; it is trained with the `imitation` library
  (HumanCompatibleAI): `bc.BC` + `SimpleDAggerTrainer`, with the expert wrapped as an `imitation` expert policy.
* **Metrics:** forward speed, phase- and cadence-free gait-naturalness error vs the reference cycle, trot index,
  duty factor, stride frequency, cost of transport, fall rate.

> **Tools vs the topic sheet.** Sheet: *Stable-Baselines3 (BC + PPO), PyBullet (motion_imitation)*.
> This project uses PyBullet with `motion_imitation`'s Laikago robot and reference motions, Stable-Baselines3 PPO,
> and BC/DAgger from the `imitation` library (which is built on SB3). The `motion_imitation` training code
> itself depends on TensorFlow 1.15, gym 0.17 and stable-baselines v2 (Python 3.7) and no longer installs on
> Ubuntu 22.04 or Colab, so the environment was re-implemented for Gymnasium with the same simulator, robot
> and motions.

## Demonstration (video)

![BC policy trotting](docs/media/bc_trot.gif)

*Behaviour-cloned policy (stage 2) trotting in PyBullet.* Full videos (expert, BC, fine-tuned variants):
_cloud link added at release time._

## Installation and deployment

**Tested on:** Ubuntu 22.04 / WSL2 with Python 3.10 (CPU only, 8 GB RAM is enough) and Google Colab
(free CPU runtime, Python 3.12). No GPU is needed: all networks are small MLPs.

### Ubuntu 22.04 (local)

```bash
git clone https://github.com/tathagata48/quadruped-bc-rl-finetuning.git
cd quadruped-bc-rl-finetuning
bash install.sh                 # apt packages, .venv, CPU PyTorch, requirements, tests
source .venv/bin/activate
```

`install.sh` does, step by step:
```bash
sudo apt-get install -y python3-venv python3-dev build-essential ffmpeg git   # system dependencies
python3 -m venv .venv && source .venv/bin/activate                            # virtual environment
pip install torch --index-url https://download.pytorch.org/whl/cpu            # CPU-only PyTorch
pip install -r requirements.txt                                               # Python dependencies
python -m pytest -q tests                                                     # 5 sanity tests
```

Pre-trained expert and BC weights: download `models_v1_expert_bc.zip` (GitHub Release) and run
`unzip models_v1_expert_bc.zip -d models`. This skips about 2.5 h of training.

### Google Colab

Open [`notebooks/colab_pipeline.ipynb`](notebooks/colab_pipeline.ipynb) in Colab. It keeps the project on
Google Drive, installs the requirements, and runs or resumes every stage; finished runs are skipped, so the
study can be spread over several free sessions.

### Docker (optional)

```bash
docker build -t quadft .
docker run --rm -it -v $PWD/models:/app/models -v $PWD/results:/app/results quadft bash scripts/run_all.sh 0
```

## Running and usage

| Stage | Command | Output |
|---|---|---|
| 1. expert | `python scripts/train_expert.py --config config/expert.yaml` | `models/expert/expert.zip` |
| 2. BC | `python scripts/train_bc.py --config config/bc.yaml` | `models/bc/bc_policy.zip` |
| 3. fine-tune | `python scripts/finetune.py --variant V0_task --seed 0` | `models/finetune/V0_task/seed0/` |
| everything | `bash scripts/run_all.sh` (or `bash scripts/run_all.sh 0 1` for some seeds) | all runs + analysis |
| analysis | `python scripts/analyze.py` | `results/stats.md`, `docs/figures/*.png` |
| evaluate | `python scripts/evaluate.py --policy models/bc/bc_policy.zip --out results/bc.json` | metrics JSON |
| reference | `python scripts/evaluate.py --reference` | metrics of the mocap clip |

Any config value can be overridden from the command line, e.g.
`python scripts/finetune.py --variant V3_anchor --seed 1 --set ppo.total_timesteps=500000`.

## Results

### Stages 1-2 (10 deterministic episodes × 10 s, `results/expert.json`, `results/bc.json`)

| Policy | speed [m/s] | gait error [rad²] | cadence ratio | trot index | stride freq [Hz] | CoT | falls |
|---|---|---|---|---|---|---|---|
| reference clip (kinematic) | 1.75 | 0.0000 | 1.00 | 0.75 | 1.85 | - | - |
| expert (no assistance) | 1.64 | 0.0010 | 1.00 | 0.86 | 1.86 | 1.09 | 0 / 10 |
| BC policy (BC + DAgger, `imitation`) | 1.61 | 0.0010 | 1.00 | 0.84 | 1.86 | 1.10 | 0 / 10 |

### Stage 3

_Filled in the results milestone: tables, forgetting curves, speed-vs-naturalness Pareto plot, statistics,
and a link to the folder with all raw evaluation data._

## Repository structure

```
config/      YAML configs for the three stages
data/        reference motion clips (+ licence)
docs/        research design, method description, figures
models/      (empty) trained weights - see models/README.md
notebooks/   Colab notebook
results/     evaluation summaries (raw data linked from the README)
scripts/     train_expert.py, train_bc.py, finetune.py, evaluate.py, analyze.py, run_all.sh
src/quadft/  environment, motion clip, metrics, helpers
tests/       pytest sanity tests
install.sh   one-shot setup for Ubuntu 22.04
Dockerfile   CPU image (Python 3.10)
```

## References

1. X. B. Peng et al., *Learning Agile Robotic Locomotion Skills by Imitating Animals*, RSS 2020.
2. X. B. Peng et al., *DeepMimic: Example-Guided Deep RL of Physics-Based Character Skills*, SIGGRAPH 2018.
3. W. Yu, G. Turk, C. K. Liu, *Learning Symmetric and Low-Energy Locomotion*, SIGGRAPH 2018 (assistive-force curriculum).
4. S. Ross, G. Gordon, D. Bagnell, *A Reduction of Imitation Learning to No-Regret Online Learning (DAgger)*, AISTATS 2011.
5. J. Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
8. A. Gleave et al., *imitation: Clean Imitation Learning Implementations*, arXiv:2211.11972, 2022.
9. A. Raffin et al., *Stable-Baselines3: Reliable Reinforcement Learning Implementations*, JMLR 2021.
6. A. Rajeswaran et al., *Learning Complex Dexterous Manipulation with Deep RL and Demonstrations (DAPG)*, RSS 2018.
7. M. Wołczyk et al., *Fine-tuning Reinforcement Learning Models is Secretly a Forgetting Mitigation Problem*, ICML 2024.

## Licence

MIT (code). Reference motions: Apache-2.0 (google-research/motion_imitation).
