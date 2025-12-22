# DDPG and TD3 for LunarLander
## Continuous Control — Empirical Stability Study

This repository presents a research-oriented empirical study of Deep Deterministic Policy Gradient (DDPG) and Twin-Delayed Deep Deterministic Policy Gradient (TD3) applied to the LunarLander continuous control environment.

The focus is not leaderboard performance, but learning stability, critic overestimation bias, actor–critic update dynamics, and hyperparameter sensitivity in continuous action spaces. The project combines theoretical grounding, controlled experimentation, and qualitative policy evaluation.

---

## Project Overview

Environment: LunarLander (continuous)  
State space: position, velocity, orientation, angular velocity, leg contact  
Action space: continuous thruster control  
Algorithms: DDPG, TD3  
Framework: PyTorch  
Primary objective: stable policy learning under continuous control

---

## Policy Demonstration (TD3 — Evaluation GIF)

Below is a **qualitative visualization of a trained TD3 policy** evaluated in the LunarLander continuous environment.

![TD3 Policy Demonstration](https://raw.githubusercontent.com/AdrianKazi/DDPG-and-TD3-for-LunarLander-Env-Full/main/lunar_lander_demo_20251221_224456.gif)

### What this GIF shows

- **Multiple independent evaluation episodes**
- **Single, fully trained TD3 model** (no learning during rollout)
- Each episode starts from a **different initial condition**
- Visualization is **not cherry-picked** — it demonstrates consistency across runs

### Observed behavior

- smooth and stable descent trajectories  
- controlled and efficient thruster usage  
- consistent landing performance across episodes  

In contrast, **DDPG policies** observed during the experiments frequently exhibit oscillatory control, unstable descent behavior, and sensitivity to small state perturbations. These effects are consistent with **critic overestimation bias** and unstable actor updates inherent to DDPG.

---

## Algorithms Studied

DDPG is a deterministic actor–critic algorithm for continuous action spaces. Empirically, it suffers from Q-value overestimation, unstable critic-driven actor updates, and strong hyperparameter sensitivity.

TD3 extends DDPG with three stabilizing mechanisms: twin critics to reduce overestimation bias, delayed policy updates, and target policy smoothing. Across all experiments, TD3 demonstrates significantly improved stability and convergence.

---

## Experimental Focus

The experiments analyze the effect of:
- target network update rate (τ)
- policy update delay
- target policy noise

Each hyperparameter is evaluated in isolation to study its impact on critic stability, actor loss dynamics, exploration behavior, and reward convergence.

---

## Full Technical Report

View the complete technical report (theory, derivations, plots, analysis):

[View Paper (PDF)](https://github.com/AdrianKazi/DDPG-and-TD3-for-LunarLander-Env-Full/blob/main/DDPG_and_TD3_for_LunarLander.pdf)

---

## Installation and Running Training From Scratch

Navigate to the project directory:
cd "/Users/adriankazi/Desktop/RL OMSCS/7642RLDMSpring2025akazi35/project_2"

Create and activate virtual environment:
python3 -m venv venv
source venv/bin/activate

Install required packages:
pip install torch numpy mlflow matplotlib imageio

Install SWIG (required for Box2D):
brew install swig

Install Gymnasium with Box2D support:
pip install 'gymnasium[box2d]'

Run training:
python LunarLander.py

The script automatically performs training (up to 1000 episodes or early stopping at average reward ≥ 200 over the last 100 episodes) and testing. During testing, the trained model is evaluated over multiple episodes and recorded to a GIF file named:
lunar_lander_demo_YYYYMMDD_HHMMSS.gif

Interrupting testing with Ctrl+C still saves the GIF.

---

## Testing an Existing Model (Quick Visualization)

source venv/bin/activate
python test_model.py [model_path] [num_episodes]

Examples:
python test_model.py
python test_model.py ./models/TD3_Agent__train.pth
python test_model.py ./models/TD3_Agent__train.pth 20

The script renders episodes in real time, records a GIF, and saves results after completion or interruption.

---

## MLflow Tracking

Training metrics are logged using MLflow. To inspect runs:
mlflow ui

Open the local URL displayed in the terminal. The default experiment contains DDPG vs TD3 comparisons, while additional experiments correspond to hyperparameter studies.

---

## Author

Adrian S. Kazi  
Independent Research Project — Reinforcement Learning
