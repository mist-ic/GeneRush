# Training Guide

This guide explains how to train locomotion models for the Unitree Go2 robot from scratch.

## Prerequisites

- NVIDIA GPU with CUDA support (RTX 3080+ recommended)
- Python 3.10+
- 16GB+ VRAM for large-scale training

## Installation

```bash
# Create conda environment
conda create -n generush python=3.10
conda activate generush

# Install PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install Genesis and dependencies
pip install genesis-world rsl-rl-lib
```

## Training Commands

### Walking Model

```bash
# Basic training (4,096 parallel environments)
python src/train_walk.py --num_envs 4096 --max_iterations 2000

# High-performance training (requires 24GB+ VRAM)
python src/train_walk.py --num_envs 40960 --max_iterations 2000
```

### Sprinting Model

```bash
# Basic training
python src/train_sprint.py --num_envs 4096 --max_iterations 2000
```

## Multi-GPU Training

For 4x GPU setups (like RTX 5090 cluster):

```bash
# GPU 0: Walking variant A
CUDA_VISIBLE_DEVICES=0 python src/train_walk.py -e walk-a --max_iterations 2000 &

# GPU 1: Walking variant B
CUDA_VISIBLE_DEVICES=1 python src/train_walk.py -e walk-b --max_iterations 2000 &

# GPU 2: Sprint variant A
CUDA_VISIBLE_DEVICES=2 python src/train_sprint.py -e sprint-a --max_iterations 2000 &

# GPU 3: Sprint variant B
CUDA_VISIBLE_DEVICES=3 python src/train_sprint.py -e sprint-b --max_iterations 2000 &
```

## Key Configuration Parameters

### Environment (`env_cfg`)

| Parameter | Description | Recommended |
|-----------|-------------|-------------|
| `termination_if_roll_greater_than` | Max roll before termination (degrees) | 10 |
| `termination_if_pitch_greater_than` | Max pitch before termination (degrees) | 10 |
| `action_scale` | Action multiplier | 0.25 |
| `kp` | PD controller proportional gain | 20.0 |
| `kd` | PD controller derivative gain | 0.5 |

### Rewards (`reward_cfg`)

| Reward | Description | Sprint | Walk |
|--------|-------------|--------|------|
| `tracking_lin_vel` | Forward velocity tracking | 1.5 | 1.5 |
| `tracking_ang_vel` | Angular velocity tracking | 0.5 | 0.5 |
| `lin_vel_z` | Penalize vertical bouncing | -2.0 | -2.0 |
| `action_rate` | Smooth actions | -0.01 | -0.01 |

## Training Tips

### 1. Match Training to Evaluation

**Critical**: Train with the same termination angle as evaluation (10°).

```python
env_cfg["termination_if_roll_greater_than"] = 10
env_cfg["termination_if_pitch_greater_than"] = 10
```

### 2. Avoid Orientation Penalties

Early experiments showed orientation penalties can cause "frozen robot" behavior:

```python
# ❌ Don't do this
"orientation": -5.0  # Robot learns to stand still

# ✅ Do this instead
# Rely on termination conditions for stability
```

### 3. Scale Up Environments

More parallel environments = faster convergence:

```
4,096 envs  → ~30 min for 2000 iterations (RTX 3080)
40,960 envs → ~15 min for 2000 iterations (RTX 5090)
```

## Monitoring Training

Watch these metrics in the training logs:

| Metric | Healthy Range |
|--------|---------------|
| `Mean episode length` | 900+ (out of 1000 max) |
| `Mean total reward` | 30+ for walking |
| `tracking_lin_vel` | 1.5+ for walking |

## Expected Results

After 2000 iterations:

| Task | Expected Score |
|------|---------------|
| Walking | 70-80 |
| Sprinting | 45-55 |
