# GeneRush 🤖

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![Genesis](https://img.shields.io/badge/Genesis-0.2.1-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**Training Quadruped Robots with Deep Reinforcement Learning**

*Built at the Genesis RL Hackathon using NVIDIA RTX 5090 GPUs*

[Demo](#demo) • [Results](#results) • [Architecture](#architecture) • [Quick Start](#quick-start) • [Training Guide](docs/TRAINING_GUIDE.md)

</div>

---

## 🎯 Overview

GeneRush is a deep reinforcement learning project for training a **Unitree Go2 quadruped robot** to perform various locomotion tasks. Built using the [Genesis](https://genesis-world.readthedocs.io/) physics simulator and PPO algorithm, this project achieved competitive scores across four challenging tasks.

### Key Features

- 🚀 **Multi-GPU Training** - Parallel training on 4x RTX 5090 with 40,960+ environments
- 🎛️ **Custom Reward Engineering** - Carefully tuned reward functions for stable locomotion
- 🔧 **10° Termination Training** - Novel approach matching strict evaluation criteria
- 📊 **Comprehensive Analysis** - Documented debugging journey and lessons learned

---

## 🏆 Results

| Task | Score | Description |
|------|-------|-------------|
| **Circle** | 100.00 | Perfect circular path following |
| **Spin** | 95.76 | High-speed angular velocity control |
| **Walking** | 75.84 | Stable forward locomotion at 0.75 m/s |
| **Sprinting** | 51.16 | Fast forward locomotion at 2.0 m/s |

---

## 🎬 Demo

<table>
<tr>
<td align="center">
<img src="assets/demo_walking.gif" width="200"/><br/>
<b>Walking</b> (75.84)
</td>
<td align="center">
<img src="assets/demo_sprinting.gif" width="200"/><br/>
<b>Sprinting</b> (51.16)
</td>
<td align="center">
<img src="assets/demo_circle.gif" width="200"/><br/>
<b>Circle</b> (100.00)
</td>
<td align="center">
<img src="assets/demo_spin.gif" width="200"/><br/>
<b>Spin</b> (95.76)
</td>
</tr>
</table>

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Training Pipeline                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────┐  │
│  │   Genesis   │───▶│   Go2Env    │───▶│   RSL-RL (PPO)      │  │
│  │  Simulator  │    │  (Custom)   │    │   Actor-Critic      │  │
│  └─────────────┘    └─────────────┘    └─────────────────────┘  │
│         │                  │                      │              │
│         ▼                  ▼                      ▼              │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────┐  │
│  │  GPU-Accel  │    │   Reward    │    │   Policy Network    │  │
│  │  Physics    │    │   Shaping   │    │   [512,256,128]     │  │
│  └─────────────┘    └─────────────┘    └─────────────────────┘  │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

### Technical Stack

| Component | Technology |
|-----------|------------|
| Physics Simulator | Genesis (GPU-accelerated) |
| RL Algorithm | PPO (Proximal Policy Optimization) |
| Neural Network | MLP [512, 256, 128] with ELU activation |
| Framework | RSL-RL + PyTorch |
| Training Scale | 40,960 parallel environments |

---

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/mist-ic/GeneRush.git
cd GeneRush

# Create environment
conda create -n generush python=3.10
conda activate generush

# Install dependencies
pip install -r requirements.txt
```

### Run Pretrained Models

```python
import torch
from src.go2_env import Go2Env
from src.agent import Agent

# Load walking agent
agent = Agent(task="walking")
agent.load("models/walking/model.pt")

# Run inference
obs = env.reset()
while True:
    action = agent.apply(obs)
    obs, reward, done, info = env.step(action)
```

### Train from Scratch

```bash
# Train walking model
python src/train_walk.py --num_envs 4096 --max_iterations 2000

# Train sprinting model  
python src/train_sprint.py --num_envs 4096 --max_iterations 2000
```

---

## 🧠 Key Insights

### Challenge: Frozen Robot Problem

**Observation**: Robot stood still despite long episode lengths

**Root Cause**: Overly strict orientation penalty (-5.0) made standing still safer than moving

**Solution**: Removed orientation penalty, relied solely on termination conditions

### Challenge: Training/Evaluation Mismatch

**Observation**: Models trained at 12° termination failed at 10° evaluation

**Solution**: Retrained with exact 10° termination matching evaluation criteria, improving sprint from 31.45 → 51.16

### Challenge: Spider Gait

**Observation**: Robot exhibited diagonal leg movement instead of natural gait

**Insight**: Higher displacement doesn't always mean better gait quality

---

## 📁 Project Structure

```
GeneRush/
├── src/
│   ├── go2_env.py          # Custom Genesis environment
│   ├── train_walk.py       # Walking training script
│   ├── train_sprint.py     # Sprint training script
│   └── agent.py            # Inference agent
├── models/
│   ├── walking/            # Walking checkpoint (75.84)
│   ├── sprinting/          # Sprint checkpoint (51.16)
│   ├── circle/             # Circle checkpoint (100.00)
│   └── spin/               # Spin checkpoint (95.76)
├── docs/
│   ├── TRAINING_GUIDE.md   # Training instructions
│   └── DEBUGGING.md        # Lessons learned
└── assets/                 # Demo GIFs and diagrams
```

---

## 📚 Documentation

- [Training Guide](docs/TRAINING_GUIDE.md) - Step-by-step training instructions
- [Debugging Journey](docs/DEBUGGING.md) - Challenges faced and solutions

---

## 🛠️ Technologies

- **[Genesis](https://genesis-world.readthedocs.io/)** - GPU-accelerated physics simulation
- **[RSL-RL](https://github.com/leggedrobotics/rsl_rl)** - Reinforcement learning library
- **[PyTorch](https://pytorch.org/)** - Deep learning framework
- **[Unitree Go2](https://www.unitree.com/)** - Quadruped robot platform

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ at the Genesis RL Hackathon**

</div>
