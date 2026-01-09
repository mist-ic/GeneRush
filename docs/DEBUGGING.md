# Debugging Journey

A chronicle of challenges faced and solutions discovered during the hackathon.

## 🐛 Challenge 1: The Frozen Robot

### Symptoms
- Robot stood perfectly still during evaluation
- Episode length was maximum (robot wasn't falling)
- Displacement score was 0

### Investigation
Training logs showed the robot was surviving episodes but not moving. Visual inspection revealed the robot was standing in a rigid pose.

### Root Cause
**Overly strict orientation penalty** in the reward function:

```python
# The problematic configuration
"orientation": -5.0  # Penalty for any deviation from upright
```

The robot learned that standing still was safer than moving, as any motion risked orientation penalty.

### Solution
Remove orientation penalty entirely and rely solely on termination conditions:

```python
# Fixed configuration
reward_scales = {
    "tracking_lin_vel": 1.5,
    "tracking_ang_vel": 0.5,
    # "orientation": -5.0,  # REMOVED
}
```

**Result**: Robot started walking immediately after this change.

---

## 🐛 Challenge 2: Training vs Evaluation Mismatch

### Symptoms
- Models trained well locally (good displacement)
- Scored 0 on leaderboard
- Logs showed early termination

### Investigation
The leaderboard used strict 10° termination angles for roll/pitch. Our training used 12° or higher.

| Training | Evaluation |
|----------|------------|
| 12° termination | 10° termination |
| Robot survives | Robot falls |

### Root Cause
Models learned gaits that were stable up to 12° but violated the stricter 10° evaluation criteria.

### Solution
Train with exact evaluation parameters:

```python
# Match evaluation exactly
env_cfg = {
    "termination_if_roll_greater_than": 10,   # Not 12!
    "termination_if_pitch_greater_than": 10,  # Not 12!
}
```

**Result**: Sprint score jumped from 31.45 → 51.16

---

## 🐛 Challenge 3: Spider Gait

### Symptoms
- Robot moved forward but with unnatural diagonal leg movements
- Looked like a spider rather than a quadruped
- Reasonable displacement but poor gait quality

### Investigation
Visual analysis showed legs moving in diagonal pairs rather than natural walking pattern. This achieved forward motion but wasn't an optimal gait.

### Root Cause
The reward function only optimized for forward velocity without penalizing unnatural movements.

### Partial Solution
The spider gait was trading off gait quality for stability. Adding constraints could potentially improve this:

```python
# Experimental (not fully tested)
"similar_to_default": -0.2,  # Stronger pose regularization
```

---

## 🐛 Challenge 4: Environment Reset Bug

### Symptoms
```
masked_fill_() received an invalid combination of arguments
got (NoneType, float)
```

### Root Cause
The `_reset_idx` function in `go2_env.py` assumed `envs_idx` was always a tensor, but it could be `None` when resetting single environments.

### Solution

```python
# Before (buggy)
for key, value in self.episode_sums.items():
    mean = torch.where(n_envs > 0, value[envs_idx].sum() / n_envs, 0.0)
    value.masked_fill_(envs_idx, 0.0)  # Fails when envs_idx is None

# After (fixed)
for key, value in self.episode_sums.items():
    if envs_idx is None:
        mean = value.mean()
        value.zero_()
    else:
        mean = torch.where(n_envs > 0, value[envs_idx].sum() / n_envs, 0.0)
        value.masked_fill_(envs_idx, 0.0)
```

---

## 📊 Key Insights

### 1. Simplicity Wins
Simpler reward functions often work better than complex ones. Let the termination conditions handle safety.

### 2. Match Your Evaluation
Always train with the exact same parameters as evaluation. Even small differences can cause failures.

### 3. Visual Debugging is Essential
Many issues were only discovered through visual inspection of the robot's behavior.

### 4. Parallel Experimentation
Training multiple variants simultaneously saves time:
- Different reward weights
- Different termination angles
- Different command ranges

---

## 🛠️ Debugging Tools Used

1. **Visual Evaluation**: Render robot in Genesis viewer
2. **Training Logs**: Monitor episode length, rewards
3. **Local vs Cloud**: Compare behavior across environments
4. **Reward Decomposition**: Inspect individual reward components
