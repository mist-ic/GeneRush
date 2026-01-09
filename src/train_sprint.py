"""
GeneRush - Sprint Training Script
Train Unitree Go2 for high-speed forward locomotion

Usage:
    python train_sprint.py --num_envs 4096 --max_iterations 2000
"""
import argparse
import os
import pickle
import shutil
from rsl_rl.runners import OnPolicyRunner
import genesis as gs
from go2_env import Go2Env


def get_train_cfg(exp_name, max_iterations):
    """PPO training configuration."""
    return {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 0.001,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "init_member_classes": {},
        "policy": {
            "activation": "elu",
            "actor_hidden_dims": [512, 256, 128],
            "critic_hidden_dims": [512, 256, 128],
            "init_noise_std": 1.0,
            "class_name": "ActorCritic",
        },
        "runner": {
            "checkpoint": -1,
            "experiment_name": exp_name,
            "load_run": -1,
            "log_interval": 1,
            "max_iterations": max_iterations,
            "record_interval": -1,
            "resume": False,
            "resume_path": None,
            "run_name": "",
        },
        "runner_class_name": "OnPolicyRunner",
        "num_steps_per_env": 24,
        "save_interval": 100,
        "seed": 1234,
    }


def get_env_cfg():
    """Environment configuration for sprinting."""
    return {
        "num_actions": 12,
        "default_joint_angles": {
            "FL_hip_joint": 0.1, "FR_hip_joint": -0.1,
            "RL_hip_joint": 0.1, "RR_hip_joint": -0.1,
            "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8,
            "RL_thigh_joint": 1.0, "RR_thigh_joint": 1.0,
            "FL_calf_joint": -1.5, "FR_calf_joint": -1.5,
            "RL_calf_joint": -1.5, "RR_calf_joint": -1.5,
        },
        "joint_names": [
            "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
            "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
            "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
            "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
        ],
        "kp": 20.0,
        "kd": 0.5,
        # 10° termination matches evaluation criteria
        "termination_if_roll_greater_than": 10,
        "termination_if_pitch_greater_than": 10,
        "base_init_pos": [0.0, 0.0, 0.42],
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "episode_length_s": 20.0,
        "resampling_time_s": 4.0,
        "action_scale": 0.25,
        "simulate_action_latency": True,
        "clip_actions": 100.0,
    }


def get_obs_cfg():
    """Observation configuration."""
    return {
        "num_obs": 45,
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
    }


def get_reward_cfg():
    """Reward function configuration for sprinting."""
    return {
        "tracking_sigma": 0.25,
        "base_height_target": 0.3,
        "feet_height_target": 0.075,
        "reward_scales": {
            "tracking_lin_vel": 1.5,      # Forward velocity tracking
            "tracking_ang_vel": 0.5,       # Angular velocity tracking
            "lin_vel_z": -2.0,             # Penalize vertical bouncing
            "base_height": -30.0,          # Maintain proper height
            "action_rate": -0.01,          # Smooth actions
            "similar_to_default": -0.1,    # Stay near default pose
        },
    }


def get_command_cfg():
    """Command velocity ranges for sprinting."""
    return {
        "num_commands": 3,
        "lin_vel_x_range": [1.0, 3.0],     # Sprint speeds
        "lin_vel_y_range": [-0.1, 0.1],    # Minimal lateral
        "ang_vel_range": [-0.2, 0.2],      # Minimal turning
    }


def main():
    parser = argparse.ArgumentParser(description="Train Go2 Sprint Model")
    parser.add_argument("-e", "--exp_name", type=str, default="sprint")
    parser.add_argument("-B", "--num_envs", type=int, default=4096)
    parser.add_argument("--max_iterations", type=int, default=2000)
    args = parser.parse_args()

    # Initialize Genesis
    gs.init(backend=gs.gpu, precision="32", logging_level="warning")

    # Setup logging
    log_dir = f"logs/{args.exp_name}"
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    # Get configurations
    env_cfg = get_env_cfg()
    obs_cfg = get_obs_cfg()
    reward_cfg = get_reward_cfg()
    command_cfg = get_command_cfg()
    train_cfg = get_train_cfg(args.exp_name, args.max_iterations)

    # Save configs for inference
    pickle.dump(
        [env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg],
        open(f"{log_dir}/cfgs.pkl", "wb")
    )

    # Create environment and train
    env = Go2Env(
        num_envs=args.num_envs,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
    )
    
    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)

    print(f"\n✅ Training complete! Model saved to {log_dir}")


if __name__ == "__main__":
    main()
