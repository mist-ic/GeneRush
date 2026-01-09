"""
GeneRush - Inference Agent
Load trained models and run inference on Unitree Go2

Usage:
    from agent import Agent
    agent = Agent(task="walking")
    action = agent.apply(observation)
"""
import torch
from rsl_rl.modules import ActorCritic
import pickle
import os


class Agent:
    """
    Inference agent for trained Go2 locomotion models.
    
    Supports tasks: walking, sprinting, circle, spin
    """
    
    # Default command configuration
    TASK_CONFIGS = {
        "walking": {"lin_vel_x": 0.75, "lin_vel_y": 0.0, "ang_vel": 0.0},
        "sprinting": {"lin_vel_x": 2.0, "lin_vel_y": 0.0, "ang_vel": 0.0},
        "circle": {"lin_vel_x": 0.5, "lin_vel_y": 0.0, "ang_vel": 0.5},
        "spin": {"lin_vel_x": 0.0, "lin_vel_y": 0.0, "ang_vel": 2.0},
    }
    
    def __init__(self, task="walking", model_dir=None):
        """
        Initialize agent with specified task.
        
        Args:
            task: One of 'walking', 'sprinting', 'circle', 'spin'
            model_dir: Path to model directory (default: models/{task})
        """
        self.task = task
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Set command configuration
        if task in self.TASK_CONFIGS:
            cfg = self.TASK_CONFIGS[task]
            self.command_cfg = {
                "kp": 20.0,
                "kd": 0.5,
                "lin_vel_x_range": [cfg["lin_vel_x"], cfg["lin_vel_x"]],
                "lin_vel_y_range": [cfg["lin_vel_y"], cfg["lin_vel_y"]],
                "ang_vel_range": [cfg["ang_vel"], cfg["ang_vel"]],
            }
        else:
            raise ValueError(f"Unknown task: {task}. Choose from {list(self.TASK_CONFIGS.keys())}")
        
        # Load model if directory provided
        if model_dir:
            self.load(model_dir)
        else:
            self.policy = None
    
    def load(self, model_dir):
        """
        Load model from directory.
        
        Args:
            model_dir: Path to directory containing model.pt and cfgs.pkl
        """
        model_path = os.path.join(model_dir, "model.pt")
        config_path = os.path.join(model_dir, "cfgs.pkl")
        
        # Load configuration
        with open(config_path, 'rb') as f:
            cfg = pickle.load(f)
        
        # Extract policy configuration
        n_obs = cfg[1]['num_obs']
        policy_cfg = cfg[4]['policy']
        
        # Create policy network
        self.policy = ActorCritic(
            num_actor_obs=n_obs,
            num_critic_obs=n_obs,
            activation=policy_cfg['activation'],
            num_actions=cfg[0]['num_actions'],
            actor_hidden_dims=policy_cfg['actor_hidden_dims'],
            critic_hidden_dims=policy_cfg['critic_hidden_dims'],
            init_noise_std=policy_cfg['init_noise_std'],
        ).to(self.device)
        
        # Load weights
        loaded = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in loaded:
            self.policy.load_state_dict(loaded['model_state_dict'])
        else:
            self.policy.load_state_dict(loaded)
        
        self.policy.eval()
        print(f"✅ Loaded {self.task} model from {model_dir}")
    
    def reset(self):
        """Reset agent state (called at episode start)."""
        pass
    
    def apply(self, obs):
        """
        Compute action from observation.
        
        Args:
            obs: Observation tensor of shape (batch, obs_dim)
            
        Returns:
            Action tensor of shape (batch, action_dim)
        """
        if self.policy is None:
            raise RuntimeError("No model loaded. Call load() first.")
        
        with torch.no_grad():
            actions = self.policy.act_inference(obs)
        return actions


# For compatibility with hackathon submission format
command_cfg = {
    "kp": 20.0,
    "kd": 0.5,
    "lin_vel_x_range": [0.75, 0.75],
    "lin_vel_y_range": [0.0, 0.0],
    "ang_vel_range": [0.0, 0.0],
}
