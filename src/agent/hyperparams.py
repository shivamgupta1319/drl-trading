"""
Hyperparameter configurations for PPO, A2C, and SAC algorithms.
"""

from config.settings import PPO_CONFIG, A2C_CONFIG, SAC_CONFIG, DEFAULT_TOTAL_TIMESTEPS


ALGO_CONFIGS = {
    "ppo": {
        "class": "PPO",
        "policy": "MlpPolicy",
        "params": PPO_CONFIG,
        "total_timesteps": DEFAULT_TOTAL_TIMESTEPS,
    },
    "a2c": {
        "class": "A2C",
        "policy": "MlpPolicy",
        "params": A2C_CONFIG,
        "total_timesteps": DEFAULT_TOTAL_TIMESTEPS,
    },
    "sac": {
        "class": "SAC",
        "policy": "MlpPolicy",
        "params": SAC_CONFIG,
        "total_timesteps": DEFAULT_TOTAL_TIMESTEPS,
    },
}


# Policy network architecture
POLICY_KWARGS = {
    "net_arch": {
        "ppo": dict(pi=[256, 256], vf=[256, 256]),
        "a2c": dict(pi=[256, 256], vf=[256, 256]),
        "sac": dict(pi=[256, 256], qf=[256, 256]),
    }
}


def get_algo_config(algo_name: str) -> dict:
    """Get algorithm configuration by name."""
    algo = algo_name.lower()
    if algo not in ALGO_CONFIGS:
        raise ValueError(f"Unknown algorithm: {algo}. Choose from: {list(ALGO_CONFIGS.keys())}")
    return ALGO_CONFIGS[algo]
