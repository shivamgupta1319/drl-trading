"""
Training pipeline: creates vectorized environments, trains DRL agents
with Stable-Baselines3, and saves model checkpoints.
"""

import logging
from pathlib import Path
from datetime import datetime

import numpy as np

from stable_baselines3 import PPO, A2C, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor

from config.settings import (
    MODELS_DIR,
    TB_LOG_DIR,
    CHECKPOINT_INTERVAL,
    DEFAULT_TOTAL_TIMESTEPS,
)
from src.env.trading_env import TradingEnv
from src.agent.hyperparams import get_algo_config, POLICY_KWARGS

logger = logging.getLogger(__name__)

ALGO_CLASSES = {
    "ppo": PPO,
    "a2c": A2C,
    "sac": SAC,
}


def make_env(
    data: dict[str, np.ndarray],
    prices: dict[str, np.ndarray],
    trading_days: list[list[int]],
    initial_capital: float = 100_000.0,
) -> callable:
    """Factory function for creating environments."""
    def _init():
        env = TradingEnv(
            data=data,
            prices=prices,
            trading_days=trading_days,
            initial_capital=initial_capital,
        )
        return Monitor(env)
    return _init


def train(
    algo_name: str,
    train_data: dict[str, np.ndarray],
    train_prices: dict[str, np.ndarray],
    train_days: list[list[int]],
    val_data: dict[str, np.ndarray] | None = None,
    val_prices: dict[str, np.ndarray] | None = None,
    val_days: list[list[int]] | None = None,
    total_timesteps: int = DEFAULT_TOTAL_TIMESTEPS,
    initial_capital: float = 100_000.0,
    run_name: str | None = None,
) -> tuple:
    """
    Train a DRL agent.

    Args:
        algo_name: Algorithm name ('ppo', 'a2c', 'sac').
        train_data: Training indicator data per ticker.
        train_prices: Training price data per ticker.
        train_days: Training day indices.
        val_data: Optional validation data for EvalCallback.
        val_prices: Optional validation prices.
        val_days: Optional validation day indices.
        total_timesteps: Total training steps.
        initial_capital: Starting capital for the environment.
        run_name: Optional name for this training run.

    Returns:
        Tuple of (trained_model, model_save_path, vec_normalize_path).
    """
    algo = algo_name.lower()
    if algo not in ALGO_CLASSES:
        raise ValueError(f"Unknown algorithm: {algo}")

    config = get_algo_config(algo)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if run_name is None:
        run_name = f"{algo}_{timestamp}"

    logger.info(f"Training {algo.upper()} | Run: {run_name}")
    logger.info(f"Total timesteps: {total_timesteps:,}")

    # Create training environment
    train_env = DummyVecEnv([
        make_env(train_data, train_prices, train_days, initial_capital)
    ])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True)

    # Build callbacks
    callbacks = []

    # Checkpoint callback
    save_dir = MODELS_DIR / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    callbacks.append(
        CheckpointCallback(
            save_freq=CHECKPOINT_INTERVAL,
            save_path=str(save_dir / "checkpoints"),
            name_prefix=algo,
        )
    )

    # Evaluation callback (if validation data provided)
    if val_data is not None and val_prices is not None and val_days is not None:
        eval_env = DummyVecEnv([
            make_env(val_data, val_prices, val_days, initial_capital)
        ])
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False)
        callbacks.append(
            EvalCallback(
                eval_env,
                best_model_save_path=str(save_dir / "best"),
                eval_freq=CHECKPOINT_INTERVAL,
                n_eval_episodes=5,
                deterministic=True,
            )
        )

    # Get policy kwargs
    policy_kwargs = POLICY_KWARGS.get("net_arch", {}).get(algo)
    model_kwargs = dict(config["params"])
    if policy_kwargs:
        model_kwargs["policy_kwargs"] = {"net_arch": policy_kwargs}

    # Create and train model
    AlgoClass = ALGO_CLASSES[algo]
    model = AlgoClass(
        policy=config["policy"],
        env=train_env,
        verbose=1,
        tensorboard_log=str(TB_LOG_DIR),
        **model_kwargs,
    )

    logger.info("Starting training...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList(callbacks) if callbacks else None,
        tb_log_name=run_name,
        progress_bar=False,
    )

    # Save final model + normalizer
    model_path = save_dir / f"{algo}_final"
    model.save(str(model_path))
    logger.info(f"Model saved → {model_path}")

    vecnorm_path = save_dir / "vec_normalize.pkl"
    train_env.save(str(vecnorm_path))
    logger.info(f"VecNormalize saved → {vecnorm_path}")

    return model, str(model_path), str(vecnorm_path)


def load_model(
    algo_name: str,
    model_path: str,
    vecnorm_path: str | None = None,
    env: DummyVecEnv | None = None,
):
    """Load a trained model and optionally the VecNormalize stats."""
    algo = algo_name.lower()
    AlgoClass = ALGO_CLASSES[algo]

    if env is not None and vecnorm_path is not None:
        env = VecNormalize.load(vecnorm_path, env)
        env.training = False
        env.norm_reward = False

    model = AlgoClass.load(model_path, env=env)
    logger.info(f"Loaded model from {model_path}")
    return model, env
