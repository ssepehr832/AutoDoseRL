"""PPO hyperparameter configuration for insulin dosing.

Tuned for the simglucose environment characteristics:
- Continuous action space (insulin dosing)
- Relatively long episodes (288 steps = 24 hours)
- Safety-critical: conservative updates preferred
"""

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from autodoserl.env.wrapper import AutoDoseEnv


def linear_schedule(initial_value: float, final_value: float = 1e-5):
    """Linear decay from initial_value to final_value over training."""
    def func(progress_remaining: float) -> float:
        # progress_remaining goes from 1.0 → 0.0 over training
        return final_value + progress_remaining * (initial_value - final_value)
    return func


def get_ppo_config(conservative: bool = True) -> dict:
    """Return PPO hyperparameters.

    Args:
        conservative: If True, use smaller learning rate and clip range
            for more stable (safer) policy updates.

    Returns:
        Dictionary of PPO kwargs.
    """
    config = {
        "learning_rate": linear_schedule(7e-4 if conservative else 1e-3),
        "n_steps": 2048,
        "batch_size": 128,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2 if conservative else 0.3,
        "clip_range_vf": None,
        "ent_coef": 0.001,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "policy_kwargs": {
            "net_arch": dict(pi=[256, 128], vf=[256, 128]),
            "log_std_init": -1.0,  # Start with std≈0.37 instead of 1.0
        },
    }
    return config


def make_env(patient_name: str, seed: int = 0, **kwargs):
    """Factory function for creating environments."""
    def _init():
        env = AutoDoseEnv(patient_name=patient_name, seed=seed, **kwargs)
        return env
    return _init


def create_agent(
    patient_name: str = "adult#001",
    n_envs: int = 4,
    seed: int = 0,
    device: str = "auto",
    conservative: bool = True,
    **env_kwargs,
) -> tuple[PPO, DummyVecEnv | SubprocVecEnv]:
    """Create a PPO agent with vectorized environments.

    Args:
        patient_name: Patient to train on (or list for multi-patient).
        n_envs: Number of parallel environments.
        seed: Random seed.
        device: PyTorch device ('auto', 'cpu', 'cuda').
        conservative: Use conservative hyperparameters.
        **env_kwargs: Additional kwargs passed to AutoDoseEnv.

    Returns:
        Tuple of (PPO agent, vectorized environment).
    """
    config = get_ppo_config(conservative=conservative)

    if n_envs == 1:
        vec_env = DummyVecEnv([make_env(patient_name, seed=seed, **env_kwargs)])
    else:
        vec_env = SubprocVecEnv(
            [make_env(patient_name, seed=seed + i, **env_kwargs) for i in range(n_envs)]
        )

    agent = PPO(
        policy="MlpPolicy",
        env=vec_env,
        seed=seed,
        device=device,
        verbose=1,
        **config,
    )

    return agent, vec_env
