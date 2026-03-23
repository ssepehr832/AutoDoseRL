"""Training callbacks for monitoring and checkpointing."""

import os
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback


class TrainingCallback(BaseCallback):
    """Custom callback that logs glucose-specific metrics during training.

    Tracks time-in-range, hypoglycemia events, and mean BG across episodes.
    """

    def __init__(self, log_freq: int = 10, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self._episode_bgs = []
        self._episode_insulins = []

    def _ensure_buffers(self, n_envs: int) -> None:
        while len(self._episode_bgs) < n_envs:
            self._episode_bgs.append([])
            self._episode_insulins.append([])

    def _on_step(self) -> bool:
        # Collect BG and insulin from info
        infos = self.locals.get("infos", [])
        self._ensure_buffers(len(infos))
        for env_idx, info in enumerate(infos):
            if "bg" in info:
                self._episode_bgs[env_idx].append(info["bg"])
            if "insulin" in info:
                self._episode_insulins[env_idx].append(info["insulin"])

        # Log completed episodes without mixing trajectories from parallel envs.
        dones = self.locals.get("dones", [])
        completed_metrics = []
        for env_idx, done in enumerate(dones):
            if not done or not self._episode_bgs[env_idx]:
                continue

            bgs = np.array(self._episode_bgs[env_idx])
            insulins = np.array(self._episode_insulins[env_idx])
            completed_metrics.append(
                {
                    "tir": np.mean((bgs >= 70) & (bgs <= 180)) * 100,
                    "tbr": np.mean(bgs < 70) * 100,
                    "tar": np.mean(bgs > 180) * 100,
                    "mean_bg": np.mean(bgs),
                    "total_insulin": np.sum(insulins),
                }
            )
            self._episode_bgs[env_idx].clear()
            self._episode_insulins[env_idx].clear()

        if completed_metrics:
            tir = float(np.mean([m["tir"] for m in completed_metrics]))
            tbr = float(np.mean([m["tbr"] for m in completed_metrics]))
            tar = float(np.mean([m["tar"] for m in completed_metrics]))
            mean_bg = float(np.mean([m["mean_bg"] for m in completed_metrics]))
            total_insulin = float(np.mean([m["total_insulin"] for m in completed_metrics]))

            self.logger.record("glucose/tir", tir)
            self.logger.record("glucose/tbr", tbr)
            self.logger.record("glucose/tar", tar)
            self.logger.record("glucose/mean_bg", mean_bg)
            self.logger.record("glucose/total_insulin", total_insulin)

            if self.verbose >= 1:
                print(
                    f"  TIR: {tir:.1f}% | TBR: {tbr:.1f}% | "
                    f"Mean BG: {mean_bg:.0f} | Insulin: {total_insulin:.1f}U"
                )

        return True


def create_eval_callback(
    patient_name: str,
    checkpoint_dir: str = "checkpoints",
    eval_freq: int = 10000,
    n_eval_episodes: int = 5,
) -> EvalCallback:
    """Create an evaluation callback for periodic model saving.

    Args:
        patient_name: Patient for evaluation environment.
        checkpoint_dir: Directory to save best model.
        eval_freq: Evaluate every N steps.
        n_eval_episodes: Episodes per evaluation.

    Returns:
        Configured EvalCallback.
    """
    from autodoserl.env.wrapper import AutoDoseEnv
    from stable_baselines3.common.vec_env import DummyVecEnv

    os.makedirs(checkpoint_dir, exist_ok=True)

    eval_env = DummyVecEnv([lambda: AutoDoseEnv(patient_name=patient_name, seed=42)])

    return EvalCallback(
        eval_env,
        best_model_save_path=checkpoint_dir,
        log_path=checkpoint_dir,
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
    )
