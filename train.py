"""Training entry point for AutoDoseRL.

Usage:
    python train.py --patient adult#001 --timesteps 1000000
    python train.py --patient all --timesteps 2000000 --parallel 8
"""

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from autodoserl.env.wrapper import ALL_PATIENTS, ADULT_PATIENTS, ADOLESCENT_PATIENTS, CHILD_PATIENTS
from autodoserl.agent.ppo_config import get_ppo_config, make_env
from autodoserl.agent.callbacks import TrainingCallback, create_eval_callback


def parse_args():
    parser = argparse.ArgumentParser(description="Train AutoDoseRL agent")
    parser.add_argument(
        "--patient", type=str, default="adult#001",
        help="Patient ID (e.g., 'adult#001') or 'all' for multi-patient training",
    )
    parser.add_argument(
        "--timesteps", type=int, default=500_000,
        help="Total training timesteps",
    )
    parser.add_argument(
        "--parallel", type=int, default=4,
        help="Number of parallel environments",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed",
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cpu", "cuda"],
        help="PyTorch device",
    )
    parser.add_argument(
        "--checkpoint-dir", type=str, default="checkpoints",
        help="Directory to save model checkpoints",
    )
    parser.add_argument(
        "--eval-freq", type=int, default=10_000,
        help="Evaluate model every N steps",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to a saved model to resume training from",
    )
    parser.add_argument(
        "--conservative", action=argparse.BooleanOptionalAction, default=True,
        help="Use conservative hyperparameters (default: True, disable with --no-conservative)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Determine patient list
    patient_groups = {
        "all": ALL_PATIENTS,
        "adult": ADULT_PATIENTS,
        "adolescent": ADOLESCENT_PATIENTS,
        "child": CHILD_PATIENTS,
    }
    if args.patient.lower() in patient_groups:
        patients = patient_groups[args.patient.lower()]
        print(f"Training on {len(patients)} patients ({args.patient})")
    else:
        patients = [args.patient]
        print(f"Training on patient: {args.patient}")

    # Create vectorized environments
    # For multi-patient: cycle through patients across parallel envs
    env_fns = []
    for i in range(args.parallel):
        patient = patients[i % len(patients)]
        env_fns.append(make_env(patient, seed=args.seed + i))

    if args.parallel == 1:
        vec_env = DummyVecEnv(env_fns)
    else:
        vec_env = SubprocVecEnv(env_fns)

    # Create or load agent
    ppo_config = get_ppo_config(conservative=args.conservative)

    # Auto-detect checkpoint if --resume is used without a path
    if args.resume is None:
        # Check for existing checkpoints to offer auto-resume
        best = os.path.join(args.checkpoint_dir, "best_model.zip")
        final = os.path.join(args.checkpoint_dir, "final_model.zip")
        if os.path.exists(best):
            args.resume = best
        elif os.path.exists(final):
            args.resume = final

    if args.resume and os.path.exists(args.resume):
        print(f"Resuming from {args.resume}")
        agent = PPO.load(args.resume, env=vec_env, device=args.device)
        # Reset the learning rate schedule for the new run
        agent.learning_rate = ppo_config["learning_rate"]
        agent._setup_lr_schedule()
    else:
        agent = PPO(
            policy="MlpPolicy",
            env=vec_env,
            seed=args.seed,
            device=args.device,
            verbose=1,
            **ppo_config,
        )

    # Callbacks
    training_cb = TrainingCallback(verbose=1)
    eval_cb = create_eval_callback(
        patient_name=patients[0],
        checkpoint_dir=args.checkpoint_dir,
        eval_freq=args.eval_freq,
    )

    # Train
    print(f"\nStarting training for {args.timesteps:,} timesteps...")
    print(f"  Parallel envs: {args.parallel}")
    print(f"  Device: {args.device}")
    print(f"  Checkpoint dir: {args.checkpoint_dir}")
    print()

    agent.learn(
        total_timesteps=args.timesteps,
        callback=[training_cb, eval_cb],
        progress_bar=True,
    )

    # Save final model
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    final_path = os.path.join(args.checkpoint_dir, "final_model")
    agent.save(final_path)
    print(f"\nTraining complete. Final model saved to {final_path}.zip")

    vec_env.close()


if __name__ == "__main__":
    main()
