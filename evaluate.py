"""Evaluation entry point for AutoDoseRL.

Compares trained RL agent against basal-bolus and PID baselines.

Usage:
    python evaluate.py --model checkpoints/final_model.zip --episodes 100
"""

import argparse
import os
import json
import numpy as np

from stable_baselines3 import PPO

from autodoserl.env.wrapper import AutoDoseEnv, ALL_PATIENTS, ADULT_PATIENTS, ADOLESCENT_PATIENTS, CHILD_PATIENTS
from autodoserl.eval.metrics import compute_metrics, GlycemicMetrics
from autodoserl.eval.baselines import run_basal_bolus, run_pid
from autodoserl.eval.plots import plot_comparison


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate AutoDoseRL agent")
    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to trained model (e.g., checkpoints/final_model.zip)",
    )
    parser.add_argument(
        "--patient", type=str, default="adult#001",
        help="Patient ID or 'all' or 'adults'/'adolescents'/'children'",
    )
    parser.add_argument(
        "--episodes", type=int, default=100,
        help="Number of evaluation episodes per patient",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--output-dir", type=str, default="results",
        help="Directory to save results and figures",
    )
    parser.add_argument(
        "--no-baselines", action="store_true",
        help="Skip baseline evaluation (faster)",
    )
    return parser.parse_args()


def get_patient_list(patient_arg: str) -> list[str]:
    """Parse patient argument into list of patient names."""
    mapping = {
        "all": ALL_PATIENTS,
        "adults": ADULT_PATIENTS,
        "adolescents": ADOLESCENT_PATIENTS,
        "children": CHILD_PATIENTS,
    }
    return mapping.get(patient_arg.lower(), [patient_arg])


def evaluate_rl(model_path: str, patient_name: str, n_episodes: int, seed: int) -> list[GlycemicMetrics]:
    """Evaluate the RL agent on a patient."""
    model = PPO.load(model_path)
    metrics_list = []

    for ep in range(n_episodes):
        env = AutoDoseEnv(patient_name=patient_name, seed=seed + ep)
        obs, _ = env.reset()

        bg_trace = []
        insulin_trace = []

        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            bg_trace.append(info["bg"])
            insulin_trace.append(info["insulin"])
            done = terminated or truncated

        m = compute_metrics(np.array(bg_trace), np.array(insulin_trace))
        metrics_list.append(m)

    return metrics_list


def aggregate_metrics(metrics_list: list[GlycemicMetrics]) -> dict:
    """Compute mean and std of metrics across episodes."""
    if not metrics_list:
        return {}
    fields = list(metrics_list[0].to_dict().keys())
    result = {}
    for f in fields:
        values = [getattr(m, f) for m in metrics_list]
        result[f"{f}_mean"] = float(np.mean(values))
        result[f"{f}_std"] = float(np.std(values))
    return result


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    patients = get_patient_list(args.patient)
    print(f"Evaluating on {len(patients)} patient(s): {patients}")
    print(f"Episodes per patient: {args.episodes}")
    print()

    all_results = {}

    for patient in patients:
        print(f"\n{'='*60}")
        print(f"Patient: {patient}")
        print(f"{'='*60}")

        results = {"patient": patient}

        # RL agent
        print("  Running RL agent...")
        rl_metrics = evaluate_rl(args.model, patient, args.episodes, args.seed)
        results["rl"] = aggregate_metrics(rl_metrics)
        print(f"  RL:  {rl_metrics[0].summary().splitlines()[0]}")

        if not args.no_baselines:
            # Basal-bolus baseline
            print("  Running basal-bolus baseline...")
            bb_metrics = run_basal_bolus(patient, args.episodes, args.seed)
            results["basal_bolus"] = aggregate_metrics(bb_metrics)
            print(f"  BB:  {bb_metrics[0].summary().splitlines()[0]}")

            # PID baseline
            print("  Running PID baseline...")
            pid_metrics = run_pid(patient, args.episodes, args.seed)
            results["pid"] = aggregate_metrics(pid_metrics)
            print(f"  PID: {pid_metrics[0].summary().splitlines()[0]}")

            # Comparison plot for this patient
            comparison = {"RL (Ours)": rl_metrics, "Basal-Bolus": bb_metrics, "PID": pid_metrics}
            fig = plot_comparison(
                comparison,
                save_path=os.path.join(args.output_dir, f"comparison_{patient.replace('#', '_')}.png"),
            )
            import matplotlib.pyplot as plt
            plt.close(fig)

        all_results[patient] = results

    # Save results as JSON
    results_path = os.path.join(args.output_dir, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Print summary table
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"{'Patient':<20} {'Controller':<15} {'TIR':>8} {'TBR':>8} {'TAR':>8} {'Mean BG':>10}")
    print("-" * 80)

    for patient, res in all_results.items():
        for ctrl_name, ctrl_key in [("RL", "rl"), ("Basal-Bolus", "basal_bolus"), ("PID", "pid")]:
            if ctrl_key in res:
                d = res[ctrl_key]
                print(
                    f"{patient:<20} {ctrl_name:<15} "
                    f"{d['tir_mean']:>7.1f}% {d['tbr_mean']:>7.1f}% "
                    f"{d['tar_mean']:>7.1f}% {d['mean_bg_mean']:>9.0f}"
                )
        print()


if __name__ == "__main__":
    main()
