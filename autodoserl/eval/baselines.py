"""Baseline controllers for comparison with RL agent.

Implements standard basal-bolus and PID controllers using simglucose's
built-in controller infrastructure.
"""

import numpy as np
from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.simulation.env import T1DSimEnv
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.actuator.pump import InsulinPump
from simglucose.simulation.scenario import CustomScenario
from datetime import datetime, timedelta

from autodoserl.eval.metrics import compute_metrics, GlycemicMetrics


def _create_meal_scenario(seed: int = 0) -> CustomScenario:
    """Create a standard meal scenario for baseline evaluation."""
    rng = np.random.RandomState(seed)
    start_time = datetime(2020, 1, 1, 0, 0, 0)
    meals = [
        (timedelta(hours=rng.uniform(6, 9)), rng.uniform(30, 60)),
        (timedelta(hours=rng.uniform(11, 14)), rng.uniform(40, 80)),
        (timedelta(hours=rng.uniform(17, 20)), rng.uniform(50, 90)),
    ]
    return CustomScenario(start_time=start_time, scenario=meals)


def _run_controller(patient_name: str, controller, n_episodes: int = 10, seed: int = 0):
    """Run a controller for multiple episodes and collect results.

    Returns:
        List of (bg_trace, insulin_trace) tuples.
    """
    results = []

    for ep in range(n_episodes):
        patient = T1DPatient.withName(patient_name)
        sensor = CGMSensor.withName("Dexcom", seed=seed + ep)
        pump = InsulinPump.withName("Insulet")
        scenario = _create_meal_scenario(seed=seed + ep)

        env = T1DSimEnv(patient, sensor, pump, scenario)
        obs, reward, done, info = env.reset()

        bg_trace = []
        insulin_trace = []

        for _ in range(288):  # 24 hours at 5-min intervals
            action = controller.policy(obs, reward, done, **info)
            obs, reward, done, info = env.step(action)
            bg_trace.append(obs.CGM)
            insulin_trace.append(action.basal + action.bolus)
            if done:
                break

        results.append((np.array(bg_trace), np.array(insulin_trace)))

    return results


def run_basal_bolus(
    patient_name: str,
    n_episodes: int = 10,
    seed: int = 0,
) -> list[GlycemicMetrics]:
    """Run the built-in basal-bolus controller and compute metrics.

    Args:
        patient_name: Patient ID.
        n_episodes: Number of evaluation episodes.
        seed: Random seed.

    Returns:
        List of GlycemicMetrics, one per episode.
    """
    controller = BBController()
    traces = _run_controller(patient_name, controller, n_episodes, seed)

    metrics = []
    for bg_trace, insulin_trace in traces:
        m = compute_metrics(bg_trace, insulin_trace)
        metrics.append(m)

    return metrics


class SimplePIDController:
    """Simple PID controller for blood glucose regulation.

    Targets a setpoint BG and outputs insulin adjustment.
    """

    def __init__(
        self,
        setpoint: float = 120.0,
        kp: float = 0.001,
        ki: float = 0.00005,
        kd: float = 0.005,
        basal_rate: float = 1.0,
    ):
        self.setpoint = setpoint
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.basal_rate = basal_rate
        self._integral = 0.0
        self._prev_error = 0.0

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0

    def compute(self, bg: float, sample_time: float = 5.0) -> float:
        """Compute insulin dose given current BG."""
        error = bg - self.setpoint
        self._integral += error * sample_time
        derivative = (error - self._prev_error) / sample_time
        self._prev_error = error

        correction = self.kp * error + self.ki * self._integral + self.kd * derivative
        dose = self.basal_rate + correction

        return max(0.0, dose)


def run_pid(
    patient_name: str,
    n_episodes: int = 10,
    seed: int = 0,
) -> list[GlycemicMetrics]:
    """Run PID controller and compute metrics.

    Args:
        patient_name: Patient ID.
        n_episodes: Number of evaluation episodes.
        seed: Random seed.

    Returns:
        List of GlycemicMetrics, one per episode.
    """
    from simglucose.controller.base import Action

    results = []

    for ep in range(n_episodes):
        patient = T1DPatient.withName(patient_name)
        sensor = CGMSensor.withName("Dexcom", seed=seed + ep)
        pump = InsulinPump.withName("Insulet")
        scenario = _create_meal_scenario(seed=seed + ep)

        env = T1DSimEnv(patient, sensor, pump, scenario)
        obs, reward, done, info = env.reset()

        pid = SimplePIDController()
        bg_trace = []
        insulin_trace = []

        for _ in range(288):
            dose = pid.compute(obs.CGM)
            action = Action(basal=dose, bolus=0.0)
            obs, reward, done, info = env.step(action)
            bg_trace.append(obs.CGM)
            insulin_trace.append(dose)
            if done:
                break

        m = compute_metrics(np.array(bg_trace), np.array(insulin_trace))
        results.append(m)

    return results
