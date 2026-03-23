"""Custom Gymnasium wrapper for the simglucose environment.

Wraps the simglucose T1DSimEnv to provide:
- Continuous action space with non-linear insulin mapping
- Rolling window observation (CGM history + IOB + time encoding)
- Integrated reward computation and safety layer
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from simglucose.simulation.env import T1DSimEnv
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.actuator.pump import InsulinPump
from simglucose.simulation.scenario import CustomScenario
from simglucose.controller.base import Action
from datetime import datetime, timedelta

from autodoserl.env.reward import composite_reward
from autodoserl.env.safety import SafetyLayer


# Available patients in simglucose (format: "type#NNN")
ADULT_PATIENTS = [f"adult#{i:03d}" for i in range(1, 11)]
ADOLESCENT_PATIENTS = [f"adolescent#{i:03d}" for i in range(1, 11)]
CHILD_PATIENTS = [f"child#{i:03d}" for i in range(1, 11)]
ALL_PATIENTS = ADULT_PATIENTS + ADOLESCENT_PATIENTS + CHILD_PATIENTS


def _make_patient_name(patient_id: str) -> str:
    """Normalize patient name for simglucose."""
    # simglucose expects format like 'adult#001'
    return patient_id


def _create_random_meal_scenario(seed: int | None = None) -> CustomScenario:
    """Create a random meal scenario for a 24-hour simulation.

    Generates 3 meals (breakfast, lunch, dinner) with random timing
    and carbohydrate amounts.
    """
    rng = np.random.RandomState(seed)
    start_time = datetime(2020, 1, 1, 0, 0, 0)

    # Random meal times (hours) and carb amounts (grams)
    meals = []
    # Breakfast: 6-9am, 30-60g
    meals.append((rng.uniform(6, 9), rng.uniform(30, 60)))
    # Lunch: 11-14, 40-80g
    meals.append((rng.uniform(11, 14), rng.uniform(40, 80)))
    # Dinner: 17-20, 50-90g
    meals.append((rng.uniform(17, 20), rng.uniform(50, 90)))
    # Optional snack: 30% chance
    if rng.random() < 0.3:
        meals.append((rng.uniform(14, 17), rng.uniform(10, 30)))

    scenario = CustomScenario(
        start_time=start_time,
        scenario=[(timedelta(hours=t), c) for t, c in meals],
    )
    return scenario


class AutoDoseEnv(gym.Env):
    """Gymnasium environment wrapping simglucose for RL insulin dosing.

    Observation space: [cgm_history..., insulin_on_board, sin(time), cos(time), body_weight]
    Action space: Continuous [-1, 1] mapped to insulin dose via non-linear transform.

    Args:
        patient_name: Patient ID (e.g., 'adult#001').
        history_len: Number of past CGM readings to include in observation.
        sample_time: Minutes between steps (default 5).
        max_episode_steps: Maximum steps per episode (288 = 24 hours at 5min).
        reward_fn: Reward function to use. Default 'composite'.
        seed: Random seed.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        patient_name: str = "adult#001",
        history_len: int = 12,
        sample_time: int = 5,
        max_episode_steps: int = 288,
        reward_fn: str = "composite",
        seed: int | None = None,
    ):
        super().__init__()
        self.patient_name = patient_name
        self.history_len = history_len
        self.sample_time = sample_time
        self.max_episode_steps = max_episode_steps
        self.reward_fn_name = reward_fn
        self._seed = seed
        self._step_count = 0

        # Get patient body weight for observation (normalized)
        _tmp_patient = T1DPatient.withName(self.patient_name)
        self._body_weight = float(_tmp_patient._params.BW)

        # Observation: CGM history + IOB + sin(time) + cos(time) + body_weight
        obs_dim = history_len + 4
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # Action: continuous [-1, 1], mapped non-linearly to insulin dose
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )

        # Safety layer — tighter constraints for realistic dosing
        self.safety = SafetyLayer(
            iob_cap=5.0,              # Max 5U on board (was 15)
            emergency_shutoff_bg=110.0, # Cut insulin at 110 mg/dL (was 80)
            max_single_dose=0.3,       # Match action mapping max (was 5.0)
        )

        # CGM history buffer
        self._cgm_history = np.zeros(history_len, dtype=np.float32)

        # Will be initialized in reset()
        self._env = None
        self._current_bg = 140.0  # Initial estimate

    def _action_to_insulin(self, action: float) -> float:
        """Non-linear mapping from [-1, 1] to insulin dose.

        Designed so that action=0 gives a reasonable basal rate, not zero.
        This ensures a randomly initialized policy (mean ≈ 0) starts with
        sensible dosing, and deterministic evaluation works correctly.

        action = -1  →  0.0 U   (complete shutoff)
        action =  0  →  ~0.08 U (≈1 U/hr basal rate)
        action = +1  →  0.3 U   (≈3.6 U/hr, correction bolus)
        """
        max_dose = 0.3   # Max dose per 5-min step
        # Shift action from [-1,1] to [0,1], then apply exponential mapping
        t = (action + 1.0) / 2.0  # t in [0, 1]
        t = np.clip(t, 0.0, 1.0)
        # Exponential mapping for fine-grained control at low end
        dose = max_dose * (np.exp(2.0 * t) - 1.0) / (np.exp(2.0) - 1.0)
        return dose

    def _build_obs(self, cgm: float, current_time: datetime) -> np.ndarray:
        """Construct observation vector from current state."""
        # Normalize CGM to roughly [-1, 1] range centered at 120
        norm_history = (self._cgm_history - 120.0) / 100.0

        # Insulin on board (normalized)
        iob = self.safety.get_iob() / self.safety.iob_cap

        # Time of day encoding
        minutes = current_time.hour * 60 + current_time.minute
        time_sin = np.sin(2 * np.pi * minutes / 1440)
        time_cos = np.cos(2 * np.pi * minutes / 1440)

        # Body weight normalized: center ~80kg, scale so range maps to ~[-1, 1]
        norm_bw = (self._body_weight - 80.0) / 40.0

        obs = np.concatenate([norm_history, [iob, time_sin, time_cos, norm_bw]])
        return obs.astype(np.float32)

    def _get_reward(self, bg: float, insulin: float) -> float:
        """Compute reward for current step."""
        return composite_reward(bg, insulin)

    def reset(self, seed=None, options=None):
        """Reset the environment for a new episode."""
        super().reset(seed=seed)
        if seed is not None:
            self._seed = seed

        # Generate a unique scenario seed each episode so the agent
        # doesn't memorize a single meal pattern.  When self._seed is
        # set we derive from it + an incrementing counter; otherwise
        # we let numpy pick a random seed.
        self._episode_counter = getattr(self, "_episode_counter", 0) + 1
        if self._seed is not None:
            episode_seed = (self._seed * 7919 + self._episode_counter) % (2**31)
        else:
            episode_seed = np.random.randint(0, 2**31)

        # Create simglucose components
        patient = T1DPatient.withName(self.patient_name)
        sensor = CGMSensor.withName("Dexcom", seed=episode_seed)
        pump = InsulinPump.withName("Insulet")
        scenario = _create_random_meal_scenario(seed=episode_seed)

        self._env = T1DSimEnv(patient, sensor, pump, scenario)
        obs, _, _, info = self._env.reset()

        # Initialize state
        cgm_value = obs.CGM
        self._current_bg = cgm_value
        self._cgm_history = np.full(self.history_len, cgm_value, dtype=np.float32)
        self._step_count = 0
        self.safety.reset()

        start_time = datetime(2020, 1, 1, 0, 0, 0)
        observation = self._build_obs(cgm_value, start_time)
        return observation, {}

    def step(self, action):
        """Execute one step in the environment.

        Args:
            action: Array of shape (1,) with value in [-1, 1].

        Returns:
            observation, reward, terminated, truncated, info
        """
        # Map action to insulin dose
        raw_action = float(action[0]) if hasattr(action, '__len__') else float(action)
        insulin_dose = self._action_to_insulin(raw_action)

        # Apply safety constraints
        safe_dose = self.safety.apply(insulin_dose, self._current_bg)

        # Step the simglucose environment
        act = Action(basal=safe_dose, bolus=0.0)
        obs, _, _, info = self._env.step(act)

        cgm_value = obs.CGM
        self._current_bg = cgm_value

        # Update CGM history (shift left, append new)
        self._cgm_history = np.roll(self._cgm_history, -1)
        self._cgm_history[-1] = cgm_value

        # Compute reward
        reward = self._get_reward(cgm_value, safe_dose)

        # Step tracking
        self._step_count += 1
        current_time = datetime(2020, 1, 1, 0, 0, 0) + timedelta(
            minutes=self._step_count * self.sample_time
        )

        # Termination conditions
        terminated = cgm_value < 20 or cgm_value > 600  # Extreme BG = done
        truncated = self._step_count >= self.max_episode_steps

        observation = self._build_obs(cgm_value, current_time)

        info.update({
            "bg": cgm_value,
            "insulin": safe_dose,
            "raw_insulin": insulin_dose,
            "iob": self.safety.get_iob(),
            "safety_interventions": self.safety.get_stats()["interventions"],
            "step": self._step_count,
        })

        return observation, reward, terminated, truncated, info
