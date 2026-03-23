"""Safety constraint layer for insulin dosing.

Implements hard constraints that no learned policy can override:
1. Insulin-on-board (IOB) cap to prevent insulin stacking
2. Emergency shutoff when BG drops too low
3. Maximum single-dose limit
"""

import numpy as np
from collections import deque


class SafetyLayer:
    """Applies safety constraints to insulin actions before they reach the patient.

    Args:
        iob_cap: Maximum insulin-on-board in units. Default 15.0.
        emergency_shutoff_bg: BG threshold below which insulin is cut to zero.
        max_single_dose: Maximum insulin in a single 5-min step.
        insulin_half_life_min: Half-life of rapid insulin in minutes.
        sample_time_min: Time between actions in minutes.
    """

    def __init__(
        self,
        iob_cap: float = 15.0,
        emergency_shutoff_bg: float = 80.0,
        max_single_dose: float = 5.0,
        insulin_half_life_min: float = 60.0,
        sample_time_min: float = 5.0,
    ):
        self.iob_cap = iob_cap
        self.emergency_shutoff_bg = emergency_shutoff_bg
        self.max_single_dose = max_single_dose
        self.decay_rate = 0.5 ** (sample_time_min / insulin_half_life_min)
        self.iob = 0.0
        self.interventions = 0

    def reset(self) -> None:
        """Reset IOB tracking for a new episode."""
        self.iob = 0.0
        self.interventions = 0

    def apply(self, action: float, current_bg: float) -> float:
        """Apply safety constraints to a proposed insulin dose.

        Args:
            action: Proposed insulin dose (units).
            current_bg: Current CGM blood glucose reading (mg/dL).

        Returns:
            Safe insulin dose after constraints.
        """
        original_action = action

        # Clamp to non-negative
        action = max(0.0, action)

        # Emergency shutoff: no insulin if BG is dropping low
        if current_bg < self.emergency_shutoff_bg:
            action = 0.0

        # Cap single dose
        action = min(action, self.max_single_dose)

        # IOB constraint: don't exceed cap
        headroom = max(0.0, self.iob_cap - self.iob)
        action = min(action, headroom)

        # Update IOB: decay existing + add new
        self.iob = self.iob * self.decay_rate + action

        if action != original_action:
            self.interventions += 1

        return action

    def get_iob(self) -> float:
        """Return current insulin-on-board estimate."""
        return self.iob

    def get_stats(self) -> dict:
        """Return safety layer statistics."""
        return {
            "iob": self.iob,
            "interventions": self.interventions,
        }
