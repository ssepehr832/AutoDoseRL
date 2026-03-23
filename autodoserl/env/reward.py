"""Reward functions for the insulin dosing environment.

Implements the Magni risk index which asymmetrically penalizes
hypoglycemia more than hyperglycemia, matching clinical priorities.
"""

import numpy as np


def magni_risk_index(bg: float) -> float:
    """Compute the Magni risk index for a given blood glucose value.

    The risk function is based on:
        risk = 10 * f(BG)^2
    where f(BG) = 1.509 * (ln(BG)^1.084 - 5.381)

    Lower BG values produce higher risk (hypoglycemia is more dangerous).

    Args:
        bg: Blood glucose in mg/dL. Clamped to [1, 600].

    Returns:
        Non-negative risk value. Higher means more dangerous.
    """
    bg = np.clip(bg, 1, 600)
    f_bg = 1.509 * (np.log(bg) ** 1.084 - 5.381)
    return 10.0 * f_bg ** 2


def magni_risk_reward(bg: float) -> float:
    """Convert Magni risk index to a reward signal.

    Returns a negative reward proportional to risk, so the agent is
    incentivized to minimize glycemic risk.

    Args:
        bg: Blood glucose in mg/dL.

    Returns:
        Reward value (non-positive). 0.0 is optimal (~112 mg/dL).
    """
    return -magni_risk_reward_raw(bg)


def magni_risk_reward_raw(bg: float) -> float:
    """Raw risk value (positive). Used internally."""
    return magni_risk_index(bg)


def zone_reward(bg: float) -> float:
    """Simple zone-based reward for debugging/comparison.

    Returns:
        +1.0 if in range [70, 180], -1.0 if hypo (<70), -0.5 if hyper (>180).
    """
    if bg < 70:
        return -1.0
    elif bg > 180:
        return -0.5
    return 1.0


def composite_reward(bg: float, insulin: float, alpha: float = 1.0, beta: float = 0.1) -> float:
    """Combined reward: Magni risk + hypo penalty + insulin usage penalty.

    The Magni risk index already penalizes hypo more than hyper, but we add
    an explicit hard penalty below 70 mg/dL to give the agent a clearer
    gradient away from dangerous lows.

    Args:
        bg: Blood glucose in mg/dL.
        insulin: Insulin dose administered.
        alpha: Weight for the Magni risk component.
        beta: Weight for the insulin penalty component.

    Returns:
        Combined reward signal.
    """
    risk = magni_risk_index(bg)

    # Explicit hypoglycemia penalty — linear ramp below 70
    hypo_penalty = 0.0
    if bg < 70:
        hypo_penalty = (70 - bg) * 2.0  # Steep penalty as BG drops
    if bg < 54:
        hypo_penalty += (54 - bg) * 5.0  # Even steeper for severe hypo

    return -(alpha * risk + hypo_penalty + beta * insulin)
