"""Glycemic control evaluation metrics.

Implements standard clinical metrics for evaluating blood glucose management.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class GlycemicMetrics:
    """Container for glycemic control evaluation metrics."""
    tir: float          # Time in range (70-180 mg/dL) as percentage
    tbr: float          # Time below range (<70 mg/dL) as percentage
    tbr_severe: float   # Time below range severe (<54 mg/dL) as percentage
    tar: float          # Time above range (>180 mg/dL) as percentage
    tar_severe: float   # Time above range severe (>250 mg/dL) as percentage
    mean_bg: float      # Mean blood glucose
    std_bg: float       # Standard deviation of BG
    cv: float           # Coefficient of variation (%)
    hypo_events: int    # Number of severe hypoglycemia events (<54 for >15 min)
    total_insulin: float  # Total insulin delivered
    min_bg: float
    max_bg: float

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    def summary(self) -> str:
        return (
            f"TIR: {self.tir:.1f}% | TBR: {self.tbr:.1f}% | TAR: {self.tar:.1f}%\n"
            f"Mean BG: {self.mean_bg:.0f} mg/dL | CV: {self.cv:.1f}%\n"
            f"Severe hypos: {self.hypo_events} | Total insulin: {self.total_insulin:.1f}U\n"
            f"BG range: [{self.min_bg:.0f}, {self.max_bg:.0f}] mg/dL"
        )


def compute_metrics(
    bg_values: np.ndarray,
    insulin_values: np.ndarray | None = None,
    sample_time_min: int = 5,
) -> GlycemicMetrics:
    """Compute glycemic control metrics from BG trace.

    Args:
        bg_values: Array of blood glucose readings in mg/dL.
        insulin_values: Array of insulin doses (optional).
        sample_time_min: Time between readings in minutes.

    Returns:
        GlycemicMetrics dataclass with all computed metrics.
    """
    bg = np.asarray(bg_values, dtype=np.float64)
    n = len(bg)

    tir = np.mean((bg >= 70) & (bg <= 180)) * 100
    tbr = np.mean(bg < 70) * 100
    tbr_severe = np.mean(bg < 54) * 100
    tar = np.mean(bg > 180) * 100
    tar_severe = np.mean(bg > 250) * 100

    mean_bg = np.mean(bg)
    std_bg = np.std(bg)
    cv = (std_bg / mean_bg * 100) if mean_bg > 0 else 0.0

    # Count severe hypo events (consecutive readings below 54)
    # An event = at least 3 consecutive readings (15 min at 5-min sampling)
    min_consecutive = max(1, 15 // sample_time_min)
    hypo_events = 0
    consecutive = 0
    for val in bg:
        if val < 54:
            consecutive += 1
            if consecutive == min_consecutive:
                hypo_events += 1
        else:
            consecutive = 0

    total_insulin = float(np.sum(insulin_values)) if insulin_values is not None else 0.0

    return GlycemicMetrics(
        tir=tir,
        tbr=tbr,
        tbr_severe=tbr_severe,
        tar=tar,
        tar_severe=tar_severe,
        mean_bg=mean_bg,
        std_bg=std_bg,
        cv=cv,
        hypo_events=hypo_events,
        total_insulin=total_insulin,
        min_bg=float(np.min(bg)),
        max_bg=float(np.max(bg)),
    )
