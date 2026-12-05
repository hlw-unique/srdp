"""Detection metrics: event matching, ROC and detection probability."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["match_detections", "roc", "pd_at_pfa", "auc"]


def match_detections(
    detections,
    truth_time: float,
    tolerance_s: float,
) -> tuple[bool, int]:
    """Return ``(hit, n_false_alarms)`` for one trial.

    A detection counts as a hit when it lands within ``tolerance_s`` of the true
    closest approach.  Every other detection is a false alarm.
    """
    hits = 0
    false_alarms = 0
    for detection in detections:
        if abs(float(detection.time_s) - truth_time) <= tolerance_s:
            hits += 1
        else:
            false_alarms += 1
    return hits > 0, false_alarms


def roc(null_scores: np.ndarray, alt_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ROC curve from two sets of scores."""
    null = np.sort(np.asarray(null_scores, dtype=float))
    alt = np.sort(np.asarray(alt_scores, dtype=float))
    thresholds = np.unique(np.concatenate([null, alt]))
    pfa = np.searchsorted(null, thresholds, side="left") / max(len(null), 1)
    pd = 1.0 - np.searchsorted(alt, thresholds, side="left") / max(len(alt), 1)
    return pfa, pd


def pd_at_pfa(null_scores: np.ndarray, alt_scores: np.ndarray, pfa: float) -> float:
    null = np.asarray(null_scores, dtype=float)
    alt = np.asarray(alt_scores, dtype=float)
    if null.size == 0 or alt.size == 0:
        return float("nan")
    threshold = float(np.quantile(null, 1.0 - pfa))
    return float(np.mean(alt > threshold))


def auc(null_scores: np.ndarray, alt_scores: np.ndarray) -> float:
    pfa, pd = roc(null_scores, alt_scores)
    return float(np.trapezoid(pd, pfa)) if hasattr(np, "trapezoid") else float(np.trapz(pd, pfa))
