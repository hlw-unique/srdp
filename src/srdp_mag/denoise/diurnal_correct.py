"""Geomagnetic daily variation correction.

The station record is fitted with a Gaussian model (or a smoothing spline) and the
fitted curve is subtracted from the measured field along the ambient field direction.
Because the daily variation is a scalar modulation of ``F``, its vector effect is
simply ``dF * b0_hat`` - which makes the correction exact in the generative model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.config import DiurnalConfig
from ..geo.diurnal import DiurnalFit, fit_diurnal

__all__ = ["correct_diurnal"]


@dataclass
class DiurnalCorrection:
    field: np.ndarray
    correction_nt: np.ndarray
    fit: DiurnalFit


def correct_diurnal(
    b_body: np.ndarray,
    station_nt: np.ndarray,
    t_seconds: np.ndarray,
    cfg: DiurnalConfig,
    b0_hat_body: np.ndarray,
    model: str = "gaussian",
) -> DiurnalCorrection:
    """Return the corrected body field and the removed curve."""
    b = np.asarray(b_body, dtype=float)
    hours = cfg.start_local_time_h + np.asarray(t_seconds, dtype=float) / 3600.0
    fit = fit_diurnal(hours, station_nt, model=model)
    offset = fit.predict(hours)
    corrected = b - (offset * 1e-9)[:, None] * np.asarray(b0_hat_body)[None, :]
    return DiurnalCorrection(field=corrected, correction_nt=offset, fit=fit)
