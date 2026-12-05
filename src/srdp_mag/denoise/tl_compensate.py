"""Tolles-Lawson compensation.

Two regression variants share one code path:

* **vector (21 columns)** - three equations per sample, design matrix
  ``[1, Bx, By, Bz, dBx, dBy, dBz]`` per body axis.  This exactly inverts the
  generative model used by :mod:`srdp_mag.sources.aircraft_tl`.
* **scalar 16-term** - one equation per sample on the direction cosines
  ``u = B/|B|``: 3 permanent + 5 induced (u1^2, u2^2, u1u2, u1u3, u2u3) + 8 eddy.
  This is the classical airborne form and is what a real system fits from |B|.

Both use ridge, because the design matrix is ill-conditioned by construction: all
regressors are functions of two attitude angles.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..sources.aircraft_tl import causal_derivative

__all__ = ["TLFit", "design_matrix_vector", "fit_vector_tl", "design_matrix_scalar_16"]


@dataclass
class TLFit:
    """Fitted compensation model plus the diagnostics the report needs."""

    coefficients: np.ndarray
    residual_before_rms_nt: float
    residual_after_rms_nt: float
    condition_number: float
    rank: int
    n_terms: int
    variant: str
    meta: dict = field(default_factory=dict)

    @property
    def improvement_ratio(self) -> float:
        if self.residual_after_rms_nt <= 0:
            return float("inf")
        return self.residual_before_rms_nt / self.residual_after_rms_nt


def design_matrix_vector(
    b_body: np.ndarray, dt_s: float, eddy_lag_s: float
) -> np.ndarray:
    """(N, 3, 21) per-axis design blocks, flattened to (3N, 21)."""
    dbdt = causal_derivative(b_body, dt_s, eddy_lag_s)
    ones = np.ones((len(b_body), 1))
    block = np.hstack([ones, b_body, dbdt])          # (N, 7)
    rows = np.zeros((len(b_body), 3, 21))
    for axis in range(3):
        rows[:, axis, axis * 7 : (axis + 1) * 7] = block
    return rows.reshape(3 * len(b_body), 21)


def design_matrix_scalar_16(
    b_body: np.ndarray, dt_s: float, eddy_lag_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Coordinate-system form: the column order is the standard Leliak 16-term set."""
    u = b_body / np.linalg.norm(b_body, axis=1, keepdims=True)
    du = causal_derivative(u, dt_s, eddy_lag_s)
    field = np.linalg.norm(b_body, axis=1)
    u1, u2, u3 = u[:, 0], u[:, 1], u[:, 2]
    d1, d2, d3 = du[:, 0], du[:, 1], du[:, 2]
    columns = [
        u1, u2, u3,
        field * u1 * u1, field * u2 * u2, field * u1 * u2,
        field * u1 * u3, field * u2 * u3,
        field * u1 * d1, field * u1 * d2, field * u1 * d3,
        field * u2 * d1, field * u2 * d2, field * u2 * d3,
        field * u3 * d1, field * u3 * d2,
    ]
    return np.column_stack(columns), field


def _ridge(a: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, int, float]:
    """Ridge regression on *standardised* columns.

    The TL design matrix mixes columns of vastly different scale (a constant column of
    order 1, field columns of order 5e-5, derivative columns of order 1e-6).  Adding
    ``lam * I`` without standardising would penalise the small columns into oblivion -
    which is exactly what a naive ridge implementation does to the eddy terms.
    """
    scale = np.sqrt(np.sum(a * a, axis=0))
    scale[scale == 0.0] = 1.0
    a_scaled = a / scale
    gram = a_scaled.T @ a_scaled
    if lam > 0:
        gram = gram + lam * float(np.trace(gram)) / max(len(gram), 1) * np.eye(len(gram))
    beta_scaled = np.linalg.solve(gram, a_scaled.T @ y)
    beta = beta_scaled / scale
    rank = int(np.linalg.matrix_rank(a_scaled))
    cond = float(np.linalg.cond(gram))
    return beta, rank, cond


def fit_vector_tl(
    b_measured: np.ndarray,
    b_ambient: np.ndarray,
    dt_s: float,
    eddy_lag_s: float,
    *,
    fit_mask: np.ndarray | None = None,
    lam: float = 1e-6,
) -> tuple[TLFit, np.ndarray]:
    """Fit and subtract the aircraft interference from a body-frame record.

    Returns the fit diagnostics and the compensated ``(N, 3)`` body field.
    """
    b = np.asarray(b_measured, dtype=float)
    a0 = np.asarray(b_ambient, dtype=float)
    interference = b - a0
    if fit_mask is None:
        fit_mask = np.ones(len(b), dtype=bool)

    matrix = design_matrix_vector(a0, dt_s, eddy_lag_s)
    target = interference.reshape(-1)
    rows = np.repeat(fit_mask, 3)
    beta, rank, cond = _ridge(matrix[rows], target[rows], lam)

    predicted = (matrix @ beta).reshape(b.shape)
    compensated = b - predicted
    fit = TLFit(
        coefficients=beta,
        residual_before_rms_nt=float(np.sqrt(np.mean(np.sum(interference**2, axis=1))) * 1e9),
        residual_after_rms_nt=float(
            np.sqrt(np.mean(np.sum((interference - predicted) ** 2, axis=1))) * 1e9
        ),
        condition_number=cond,
        rank=rank,
        n_terms=21,
        variant="vector",
        meta={
            "fit_samples": int(np.sum(fit_mask)),
            "eddy_lag_s": eddy_lag_s,
            "lambda": lam,
            "note": "21 columns: [1, Bx, By, Bz, dBx, dBy, dBz] per body axis",
        },
    )
    return fit, compensated


def fit_scalar_tl(
    b_measured: np.ndarray,
    b_ambient: np.ndarray,
    dt_s: float,
    eddy_lag_s: float,
    *,
    fit_mask: np.ndarray | None = None,
    lam: float = 1e-6,
) -> TLFit:
    """Classical 16-term scalar fit; returns diagnostics only.

    The scalar correction is obtained by projecting the fitted coefficients onto the
    direction cosines of the *measured* field.
    """
    b = np.asarray(b_measured, dtype=float)
    a0 = np.asarray(b_ambient, dtype=float)
    if fit_mask is None:
        fit_mask = np.ones(len(b), dtype=bool)
    matrix, field = design_matrix_scalar_16(a0, dt_s, eddy_lag_s)
    u = a0 / np.linalg.norm(a0, axis=1, keepdims=True)
    observed = (b - a0) @ np.array([0.0, 0.0, 0.0]) + (np.linalg.norm(b, axis=1) - field)
    del u
    beta, rank, cond = _ridge(matrix[fit_mask], observed[fit_mask], lam)
    predicted = matrix @ beta
    residual = observed - predicted
    return TLFit(
        coefficients=beta,
        residual_before_rms_nt=float(np.sqrt(np.mean(observed**2)) * 1e9),
        residual_after_rms_nt=float(np.sqrt(np.mean(residual**2)) * 1e9),
        condition_number=cond,
        rank=rank,
        n_terms=16,
        variant="scalar16",
        meta={"fit_samples": int(np.sum(fit_mask)), "eddy_lag_s": eddy_lag_s, "lambda": lam},
    )
