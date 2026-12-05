"""Physical constants used across the simulation (SI units)."""

from __future__ import annotations

import numpy as np

#: Vacuum permeability [H/m]
MU0: float = 4.0 * np.pi * 1e-7
#: mu0 / (4 pi) [H/m] - the factor in front of the dipole field
MU0_4PI: float = 1e-7
#: Standard gravity [m/s^2]
GRAVITY: float = 9.80665
#: Seawater electrical conductivity [S/m]; literature range 3-4.6
SEAWATER_SIGMA: float = 4.0
#: Typical mid-latitude total field [nT]
EARTH_FIELD_NT: float = 50_000.0
#: Steel relative permeability is irrelevant here; we use susceptibility instead.
#: Structural steel susceptibility range (dimensionless).
STEEL_CHI_RANGE: tuple[float, float] = (100.0, 1000.0)
#: Reference acoustic/gravitational constant used by the Pierson-Moskowitz spectrum
PM_ALPHA: float = 0.0081
PM_BETA: float = 0.74

__all__ = [
    "MU0",
    "MU0_4PI",
    "GRAVITY",
    "SEAWATER_SIGMA",
    "EARTH_FIELD_NT",
    "STEEL_CHI_RANGE",
    "PM_ALPHA",
    "PM_BETA",
]
