"""Common protocol for every magnetic field source.

The whole point of the interface is that the scene composer does not know what a
source is: a target, an aircraft, the sea surface or the sensor all return an
``(N, 3)`` array of tesla plus the frame they were computed in, and the composer
rotates and sums them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

__all__ = ["SceneContext", "FieldSource"]

Frame = Literal["earth", "body"]


@dataclass
class SceneContext:
    """Everything a source may need, sampled once per flight."""

    t: np.ndarray                      # (N,) s
    pos_enu: np.ndarray                # (N, 3) m
    vel_enu: np.ndarray                # (N, 3) m/s
    r_body_from_ned: np.ndarray        # (N, 3, 3)
    b_earth_enu: np.ndarray            # (N, 3) T, ambient field at the sensor
    b_earth_body: np.ndarray           # (N, 3) T
    target_enu: np.ndarray             # (3,) m
    cfg: Any = None
    seed: int = 0
    extras: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.t)


class FieldSource(ABC):
    """Base class for all magnetic field contributions."""

    #: frame the source is naturally computed in: "earth" (ENU) or "body" (FRD)
    frame: Frame = "earth"
    #: short identifier used in reports and the UI
    name: str = "source"

    @abstractmethod
    def field(self, ctx: SceneContext) -> np.ndarray:
        """Return an ``(N, 3)`` field in tesla, in :attr:`frame`."""

    def describe(self) -> dict:
        """Metadata written next to every generated dataset."""
        return {"name": self.name, "frame": self.frame}

    def _check(self, values: np.ndarray, ctx: SceneContext) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        if arr.shape != (ctx.n, 3):
            raise ValueError(f"{self.name}: expected {(ctx.n, 3)} got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{self.name}: non-finite field value")
        return arr
