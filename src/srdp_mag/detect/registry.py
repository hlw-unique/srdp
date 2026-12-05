"""Detector registry.

Every detector in this package exposes the same calling convention so that the API,
the Monte-Carlo sweep and future plugins do not have to grow another ``if detector ==``
branch:

    result = run_detector("ml_tf", DetectorInput(signal, fs, tau_s, ...))

The registry stores lazy factories.  Importing this module must stay cheap: the web
API is usable without torch/torchvision, and only pays for them when a detector that
needs them is actually invoked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..core.config import DetectionConfig

__all__ = [
    "DetectorInput",
    "DetectorFn",
    "register",
    "register_lazy",
    "get_detector",
    "run_detector",
    "available_detectors",
]

DetectorFn = Callable[["DetectorInput"], dict]


@dataclass
class DetectorInput:
    """Everything a detector is allowed to know about one detection request."""

    signal: np.ndarray
    fs: float
    tau_s: float
    tau_bank_s: list[float] = field(default_factory=list)
    valid: np.ndarray | None = None
    detection: "DetectionConfig | None" = None
    extra: dict[str, Any] = field(default_factory=dict)


_REGISTRY: dict[str, DetectorFn] = {}
_LAZY: dict[str, Callable[[], DetectorFn]] = {}


def register(name: str) -> Callable[[DetectorFn], DetectorFn]:
    """Register an eager detector function."""

    def decorator(function: DetectorFn) -> DetectorFn:
        _REGISTRY[name] = function
        _LAZY.pop(name, None)
        return function

    return decorator


def register_lazy(name: str, factory: Callable[[], DetectorFn]) -> None:
    """Register a detector that is imported on first use (keeps torch out of startup)."""
    _LAZY[name] = factory
    _REGISTRY.pop(name, None)


def get_detector(name: str) -> DetectorFn:
    if name in _REGISTRY:
        return _REGISTRY[name]
    if name in _LAZY:
        function = _LAZY.pop(name)()
        _REGISTRY[name] = function
        return function
    known = ", ".join(sorted(available_detectors()))
    raise KeyError(f"unknown detector {name!r}; available: {known or '(none)'}")


def run_detector(name: str, request: DetectorInput) -> dict:
    return get_detector(name)(request)


def available_detectors() -> list[str]:
    return sorted(set(_REGISTRY) | set(_LAZY))


# --------------------------------------------------------------------------- adapters
# Imported lazily so that importing srdp_mag.detect.registry does not import numpy-
# heavy modules until a detector is actually used.


def _obf_factory() -> DetectorFn:
    from .obf import obf_detect

    def detect(request: DetectorInput) -> dict:
        cfg = request.detection.obf if request.detection is not None else None
        return obf_detect(
            request.signal,
            request.fs,
            request.tau_bank_s or [request.tau_s],
            window_sigma=cfg.window_sigma if cfg else 4.0,
            pfa=cfg.pfa if cfg else 1e-3,
            min_separation_s=cfg.min_separation_s if cfg else 5.0,
            valid=request.valid,
            threshold_mode=request.extra.get("threshold_mode", "mc"),
        )

    return detect


def _energy_factory() -> DetectorFn:
    from .baseline import energy_detect

    def detect(request: DetectorInput) -> dict:
        cfg = request.detection.obf if request.detection is not None else None
        window_s = request.extra.get(
            "energy_window_s",
            (cfg.window_sigma * request.tau_s) if cfg else 8.0,
        )
        return energy_detect(
            request.signal,
            request.fs,
            window_s=float(window_s),
            pfa=cfg.pfa if cfg else 1e-3,
            min_separation_s=cfg.min_separation_s if cfg else 5.0,
            valid=request.valid,
        )

    return detect


def _ml_factory() -> DetectorFn:
    from .ml.infer import ml_detect

    def detect(request: DetectorInput) -> dict:
        cfg = request.detection
        detections = ml_detect(
            request.signal,
            request.fs,
            model_path=cfg.ml_model_path if cfg else "artifacts/cnn_mad.pt",
            threshold=cfg.ml_threshold if cfg else 0.5,
            min_separation_s=cfg.obf.min_separation_s if cfg else 5.0,
        )
        score = np.zeros(len(request.signal), dtype=float)
        for detection in detections:
            score[max(0, detection.index - 1) : detection.index + 2] = max(
                score[max(0, detection.index - 1) : detection.index + 2].max(initial=0.0),
                detection.score,
            )
        return {
            "detections": detections,
            "score": score,
            "threshold": cfg.ml_threshold if cfg else 0.5,
            "window_samples": cfg.ml_window if cfg else 512,
            "window_s": (cfg.ml_window / request.fs) if cfg and request.fs else 0.0,
        }

    return detect


def _ml_tf_factory() -> DetectorFn:
    from .ml_tf.infer import ml_tf_detect

    def detect(request: DetectorInput) -> dict:
        return ml_tf_detect(
            request.signal,
            request.fs,
            request.tau_s,
            request.detection.ml_tf if request.detection is not None else None,
            valid=request.valid,
        )

    return detect


register_lazy("obf", _obf_factory)
register_lazy("vector_obf", _obf_factory)
register_lazy("energy", _energy_factory)
register_lazy("ml", _ml_factory)
register_lazy("ml_tf", _ml_tf_factory)
