"""Time-frequency representations for the magnetic-anomaly CNN.

The anomaly of a dipole passing at constant velocity is an Anderson pulse:
broadband, short-lived and *not* a sinusoid.  A plain spectrogram therefore smears its
energy over a wide frequency band.  Synchrosqueezing reassigns every STFT coefficient
to its instantaneous frequency, which concentrates oscillatory ridges and makes the
image easier for a small CNN to read.

SciPy (as shipped in this project) does not provide ``ssq_stft``, so the transform is
implemented here in ~50 lines and covered by ``tests/test_tf.py``.  Treat the output as
an image: ``compute_tf`` returns log-power already cropped to the target band and
resampled to a fixed square grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.ndimage import zoom as _zoom
from scipy.signal import butter, get_window, sosfilt, sosfiltfilt

__all__ = [
    "TFResult",
    "bandpass",
    "robust_sigma",
    "stft_power",
    "ssq_power",
    "compute_tf",
    "prepare_record",
]

_EPS = 1e-12


@dataclass
class TFResult:
    image: np.ndarray          # (image_size, image_size), log power
    power: np.ndarray          # cropped, resampled power (not logged)
    freqs_hz: np.ndarray
    times_s: np.ndarray


def _option(meta: Any, key: str, default: Any) -> Any:
    if meta is None:
        return default
    if isinstance(meta, Mapping):
        return meta.get(key, default)
    return getattr(meta, key, default)


def bandpass(
    x: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
    *,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass, safe for short records."""
    data = np.asarray(x, dtype=float)
    if data.size < 8 or fs <= 0:
        return data
    nyquist = 0.5 * fs
    low = max(float(low_hz), 0.0)
    high = min(float(high_hz), 0.99 * nyquist)
    if high <= low:
        return data
    try:
        if low <= 0.0:
            sos = butter(order, high, btype="lowpass", fs=fs, output="sos")
        else:
            sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    except ValueError:
        return data
    # filtfilt needs a record considerably longer than the filter order.
    if data.size > 3 * (2 * order + 1):
        return sosfiltfilt(sos, data)
    return sosfilt(sos, data)


def robust_sigma(x: np.ndarray) -> float:
    """MAD-based noise scale; falls back to the standard deviation."""
    data = np.asarray(x, dtype=float)
    if data.size == 0:
        return 1.0
    median = float(np.median(data))
    mad = float(np.median(np.abs(data - median)))
    value = 1.4826 * mad
    if not np.isfinite(value) or value <= _EPS:
        value = float(np.std(data))
    if not np.isfinite(value) or value <= _EPS:
        value = 1.0
    return value


def _frames(x: np.ndarray, nfft: int, hop: int) -> np.ndarray:
    data = np.asarray(x, dtype=float)
    if data.size < nfft:
        data = np.pad(data, (nfft - data.size, 0))
    count = 1 + (data.size - nfft) // hop
    index = np.arange(nfft)[None, :] + hop * np.arange(count)[:, None]
    return data[index]  # (frames, nfft)


def _stft_complex(
    x: np.ndarray,
    fs: float,
    nfft: int,
    hop: int,
    *,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frames = _frames(x, nfft, hop)
    taper = get_window(window, nfft, fftbins=True)
    spectrum = np.fft.rfft(frames * taper[None, :], axis=1).T  # (freq, frames)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    times = (np.arange(frames.shape[0]) * hop + nfft / 2.0) / fs
    return spectrum, freqs, times


def stft_power(
    x: np.ndarray,
    fs: float,
    nfft: int = 256,
    hop: int = 8,
    *,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plain spectrogram power ``|STFT|^2`` with shape ``(freq, time)``."""
    spectrum, freqs, times = _stft_complex(x, fs, nfft, hop, window=window)
    return np.abs(spectrum) ** 2, freqs, times


def ssq_power(
    x: np.ndarray,
    fs: float,
    nfft: int = 256,
    hop: int = 8,
    *,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synchrosqueezed STFT power.

    The instantaneous frequency of each coefficient is estimated from the phase
    difference between adjacent frames after removing the carrier of its own bin:

        delta = angle( S[m+1] * conj(S[m]) * exp(-j*2*pi*f_k*hop/fs) )
        omega = f_k + delta * fs / (2*pi*hop)

    Energy is then accumulated into the bin nearest to ``omega``.  The residual
    ``delta`` stays below ``pi`` as long as ``|f0 - f_k| < fs/(2*hop)`` (0.625 Hz for
    the default 10 Hz / hop 8), which holds inside the target band.
    """
    spectrum, freqs, times = _stft_complex(x, fs, nfft, hop, window=window)
    n_freq, n_time = spectrum.shape
    if n_time < 2:
        return np.abs(spectrum) ** 2, freqs, times

    power_in = np.abs(spectrum) ** 2
    phase_step = 2.0 * np.pi * freqs[:, None] * (hop / fs)
    ratio = spectrum[:, 1:] * np.conj(spectrum[:, :-1])
    residual = np.angle(ratio * np.exp(-1j * phase_step))
    omega = freqs[:, None] + residual * fs / (2.0 * np.pi * hop)

    df = float(freqs[1] - freqs[0]) if n_freq > 1 else float(fs)
    target = np.clip(np.rint(omega / df).astype(int), 0, n_freq - 1)
    threshold = _EPS + 1e-6 * float(power_in.max(initial=0.0))
    usable = power_in[:, 1:] > threshold

    squeezed = np.zeros((n_freq, n_time - 1), dtype=float)
    for frame in range(n_time - 1):
        mask = usable[:, frame]
        if not np.any(mask):
            continue
        np.add.at(squeezed[:, frame], target[mask, frame], power_in[mask, frame + 1])

    # Preserve total energy where possible; squeezing should not change the scale of
    # the image (the CNN normalises by the record sigma anyway).
    return squeezed, freqs, times[1:]


def _resize(power: np.ndarray, size: int) -> np.ndarray:
    height, width = power.shape
    if height == size and width == size:
        return power
    resized = _zoom(
        power,
        (size / max(height, 1), size / max(width, 1)),
        order=1,
        mode="nearest",
        prefilter=False,
    )
    out = np.zeros((size, size), dtype=float)
    h = min(size, resized.shape[0])
    w = min(size, resized.shape[1])
    out[:h, :w] = resized[:h, :w]
    return out


def compute_tf(
    x: np.ndarray,
    fs: float,
    meta: Any,
    *,
    scale: float | None = None,
) -> TFResult:
    """Full time-frequency preprocessing for one window.

    Parameters
    ----------
    x
        Time-domain window in nT (already band-passed if the caller wants that).
    fs
        Sample rate.
    meta
        A ``MlTfConfig`` or a mapping with the same keys.  Checkpoints store the
        mapping that was used during training.
    scale
        Amplitude scale in nT used to normalise the power.  Pass the *record* robust
        sigma to keep absolute SNR information; omit it to use the window standard
        deviation (``norm='window_std'``) or no normalisation (``norm='none'``).
    """
    data = np.asarray(x, dtype=float)
    nfft = int(_option(meta, "nfft", 256))
    hop = int(_option(meta, "hop", 8))
    fmin = float(_option(meta, "fmin_hz", 0.02))
    fmax = float(_option(meta, "fmax_hz", 1.0))
    size = int(_option(meta, "image_size", 128))
    method = str(_option(meta, "tf_method", "sst"))
    norm = str(_option(meta, "norm", "record_sigma"))

    if scale is None:
        if norm == "window_std":
            scale = float(np.std(data))
        elif norm == "record_sigma":
            scale = robust_sigma(data)
        else:
            scale = 1.0
    elif norm != "record_sigma":
        # The caller supplied a record sigma, but the checkpoint says to normalise by
        # the window or not at all.  Honour the checkpoint, not the caller.
        scale = None
        if norm == "window_std":
            scale = float(np.std(data))
        else:
            scale = 1.0
    scale = float(scale) if np.isfinite(scale) and scale > _EPS else 1.0

    if method == "stft":
        power, freqs, times = stft_power(data, fs, nfft, hop)
    else:
        power, freqs, times = ssq_power(data, fs, nfft, hop)

    keep = (freqs >= fmin) & (freqs <= fmax)
    if np.count_nonzero(keep) < 2:
        keep = np.ones_like(freqs, dtype=bool)
    cropped = power[keep][:, : max(1, power.shape[1])]
    resized = _resize(cropped, size)
    image = np.log1p(np.maximum(resized, 0.0) / (scale * scale)).astype(np.float32)

    freq_out = np.linspace(fmin, fmax, size) if keep.sum() > 1 else np.zeros(size)
    if times.size:
        time_out = np.linspace(float(times[0]), float(times[-1]), size)
    else:
        time_out = np.zeros(size)
    return TFResult(image=image, power=resized, freqs_hz=freq_out, times_s=time_out)


def prepare_record(
    x: np.ndarray,
    fs: float,
    meta: Any,
) -> tuple[np.ndarray, float]:
    """Band-pass a full record and return ``(filtered, robust_sigma)``."""
    data = np.asarray(x, dtype=float)
    if bool(_option(meta, "bandpass_enabled", True)):
        low, high = _option(meta, "bandpass_hz", [0.02, 0.6])
        data = bandpass(data, fs, float(low), float(high))
    return data, robust_sigma(data)
