"""Configuration schema.

One pydantic model per physical component.  The JSON Schema of :class:`SceneConfig`
drives the web UI parameter panel, so adding a field here automatically exposes it
in the browser - no front-end change required.

Every numeric field carries its unit and (where it matters) the empirical basis of
its default value, because a simulation is only as trustworthy as its parameters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "GeomagConfig",
    "TrajectoryConfig",
    "TargetConfig",
    "AircraftConfig",
    "WaveConfig",
    "DiurnalConfig",
    "SensorConfig",
    "DenoiseConfig",
    "ObfConfig",
    "MlTfConfig",
    "DetectionConfig",
    "SnrConfig",
    "SceneConfig",
    "load_config",
    "scene_json_schema",
]

_STRICT = ConfigDict(extra="forbid", validate_assignment=True)


def P(default, desc: str, unit: str = "", lo=None, hi=None, **extra) -> Any:
    """Shorthand for a documented field."""
    kw: dict[str, Any] = {"description": desc}
    if unit:
        kw["json_schema_extra"] = {"unit": unit, **extra}
    elif extra:
        kw["json_schema_extra"] = extra
    if lo is not None:
        kw["ge"] = lo
    if hi is not None:
        kw["le"] = hi
    return Field(default, **kw)


class GeomagConfig(BaseModel):
    """Regional geomagnetic field.  Assumed uniform over the survey area (v1)."""

    model_config = _STRICT

    total_field_nt: float = P(
        50_000.0, "Total field intensity F", "nT", 30_000, 70_000,
        physical_basis="mid-latitude ocean, IGRF-14 range 25k-65k nT",
    )
    inclination_deg: float = P(
        55.0, "Inclination I, positive downwards", "deg", -90, 90,
        physical_basis="East China Sea / Qingdao area is 45-60 deg",
    )
    declination_deg: float = P(
        -6.0, "Declination D, positive eastwards", "deg", -180, 180,
        physical_basis="Qingdao 2026 declination is about -6 deg",
    )
    latitude_deg: float = P(36.0, "Survey latitude (reserved for IGRF)", "deg", -90, 90)
    longitude_deg: float = P(120.5, "Survey longitude (reserved for IGRF)", "deg", -180, 180)


class CalibrationConfig(BaseModel):
    """Manoeuvre leg flown before the survey line to excite the TL coefficients."""

    model_config = _STRICT

    enabled: bool = P(
        True, "Fly a calibration manoeuvre leg before the measurement leg",
        physical_basis="TL coefficients are not identifiable in straight level flight",
    )
    duration_s: float = P(
        120.0, "Calibration leg duration", "s", 20, 600,
        physical_basis="FOM flight: 3 manoeuvre groups of about 20-40 s each",
    )
    pitch_amplitude_deg: float = P(6.0, "Pitch manoeuvre amplitude", "deg", 0.5, 20)
    roll_amplitude_deg: float = P(12.0, "Roll manoeuvre amplitude", "deg", 0.5, 30)
    yaw_amplitude_deg: float = P(10.0, "Yaw manoeuvre amplitude", "deg", 0.5, 20)
    manoeuvre_period_s: float = P(20.0, "Manoeuvre period", "s", 5, 120)


class TrajectoryConfig(BaseModel):
    """Constant-altitude straight survey leg, optionally preceded by a calibration leg."""

    model_config = _STRICT

    altitude_m: float = P(150.0, "Flight altitude above mean sea level", "m", 20, 3000)
    speed_m_s: float = P(
        80.0, "True airspeed", "m/s", 20, 200,
        physical_basis="light aircraft / UAV survey speed 60-100 m/s",
    )
    heading_deg: float = P(45.0, "Survey leg heading, clockwise from North", "deg", 0, 360)
    cpa_m: float = P(
        200.0, "Horizontal miss distance between track and target", "m", 0, 3000,
        physical_basis="survey lines are planned for 50-500 m horizontal offset",
    )
    measurement_half_length_m: float = P(
        3000.0, "Half length of the survey leg", "m", 100, 50_000,
        physical_basis="a survey line is several km long; the leg must be long enough "
        "to contain several independent OBF windows",
    )
    sample_rate_hz: float = P(
        10.0, "Magnetometer output sample rate", "Hz", 1, 200,
        physical_basis="airborne scalar magnetometers run 1-20 Hz",
    )
    turbulence_deg: float = P(
        1.0,
        "RMS attitude disturbance on the survey leg (light turbulence)",
        "deg", 0.0, 10.0,
        physical_basis="a light aircraft in the boundary layer holds attitude to about "
        "0.5-2 deg; without this the TL interference is constant on a level leg and a "
        "linear detrend removes almost all of it",
    )
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)


class TargetConfig(BaseModel):
    """Ferrous target on the seabed.

    The magnetic moment is *derived*, not typed in: an induced part from the
    ellipsoid demagnetisation tensor plus a remanent part controlled by the
    Koenigsberger ratio Q.  This is why the same box can give 10^4 or 10^6 A.m^2
    depending on the steel history.
    """

    model_config = _STRICT

    shape: Literal["auto", "dipole", "ellipsoid", "array", "legacy"] = P(
        "auto",
        "Field model: auto picks by stand-off ratio R = z/L "
        "(R>2.5 dipole, 1<R<2.5 ellipsoid, R<1 array); legacy reproduces the old "
        "0.3/0.2/0.5 weighted mix",
    )
    length_m: float = P(20.0, "Length (long axis)", "m", 1, 500)
    width_m: float = P(10.0, "Width", "m", 1, 200)
    height_m: float = P(10.0, "Height", "m", 1, 200)
    depth_m: float = P(
        60.0, "Target depth below mean sea level", "m", 0, 2000,
        physical_basis="shelf targets 20-150 m; deep-water 500-2000 m",
    )
    susceptibility: float = P(
        300.0, "Magnetic susceptibility of the steel", "-", 1, 5000,
        physical_basis="structural steel 100-1000; demagnetisation suppresses the effective value",
    )
    steel_fraction: float = P(
        0.1,
        "Effective magnetic volume / bounding volume (1.0 = solid block)",
        "-", 0.001, 1.0,
        physical_basis="a 20 m hollow structure is mostly air: 1000-1500 t of steel ~ 130-190 m3",
    )
    remanence_q: float = P(
        0.1, "Koenigsberger ratio Q = M_remanence / (chi * H0)", "-", 0, 20,
        physical_basis="fabrication dependent, Q ~ 0.1-10; unknown in practice",
    )
    remanence_direction: Literal["random", "induced", "long_axis"] = P(
        "random",
        "Direction of the remanent moment: random (seeded), along the induced moment, "
        "or along the long axis",
    )
    long_axis_bearing_deg: float = P(
        0.0, "Bearing of the long axis, clockwise from North", "deg", 0, 360
    )
    long_axis_dip_deg: float = P(0.0, "Tilt of the long axis below horizontal", "deg", -90, 90)
    n_array: int = P(5, "Number of dipoles in the array model", "", 1, 51)
    moment_override_am2: float | None = P(
        None,
        "If set, bypass the physics and use this total moment directly (research knob)",
        "A.m^2",
        0,
        1e9,
    )


class AircraftConfig(BaseModel):
    """Tolles-Lawson aircraft interference.

    Canonical generative form (vector TL)::

        b_ac = a + M_i @ B_body + M_e @ dB_body/dt

    which projects onto the field direction to give the familiar scalar 16-term
    (3 permanent + 5 induced + 8 eddy) or, unconstrained, 18-term model.
    """

    model_config = _STRICT

    preset: Literal["realistic", "legacy", "zero", "custom"] = P(
        "realistic", "Coefficient preset; custom uses the fields below"
    )
    permanent_nt: list[float] = P(
        [150.0, 80.0, 120.0], "Permanent (constant) term in body axes", "nT"
    )
    induced: list[list[float]] = P(
        [[0.05, 0.02, 0.01], [0.02, 0.04, 0.01], [0.01, 0.02, 0.03]],
        "Induced-field coupling matrix M_i (dimensionless)", "-",
        physical_basis="of order chi_airframe/3, gives 1-3 uT for a 50 uT field",
    )
    eddy: list[list[float]] = P(
        [[0.002, 0.001, 0.0005], [0.001, 0.0015, 0.0008], [0.0005, 0.0008, 0.001]],
        "Eddy-current coupling matrix M_e (seconds)", "s",
        physical_basis="eddy term is 10-100x smaller than the induced term",
    )
    eddy_lag_s: float = P(
        1.0,
        "Time constant of the causal low-pass applied before the eddy derivative",
        "s", 0.0, 10.0,
        physical_basis="MagNav.jl uses a 0.1-0.9 Hz band-pass; tau ~ 1.6 s at 0.1 Hz",
    )

    @field_validator("permanent_nt")
    @classmethod
    def _three(cls, v: list[float]) -> list[float]:
        if len(v) != 3:
            raise ValueError("permanent_nt must have 3 entries")
        return v

    @field_validator("induced", "eddy")
    @classmethod
    def _matrix(cls, v: list[list[float]]) -> list[list[float]]:
        if len(v) != 3 or any(len(row) != 3 for row in v):
            raise ValueError("matrix must be 3x3")
        return v


class WaveConfig(BaseModel):
    """Ocean-wave induced magnetic field (Weaver / Longuet-Higgins).

    Evaluated as a sum of spectral components **along the trajectory**, so the
    Doppler shift of a moving platform appears naturally.
    """

    model_config = _STRICT

    enabled: bool = P(True, "Include wave-induced magnetic noise")
    wind_speed_m_s: float = P(
        10.0, "Wind speed at 10 m (sets the Pierson-Moskowitz spectrum)", "m/s", 0.5, 40
    )
    direction_deg: float = P(
        90.0, "Dominant wave propagation bearing, clockwise from North", "deg", 0, 360
    )
    spectrum: Literal["pierson_moskowitz", "jonswap"] = P(
        "pierson_moskowitz", "Wave frequency spectrum"
    )
    swell_amplitude_m: float = P(
        0.3,
        "Amplitude of an extra long-period swell component (not in the P-M wind sea)",
        "m", 0, 5,
        physical_basis="long swell is the only wave noise that survives to 150 m altitude",
    )
    swell_period_s: float = P(
        16.0, "Period of the swell component", "s", 5, 30,
        physical_basis="measured surface spectra peak at 13 s (Lilley 2004)",
    )
    conductivity_s_m: float = P(
        4.0, "Seawater conductivity", "S/m", 1, 6,
        physical_basis="3.5-4.6 S/m for 10-20 C seawater",
    )
    f_min_hz: float = P(0.01, "Lowest spectral frequency", "Hz", 1e-3, 1)
    f_max_hz: float = P(0.5, "Highest spectral frequency", "Hz", 1e-2, 5)
    n_omega: int = P(160, "Number of frequency bins", "", 8, 2000)
    n_theta: int = P(24, "Number of direction bins", "", 1, 180)
    scale: float = P(
        1.0,
        "Research multiplier on the wave field (1.0 = physically consistent)",
        "-", 0, 1000,
    )


class DiurnalConfig(BaseModel):
    """Geomagnetic daily variation, modelled as a sum of Gaussians.

    Follows the fitted-Gaussian approach of 郭云飞 et al. (地磁日变规律分析及改正).
    """

    model_config = _STRICT

    enabled: bool = P(True, "Include geomagnetic daily variation")
    amplitude_nt: float = P(
        20.0, "Amplitude of the main daytime bump", "nT", 0, 200,
        physical_basis="quiet-day Sq amplitude 10-50 nT at mid latitudes",
    )
    peak_time_h: float = P(10.5, "Local time of the main peak", "h", 0, 24)
    width_h: float = P(2.6, "Gaussian half-width of the main peak", "h", 0.2, 12)
    secondary_amplitude_nt: float = P(
        -8.0, "Amplitude of the afternoon trough (negative = dip)", "nT", -200, 200
    )
    secondary_peak_time_h: float = P(15.0, "Local time of the afternoon trough", "h", 0, 24)
    secondary_width_h: float = P(3.0, "Gaussian half-width of the trough", "h", 0.2, 12)
    trend_nt_per_h: float = P(0.0, "Linear drift", "nT/h", -20, 20)
    station_noise_nt: float = P(
        0.2, "Noise of the reference station record", "nT", 0, 5
    )
    start_local_time_h: float = P(9.0, "Local time at the start of the flight", "h", 0, 24)


class SensorConfig(BaseModel):
    """Tri-axial fluxgate model: noise, bandwidth, quantisation, misalignment."""

    model_config = _STRICT

    noise_std_nt: float = P(
        0.05, "Per-sample white noise standard deviation", "nT", 0, 10,
        physical_basis="airborne fluxgate 0.01-0.1 nT/sqrt(Hz); scalar sensors are better",
    )
    bandwidth_hz: float = P(
        5.0, "Anti-alias / sensor low-pass corner (>= Nyquist disables it)", "Hz", 0.01, 100,
        physical_basis="a real fluxgate passes the 0.05-0.5 Hz TL band untouched; the "
        "10 Hz sampling rate is the real limit, so the default is at Nyquist",
    )
    quantisation_nt: float = P(0.0, "ADC quantisation step (0 disables)", "nT", 0, 10)
    misalignment_deg: list[float] = P(
        [0.0, 0.0, 0.0], "Sensor-to-body mounting misalignment", "deg"
    )
    bias_nt: list[float] = P([0.0, 0.0, 0.0], "Constant sensor bias", "nT")
    scale_error: list[float] = P(
        [1.0, 1.0, 1.0], "Per-axis scale factors", "-"
    )

    @field_validator("misalignment_deg", "bias_nt", "scale_error")
    @classmethod
    def _three(cls, v: list[float]) -> list[float]:
        if len(v) != 3:
            raise ValueError("expected 3 entries")
        return v


class DenoiseConfig(BaseModel):
    """Model-based noise removal, in the order the modules are applied."""

    model_config = _STRICT

    order: list[str] = P(
        ["diurnal", "tl", "wave"], "Processing order of the denoising stages"
    )
    tl_enabled: bool = P(True, "Tolles-Lawson compensation")
    tl_lambda: float = P(
        1e-6, "Ridge regularisation strength", "-", 0, 1e3,
        physical_basis="TL design matrix is ill-conditioned; ridge stabilises it",
    )
    tl_terms: Literal[16, 18] = P(
        18,
        "18 = vector compensation on all three components (needs a triaxial sensor, "
        "exact for the generative model); 16 = classical scalar Leliak model on |B| "
        "(3 permanent + 5 induced + 8 eddy), which leaves a second-order residual of "
        "order |interference|^2 / (2|B|)",
    )
    tl_fit_source: Literal["auto", "calibration", "all"] = P(
        "auto", "Which part of the record is used to fit the coefficients"
    )
    diurnal_enabled: bool = P(True, "Geomagnetic daily variation correction")
    diurnal_model: Literal["gaussian", "spline", "none"] = P(
        "gaussian", "How the station record is modelled"
    )
    wave_enabled: bool = P(True, "Adaptive wave-noise suppression")
    wave_reference: Literal["surface", "clairvoyant"] = P(
        "surface",
        "Reference signal for the LMS: 'surface' is the wave height at the aircraft "
        "footprint (physically available), 'clairvoyant' is the true wave field "
        "(upper bound that no real system reaches)",
    )
    wave_lms_mu: float = P(
        0.01, "NLMS step size", "-", 1e-6, 1.0
    )
    wave_lms_taps: int = P(
        32, "Number of adaptive filter taps", "", 2, 512
    )

    @field_validator("order")
    @classmethod
    def _order(cls, v: list[str]) -> list[str]:
        allowed = {"diurnal", "tl", "wave"}
        if sorted(v) != sorted(allowed):
            raise ValueError(f"order must be a permutation of {sorted(allowed)}")
        return v


class ObfConfig(BaseModel):
    """Orthonormal basis function matched filter."""

    model_config = _STRICT

    window_sigma: float = P(
        4.0, "Half window length in units of tau = R_cpa / v", "-", 1, 20
    )
    tau_bank: list[float] = P(
        [0.4, 0.55, 0.75, 1.0, 1.35, 1.8, 2.4],
        "Scale bank multipliers applied to the nominal tau",
    )
    tau_source: Literal["auto", "known"] = P(
        "auto", "auto runs the scale bank; known uses the true tau (clairvoyant bound)"
    )
    pfa: float = P(1e-3, "Design false-alarm probability per test", "-", 1e-9, 0.5)
    use_cfar: bool = P(
        True, "Calibrate the threshold for the scale bank by Monte Carlo / cell averaging"
    )
    min_separation_s: float = P(
        5.0, "Minimum time between reported detections", "s", 0, 600
    )

    @field_validator("tau_bank")
    @classmethod
    def _bank(cls, v: list[float]) -> list[float]:
        if not v or any(x <= 0 for x in v):
            raise ValueError("tau_bank must be positive")
        return sorted(v)


class MlTfConfig(BaseModel):
    """Time-frequency CNN detector (synchrosqueezed STFT + attention ResNet).

    The checkpoint produced by ``scripts/train_ml_tf.py`` is authoritative for the
    preprocessing that was used during training (window, nfft, hop, band, image size,
    normalisation).  The fields here are the fallback used by the dataset builder and
    for inference without a checkpoint, and they are what the web panel edits.
    """

    model_config = _STRICT

    model_path: str = P(
        "artifacts/ml_tf/resnet18_cbam.pt", "Path to the trained time-frequency model"
    )
    window: int = P(
        512, "Time-domain window length fed to the time-frequency transform", "", 64, 16384
    )
    nfft: int = P(256, "STFT FFT length", "", 32, 4096)
    hop: int = P(8, "STFT hop length in samples", "", 1, 512)
    fmin_hz: float = P(0.02, "Lowest frequency kept in the image", "Hz", 0, 5)
    fmax_hz: float = P(1.0, "Highest frequency kept in the image", "Hz", 0.01, 10)
    image_size: int = P(128, "Square image side after resampling", "", 32, 512)
    tf_method: Literal["sst", "stft"] = P(
        "sst",
        "sst = synchrosqueezed STFT (sharper ridges); stft = plain spectrogram",
    )
    norm: Literal["record_sigma", "window_std", "none"] = P(
        "record_sigma",
        "record_sigma preserves absolute SNR; window_std removes amplitude information",
    )
    bandpass_enabled: bool = P(
        True, "Band-pass the record before the time-frequency transform"
    )
    bandpass_hz: list[float] = P(
        [0.02, 0.6],
        "Band-pass corners; the target energy lives between roughly 0.03 and 0.5 Hz",
        "Hz",
    )
    step_fraction: float = P(
        0.25, "Sliding-window step as a fraction of tau", "-", 0.05, 2.0
    )
    threshold: float = P(0.5, "Decision threshold on the sigmoid output", "-", 0, 1)
    threshold_mode: Literal["fixed", "null_calibrated"] = P(
        "fixed",
        "fixed uses the value above; null_calibrated uses the threshold stored in the "
        "checkpoint (computed on target-free scenes at the requested false-alarm rate)",
    )
    min_separation_s: float = P(
        5.0, "Minimum time between reported detections", "s", 0, 600
    )
    batch: int = P(64, "Inference batch size", "", 1, 1024)
    device: str = P("auto", "Torch device: auto, cpu, cuda or cuda:0")

    @field_validator("bandpass_hz")
    @classmethod
    def _band(cls, v: list[float]) -> list[float]:
        if len(v) != 2 or v[0] < 0 or v[1] <= v[0]:
            raise ValueError("bandpass_hz must be [low, high] with 0 <= low < high")
        return v

    @model_validator(mode="after")
    def _ranges(self) -> "MlTfConfig":
        if self.fmax_hz <= self.fmin_hz:
            raise ValueError("fmax_hz must be greater than fmin_hz")
        if self.hop < 1:
            raise ValueError("hop must be positive")
        return self


class DetectionConfig(BaseModel):
    """Which detector to run and how."""

    model_config = _STRICT

    method: Literal["obf", "vector_obf", "energy", "ml", "ml_tf"] = P(
        "obf", "Detection algorithm"
    )
    channel: Literal["scalar", "vector"] = P(
        "scalar", "scalar uses the total-field anomaly dT, vector uses 3 components"
    )
    obf: ObfConfig = Field(default_factory=ObfConfig)
    ml_model_path: str = P("artifacts/cnn_mad.pt", "Path to the trained CNN weights")
    ml_window: int = P(512, "Input window length in samples", "", 64, 8192)
    ml_threshold: float = P(0.5, "Decision threshold on the sigmoid output", "-", 0, 1)
    ml_tf: MlTfConfig = Field(default_factory=MlTfConfig)


class SnrConfig(BaseModel):
    """How the requested signal-to-noise ratio is realised."""

    model_config = _STRICT

    mode: Literal["target_scale", "noise_scale", "none"] = P(
        "none",
        "target_scale rescales the target moment to hit the requested SNR; "
        "noise_scale rescales the sensor noise; none keeps physical values",
    )
    target_raw_db: float = P(
        -20.0, "Requested raw SNR of the window (only used when mode != none)", "dB", -80, 40
    )


class SceneConfig(BaseModel):
    """Full description of one simulated survey."""

    model_config = _STRICT

    name: str = P("default", "Human readable scene name")
    seed: int = P(426, "Master random seed; all streams derive from it", "", 0, 2**31 - 1)
    geomag: GeomagConfig = Field(default_factory=GeomagConfig)
    trajectory: TrajectoryConfig = Field(default_factory=TrajectoryConfig)
    target: TargetConfig = Field(default_factory=TargetConfig)
    aircraft: AircraftConfig = Field(default_factory=AircraftConfig)
    wave: WaveConfig = Field(default_factory=WaveConfig)
    diurnal: DiurnalConfig = Field(default_factory=DiurnalConfig)
    sensor: SensorConfig = Field(default_factory=SensorConfig)
    denoise: DenoiseConfig = Field(default_factory=DenoiseConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    snr: SnrConfig = Field(default_factory=SnrConfig)

    @model_validator(mode="after")
    def _check(self) -> "SceneConfig":
        if self.trajectory.calibration.enabled and self.denoise.tl_enabled:
            pass
        if self.target.depth_m < 0:
            raise ValueError("depth_m must be non-negative")
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def save_yaml(self, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )


def load_config(source: str | Path | dict | SceneConfig | None = None) -> SceneConfig:
    """Build a :class:`SceneConfig` from a dict, a YAML path, or nothing."""
    if source is None:
        return SceneConfig()
    if isinstance(source, SceneConfig):
        return source
    if isinstance(source, (str, Path)):
        text = Path(source).read_text(encoding="utf-8")
        data = yaml.safe_load(text) or {}
        return SceneConfig(**data)
    if isinstance(source, dict):
        return SceneConfig(**source)
    raise TypeError(f"unsupported config source: {type(source)!r}")


def scene_json_schema() -> dict[str, Any]:
    """JSON Schema used by the web UI to build the parameter panel."""
    return SceneConfig.model_json_schema()
