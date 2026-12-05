"""Time-frequency (SSQ-STFT) + attention ResNet magnetic-anomaly detector."""

from .labels import LABEL_DEFINITION, hot_value_curve, target_energy_pdf
from .tf import compute_tf, prepare_record, ssq_power, stft_power

__all__ = [
    "LABEL_DEFINITION",
    "hot_value_curve",
    "target_energy_pdf",
    "compute_tf",
    "prepare_record",
    "ssq_power",
    "stft_power",
]
