"""Model architecture smoke tests (run on the training machine)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from srdp_mag.detect.ml_tf.model import build_model, count_parameters  # noqa: E402


def test_cbam_model_forward_and_parameter_budget():
    model = build_model("resnet18_cbam", in_channels=1, pretrained=False)
    model.eval()
    x = torch.zeros(2, 1, 64, 64)
    with torch.no_grad():
        logits, offset = model(x)
    assert logits.shape == (2,)
    assert offset.shape == (2,)
    assert count_parameters(model) > 10_000_000


def test_plain_resnet_has_fewer_parameters_than_cbam():
    plain = build_model("resnet18", in_channels=1, pretrained=False)
    cbam = build_model("resnet18_cbam", in_channels=1, pretrained=False)
    assert count_parameters(cbam) > count_parameters(plain)
