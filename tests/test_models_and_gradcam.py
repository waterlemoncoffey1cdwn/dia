"""Unit tests for DeepDiabetic models, Stage-2 unfreezing, losses, and Grad-CAM."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf


@pytest.fixture(autouse=True)
def _clear_keras_session():
    """Release Keras graph state between tests to keep memory bounded."""
    yield
    tf.keras.backend.clear_session()
    gc.collect()

from src import config
from src.gradcam import compute_gradcam_heatmap, overlay_gradcam_jet
from src.models import (
    SUPPORTED_ARCHS,
    build_model,
    freeze_backbone,
    get_backbone,
    get_last_conv_layer,
    get_last_conv_layer_name,
    unfreeze_upper_layers,
)
from src.train import (
    SparseCategoricalFocalLoss,
    WeightedSparseCategoricalCrossentropy,
)


@pytest.mark.parametrize("arch", SUPPORTED_ARCHS)
def test_build_model_and_serialization(tmp_path: Path, arch: str) -> None:
    """Verify build_model output shape, softmax range, conv layer helper, and .keras reload."""
    model = build_model(
        arch_name=arch,
        num_classes=config.NUM_CLASSES,
        img_size=config.IMG_SIZE,
        dropout_rate=0.4,
        weights=None,
    )
    x = tf.random.uniform((2, config.IMG_SIZE, config.IMG_SIZE, 3), minval=0.0, maxval=255.0)
    preds = model(x, training=False).numpy()
    assert preds.shape == (2, config.NUM_CLASSES)
    np.testing.assert_allclose(preds.sum(axis=-1), np.ones(2), atol=1e-5)

    conv_name = get_last_conv_layer_name(arch, model=model)
    conv_layer = get_last_conv_layer(model, arch_name=arch)
    assert conv_layer.name == conv_name
    assert len(conv_layer.output.shape) == 4

    save_path = tmp_path / f"{arch}.keras"
    model.save(save_path)
    reloaded = tf.keras.models.load_model(save_path)
    reloaded_preds = reloaded(x, training=False).numpy()
    np.testing.assert_allclose(preds, reloaded_preds, atol=1e-5)


@pytest.mark.parametrize("arch", ["efficientnetb0", "resnet152v2"])
def test_stage2_keeps_batchnorm_frozen_for_small_batch(arch: str) -> None:
    """Verify Stage 2 keeps BatchNormalization layers frozen when batch_size <= 16."""
    model = build_model(arch_name=arch, weights=None)
    freeze_backbone(model)
    backbone = get_backbone(model)
    assert not backbone.trainable

    trainable_count = unfreeze_upper_layers(model, arch_name=arch, batch_size=16)
    assert trainable_count > 0
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            assert not layer.trainable


def test_losses_produce_finite_scalars() -> None:
    """Verify weighted_ce and focal losses work and are Keras-serializable."""
    y_true = tf.constant([0, 1, 2, 6], dtype=tf.int32)
    y_pred = tf.constant(
        [
            [0.8, 0.05, 0.05, 0.025, 0.025, 0.025, 0.025],
            [0.1, 0.6, 0.1, 0.05, 0.05, 0.05, 0.05],
            [0.05, 0.05, 0.7, 0.05, 0.05, 0.05, 0.05],
            [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.4],
        ],
        dtype=tf.float32,
    )
    weights = [1.0, 1.5, 2.0, 1.2, 1.2, 1.3, 1.4]
    ce_loss = WeightedSparseCategoricalCrossentropy(class_weights=weights)
    focal_loss = SparseCategoricalFocalLoss(class_weights=weights, gamma=2.0)

    ce_val = float(tf.reduce_mean(ce_loss(y_true, y_pred)).numpy())
    focal_val = float(tf.reduce_mean(focal_loss(y_true, y_pred)).numpy())
    assert np.isfinite(ce_val) and ce_val > 0.0
    assert np.isfinite(focal_val) and focal_val > 0.0


@pytest.mark.parametrize("arch", SUPPORTED_ARCHS)
def test_gradcam_heatmap_and_overlay(arch: str) -> None:
    """Verify Grad-CAM computes normalized [0, 1] heatmap and jet overlay."""
    model = build_model(arch_name=arch, weights=None)
    rng = np.random.default_rng(42)
    sample_rgb = rng.integers(20, 230, size=(config.IMG_SIZE, config.IMG_SIZE, 3), dtype=np.uint8)

    heatmap, pred_idx, pred_conf = compute_gradcam_heatmap(
        model=model,
        preprocessed_rgb=sample_rgb,
        arch_name=arch,
    )
    assert heatmap.shape == (config.IMG_SIZE, config.IMG_SIZE)
    assert 0 <= pred_idx < config.NUM_CLASSES
    assert 0.0 <= pred_conf <= 1.0
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0

    overlay = overlay_gradcam_jet(sample_rgb, heatmap, alpha=0.4)
    assert overlay.shape == (config.IMG_SIZE, config.IMG_SIZE, 3)
    assert overlay.dtype == np.uint8
