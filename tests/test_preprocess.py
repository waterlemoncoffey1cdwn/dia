"""Tests and smoke checks for the retinal preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from src import config
from src.preprocess import (
    build_tf_dataset,
    crop_retinal_fov,
    generate_comparison_grid,
    preprocess_array,
)


def _make_synthetic_fundus(path: Path, seed: int, width: int = 320, height: int = 280) -> None:
    """Create a synthetic fundus-like circular image surrounded by black borders."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    yy, xx = np.ogrid[:height, :width]
    cy, cx = height // 2, width // 2
    radius = min(height, width) // 3
    circle_mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2

    # Warm fundus interior (red-orange tint + green vessel-like variations)
    canvas[circle_mask, 0] = rng.integers(150, 220, size=int(circle_mask.sum()), dtype=np.uint8)
    canvas[circle_mask, 1] = rng.integers(70, 140, size=int(circle_mask.sum()), dtype=np.uint8)
    canvas[circle_mask, 2] = rng.integers(30, 80, size=int(circle_mask.sum()), dtype=np.uint8)

    # Dark border noise <= 5 (below FOV threshold 10)
    border_mask = ~circle_mask
    canvas[border_mask] = rng.integers(0, 6, size=(int(border_mask.sum()), 3), dtype=np.uint8)

    img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Bright optic disc + darker macula/lesion spots
    draw.ellipse([cx - 20, cy - 15, cx, cy + 10], fill=(245, 210, 140))
    draw.line([(cx - 40, cy - 20), (cx + 50, cy + 30)], fill=(120, 40, 20), width=3)
    img.save(path)


def test_no_division_by_255_in_preprocess_source() -> None:
    """Ensure pixel values are never divided by 255.0 in src/preprocess.py."""
    source = (config.SRC_DIR / "preprocess.py").read_text(encoding="utf-8")
    assert "/ 255" not in source
    assert "/255" not in source


def test_fov_crop_removes_black_border(tmp_path: Path) -> None:
    """Verify threshold=10 FOV cropping removes dark margins around the fundus."""
    img_path = tmp_path / "fundus.png"
    _make_synthetic_fundus(img_path, seed=7, width=320, height=280)
    rgb = np.asarray(Image.open(img_path).convert("RGB"))
    cropped = crop_retinal_fov(rgb, threshold=config.FOV_THRESHOLD)
    assert cropped.shape[0] < rgb.shape[0]
    assert cropped.shape[1] < rgb.shape[1]


@pytest.mark.parametrize("mode", ["raw_crop", "ben_graham_clahe"])
def test_preprocess_array_modes_and_range(tmp_path: Path, mode: str) -> None:
    """Verify both ablation modes output (IMG_SIZE, IMG_SIZE, 3) RGB in [0, 255]."""
    img_path = tmp_path / "fundus_mode.png"
    _make_synthetic_fundus(img_path, seed=11)
    rgb = np.asarray(Image.open(img_path).convert("RGB"))
    out = preprocess_array(rgb, mode=mode, img_size=config.IMG_SIZE)
    assert out.shape == (config.IMG_SIZE, config.IMG_SIZE, 3)
    assert out.dtype == np.uint8
    assert int(out.min()) >= 0
    assert int(out.max()) <= 255


def test_build_tf_dataset_and_comparison_grid(tmp_path: Path) -> None:
    """Verify TensorFlow dataset shapes, [0, 255] value range, val determinism, and grid output."""
    rows = []
    img_paths = []
    for i in range(6):
        p = tmp_path / f"sample_{i}.png"
        _make_synthetic_fundus(p, seed=100 + i)
        img_paths.append(p)
        rows.append(
            {
                "image_id": f"dd_{i:06d}",
                "original_image_id": f"sample_{i}",
                "image_path": str(p),
                "label": config.CLASS_NAMES[i % len(config.CLASS_NAMES)],
                "source_dataset": "synthetic",
                "patient_id": f"p_{i}",
                "eye": "left",
                "split": "train",
            }
        )
    csv_path = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    # Validation/test mode: deterministic, untouched by augmentations
    val_ds_1 = build_tf_dataset(csv_path, training=False, batch_size=4, project_root=tmp_path)
    val_ds_2 = build_tf_dataset(csv_path, training=False, batch_size=4, project_root=tmp_path)
    batch_1, labels_1 = next(iter(val_ds_1))
    batch_2, _ = next(iter(val_ds_2))

    assert batch_1.shape == (4, config.IMG_SIZE, config.IMG_SIZE, 3)
    assert labels_1.shape == (4,)
    assert float(batch_1.numpy().min()) >= 0.0
    assert float(batch_1.numpy().max()) <= 255.0
    # Confirm values are in [0, 255] scale, not normalized to [0, 1]
    assert float(batch_1.numpy().max()) > 1.0
    np.testing.assert_allclose(batch_1.numpy(), batch_2.numpy(), atol=1e-5)

    # Training mode: augmentations applied, shape and [0, 255] bounds preserved
    train_ds = build_tf_dataset(csv_path, training=True, batch_size=4, project_root=tmp_path)
    train_batch, train_labels = next(iter(train_ds))
    assert train_batch.shape == (4, config.IMG_SIZE, config.IMG_SIZE, 3)
    assert train_labels.shape == (4,)
    assert float(train_batch.numpy().min()) >= 0.0
    assert float(train_batch.numpy().max()) <= 255.0
    assert float(train_batch.numpy().max()) > 1.0

    # Comparison grid output
    grid_path = tmp_path / "comparison.png"
    saved = generate_comparison_grid(
        image_paths=img_paths[:3],
        labels=[r["label"] for r in rows[:3]],
        output_path=grid_path,
    )
    assert saved.exists() and saved.stat().st_size > 0
