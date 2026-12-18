"""Grad-CAM explainability targeting the final 4D convolutional layer."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config
from src.models import get_backbone, get_last_conv_layer_name, infer_arch_from_model
from src.preprocess import preprocess_image


def build_gradcam_components(
    model: tf.keras.Model,
    arch_name: Optional[str] = None,
) -> Tuple[tf.keras.layers.Layer, tf.keras.Model, tf.keras.layers.Layer, tf.keras.layers.Dense]:
    """Extract preprocessing layer, backbone probe model, GAP layer, and Dense head."""
    arch = arch_name if arch_name else infer_arch_from_model(model)
    preprocess_layer = model.get_layer("backbone_preprocess")
    backbone = get_backbone(model)
    last_conv_name = get_last_conv_layer_name(arch, model=model)
    conv_layer = backbone.get_layer(last_conv_name)

    backbone_probe = tf.keras.Model(
        inputs=backbone.input,
        outputs=[conv_layer.output, backbone.output],
        name=f"{arch}_gradcam_probe",
    )
    gap_layer = model.get_layer("global_avg_pool")
    dense_layer = model.get_layer("predictions")
    return preprocess_layer, backbone_probe, gap_layer, dense_layer


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    preprocessed_rgb: np.ndarray,
    class_idx: Optional[int] = None,
    arch_name: Optional[str] = None,
    components: Optional[
        Tuple[tf.keras.layers.Layer, tf.keras.Model, tf.keras.layers.Layer, tf.keras.layers.Dense]
    ] = None,
) -> Tuple[np.ndarray, int, float]:
    """Compute a normalized [0, 1] Grad-CAM heatmap using pre-softmax logits.

    Returns ``(heatmap, predicted_class_idx, predicted_confidence)``.
    """
    if components is None:
        components = build_gradcam_components(model, arch_name=arch_name)
    preprocess_layer, backbone_probe, gap_layer, dense_layer = components

    img_batch = tf.cast(np.expand_dims(preprocessed_rgb, axis=0), tf.float32)

    with tf.GradientTape() as tape:
        x = preprocess_layer(img_batch)
        conv_outputs, backbone_out = backbone_probe(x, training=False)
        tape.watch(conv_outputs)
        pooled = gap_layer(backbone_out)
        # Use pre-softmax logits directly to avoid softmax gradient attenuation
        logits = tf.matmul(pooled, dense_layer.kernel)
        if dense_layer.bias is not None:
            logits = logits + dense_layer.bias

        probs = tf.nn.softmax(logits, axis=-1)
        pred_idx = int(tf.argmax(probs[0]).numpy())
        pred_conf = float(probs[0, pred_idx].numpy())
        target_idx = pred_idx if class_idx is None else int(class_idx)
        target_logit = logits[:, target_idx]

    grads = tape.gradient(target_logit, conv_outputs)
    if grads is None:
        h, w = preprocessed_rgb.shape[:2]
        return np.zeros((h, w), dtype=np.float32), pred_idx, pred_conf

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    weighted_map = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(weighted_map, 0.0).numpy().astype(np.float32)

    max_val = float(np.max(heatmap))
    if max_val > 1e-8:
        heatmap = heatmap / max_val
    else:
        heatmap = np.zeros_like(heatmap, dtype=np.float32)

    target_h, target_w = preprocessed_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0).astype(np.float32)
    return heatmap_resized, pred_idx, pred_conf


def overlay_gradcam_jet(
    base_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """Apply a ``jet`` colormap to the heatmap and blend with ``alpha=0.4``."""
    jet_cmap = matplotlib.colormaps["jet"]
    heatmap_rgb = (jet_cmap(np.clip(heatmap, 0.0, 1.0))[..., :3] * 255.0).astype(np.float32)
    base_float = np.clip(base_rgb.astype(np.float32), 0.0, 255.0)
    blended = (1.0 - alpha) * base_float + alpha * heatmap_rgb
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def generate_gradcam_grid(
    model: tf.keras.Model,
    arch_name: str,
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    output_path: Path,
    preprocess_mode: str = config.DEFAULT_PREPROCESS_MODE,
    img_size: int = config.IMG_SIZE,
    alpha: float = 0.4,
    max_misclassified: int = 4,
    project_root: Path = config.PROJECT_ROOT,
) -> Path:
    """Generate Grad-CAM grid with 1 correct sample per class and misclassified cases."""
    components = build_gradcam_components(model, arch_name=arch_name)

    correct_indices: List[int] = []
    for cls_idx in range(config.NUM_CLASSES):
        matches = np.where((y_true == cls_idx) & (y_pred == cls_idx))[0]
        if len(matches) > 0:
            # Pick highest-confidence correct prediction for each class
            best_pos = matches[int(np.argmax(y_prob[matches, cls_idx]))]
            correct_indices.append(int(best_pos))

    misclassified_indices_all = np.where(y_true != y_pred)[0]
    misclassified_indices: List[int] = []
    if len(misclassified_indices_all) > 0:
        # Order failure cases by confidence (most confident errors first)
        confs = y_prob[misclassified_indices_all, y_pred[misclassified_indices_all]]
        ordered = misclassified_indices_all[np.argsort(-confs)]
        misclassified_indices = [int(i) for i in ordered[:max_misclassified]]

    selected: List[Tuple[str, int]] = [
        ("Correct", idx) for idx in correct_indices
    ] + [
        ("Misclassified", idx) for idx in misclassified_indices
    ]

    if not selected:
        # Fallback if test set is tiny and has no exact matches
        for idx in range(min(len(test_df), 4)):
            kind = "Correct" if y_true[idx] == y_pred[idx] else "Misclassified"
            selected.append((kind, idx))

    n_items = len(selected)
    n_cols = min(4, max(n_items, 1))
    n_rows = int(np.ceil(n_items / n_cols))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.2 * n_cols, 4.0 * n_rows),
        squeeze=False,
    )
    fig.suptitle(
        f"{arch_name.upper()} Grad-CAM (Correct per Class & Misclassified Cases)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    for slot in range(n_rows * n_cols):
        r, c = divmod(slot, n_cols)
        ax = axes[r, c]
        ax.set_xticks([])
        ax.set_yticks([])

        if slot >= n_items:
            ax.axis("off")
            continue

        kind, row_idx = selected[slot]
        raw_path = Path(str(test_df.iloc[row_idx]["image_path"]))
        abs_path = raw_path if raw_path.is_absolute() else (project_root / raw_path)

        model_input_rgb = preprocess_image(abs_path, mode=preprocess_mode, img_size=img_size)
        display_rgb = preprocess_image(abs_path, mode="raw_crop", img_size=img_size)

        true_idx = int(y_true[row_idx])
        pred_idx = int(y_pred[row_idx])
        pred_conf = float(y_prob[row_idx, pred_idx])

        heatmap, _, _ = compute_gradcam_heatmap(
            model=model,
            preprocessed_rgb=model_input_rgb,
            class_idx=pred_idx,
            arch_name=arch_name,
            components=components,
        )
        overlay = overlay_gradcam_jet(display_rgb, heatmap, alpha=alpha)

        true_name = config.IDX_TO_CLASS[true_idx]
        pred_name = config.IDX_TO_CLASS[pred_idx]
        title_color = "#1b7837" if kind == "Correct" else "#c51b7d"
        ax.imshow(overlay)
        ax.set_title(
            f"[{kind}]\nTrue: {true_name} | Pred: {pred_name} ({pred_conf:.2f})",
            fontsize=9.5,
            fontweight="bold",
            color=title_color,
        )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
