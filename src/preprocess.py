"""Deterministic retinal preprocessing and TensorFlow input pipeline.

Implements:
1. Retinal FOV cropping using black-background threshold 10.
2. Ben Graham illumination normalization (Gaussian blur sigma=10).
3. Green-channel CLAHE (clipLimit=2.0, tileGridSize=(8, 8)) with mode flag
   ('raw_crop' vs 'ben_graham_clahe') for ablation studies.
4. Bicubic resize to IMG_SIZE x IMG_SIZE, outputting RGB values in [0, 255].
5. `build_tf_dataset(csv_path, training=False, batch_size=...)` with
   training-only on-the-fly augmentations.
6. CLI mode generating `outputs/figures/preprocessing_comparison.png`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config


def load_rgb_image(image_path: Union[Path, str]) -> np.ndarray:
    """Load an image from disk as an RGB uint8 NumPy array."""
    path = Path(image_path)
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is not None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Fallback to Pillow for non-ASCII paths on Windows
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def crop_retinal_fov(
    rgb_image: np.ndarray,
    threshold: int = config.FOV_THRESHOLD,
) -> np.ndarray:
    """Crop black background borders outside the retinal field of view."""
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got {rgb_image.shape}")

    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    mask = gray > threshold
    if not np.any(mask):
        return rgb_image

    row_indices = np.where(np.any(mask, axis=1))[0]
    col_indices = np.where(np.any(mask, axis=0))[0]
    r_min, r_max = int(row_indices[0]), int(row_indices[-1])
    c_min, c_max = int(col_indices[0]), int(col_indices[-1])
    return rgb_image[r_min : r_max + 1, c_min : c_max + 1]


def apply_ben_graham(
    rgb_image: np.ndarray,
    sigma: float = config.BEN_GRAHAM_SIGMA,
) -> np.ndarray:
    """Apply Ben Graham local illumination normalization using Gaussian blur."""
    blurred = cv2.GaussianBlur(rgb_image, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return cv2.addWeighted(rgb_image, 4.0, blurred, -4.0, 128.0)


def apply_green_channel_clahe(
    rgb_image: np.ndarray,
    clip_limit: float = config.CLAHE_CLIP_LIMIT,
    tile_grid_size: Tuple[int, int] = config.CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    """Apply CLAHE exclusively to the green channel of an RGB image."""
    out = rgb_image.copy()
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    out[:, :, 1] = clahe.apply(out[:, :, 1])
    return out


def resize_bicubic(
    rgb_image: np.ndarray,
    img_size: int = config.IMG_SIZE,
) -> np.ndarray:
    """Resize RGB image to (img_size, img_size) with bicubic interpolation in [0, 255]."""
    resized = cv2.resize(rgb_image, (img_size, img_size), interpolation=cv2.INTER_CUBIC)
    return np.clip(resized, 0, 255).astype(np.uint8)


def preprocess_array(
    rgb_image: np.ndarray,
    mode: str = config.DEFAULT_PREPROCESS_MODE,
    img_size: int = config.IMG_SIZE,
    fov_threshold: int = config.FOV_THRESHOLD,
    sigma: float = config.BEN_GRAHAM_SIGMA,
    clip_limit: float = config.CLAHE_CLIP_LIMIT,
    tile_grid_size: Tuple[int, int] = config.CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    """Run deterministic retinal preprocessing and return RGB uint8 array in [0, 255]."""
    if mode not in config.PREPROCESS_MODES:
        raise ValueError(f"Unknown preprocess mode '{mode}'. Expected one of {config.PREPROCESS_MODES}.")

    processed = crop_retinal_fov(rgb_image, threshold=fov_threshold)
    if mode == "ben_graham_clahe":
        processed = apply_ben_graham(processed, sigma=sigma)
        processed = apply_green_channel_clahe(
            processed,
            clip_limit=clip_limit,
            tile_grid_size=tile_grid_size,
        )

    return resize_bicubic(processed, img_size=img_size)


def preprocess_fundus(
    image: Union[np.ndarray, Image.Image, Path, str],
    mode: str = config.DEFAULT_PREPROCESS_MODE,
    img_size: int = config.IMG_SIZE,
) -> np.ndarray:
    """Preprocess a fundus image (array, PIL Image, or path) in [0, 255] RGB."""
    if isinstance(image, (Path, str)):
        rgb = load_rgb_image(image)
    elif isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        rgb = np.asarray(image, dtype=np.uint8)
    return preprocess_array(rgb, mode=mode, img_size=img_size)


def preprocess_image(
    image_path: Union[Path, str],
    mode: str = config.DEFAULT_PREPROCESS_MODE,
    img_size: int = config.IMG_SIZE,
) -> np.ndarray:
    """Load an image file and apply deterministic retinal preprocessing."""
    rgb = load_rgb_image(image_path)
    return preprocess_array(rgb, mode=mode, img_size=img_size)


def build_tf_dataset(
    csv_path: Union[Path, str],
    training: bool = False,
    batch_size: int = config.BATCH_SIZE,
    mode: str = config.DEFAULT_PREPROCESS_MODE,
    img_size: int = config.IMG_SIZE,
    seed: int = config.SEED,
    shuffle_buffer: Optional[int] = None,
    project_root: Path = config.PROJECT_ROOT,
):
    """Build a TensorFlow Dataset from a manifest CSV with values in [0, 255].

    On-the-fly augmentations (random flips, mild rotation, mild zoom and
    brightness jitter) are applied ONLY when ``training=True``.
    """
    import tensorflow as tf

    if mode not in config.PREPROCESS_MODES:
        raise ValueError(f"Unknown preprocess mode '{mode}'. Expected one of {config.PREPROCESS_MODES}.")

    df = pd.read_csv(csv_path, keep_default_na=False)
    if df.empty:
        raise ValueError(f"Manifest CSV is empty: {csv_path}")

    resolved_paths: List[str] = []
    label_indices: List[int] = []
    for _, row in df.iterrows():
        raw_path = Path(str(row["image_path"]))
        abs_path = raw_path if raw_path.is_absolute() else (project_root / raw_path)
        label_name = str(row["label"])
        if label_name not in config.CLASS_TO_IDX:
            raise ValueError(f"Unknown class label '{label_name}' in {csv_path}")
        resolved_paths.append(str(abs_path))
        label_indices.append(config.CLASS_TO_IDX[label_name])

    path_tensor = tf.constant(resolved_paths, dtype=tf.string)
    label_tensor = tf.constant(label_indices, dtype=tf.int32)
    dataset = tf.data.Dataset.from_tensor_slices((path_tensor, label_tensor))

    if training:
        buf_size = shuffle_buffer if shuffle_buffer is not None else min(len(resolved_paths), 1024)
        dataset = dataset.shuffle(
            buffer_size=max(buf_size, 1),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def _np_preprocess(path_bytes: bytes) -> np.ndarray:
        path_str = path_bytes.decode("utf-8")
        arr = preprocess_image(path_str, mode=mode, img_size=img_size)
        return arr.astype(np.float32)

    def _load_and_preprocess(path: tf.Tensor, label: tf.Tensor):
        img = tf.numpy_function(func=_np_preprocess, inp=[path], Tout=tf.float32)
        img.set_shape((img_size, img_size, config.IMG_CHANNELS))
        label.set_shape(())
        return img, label

    dataset = dataset.map(_load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)

    if training:
        # Instantiate augmentation layers outside tf.function scope
        random_rotation = tf.keras.layers.RandomRotation(
            factor=0.05,
            fill_mode="constant",
            fill_value=0.0,
            seed=seed,
        )
        random_zoom = tf.keras.layers.RandomZoom(
            height_factor=(-0.08, 0.08),
            width_factor=(-0.08, 0.08),
            fill_mode="constant",
            fill_value=0.0,
            seed=seed,
        )

        def _augment(img: tf.Tensor, label: tf.Tensor):
            img = tf.image.random_flip_left_right(img, seed=seed)
            img = tf.image.random_flip_up_down(img, seed=seed + 1)
            batched = tf.expand_dims(img, axis=0)
            batched = random_rotation(batched, training=True)
            batched = random_zoom(batched, training=True)
            img = tf.squeeze(batched, axis=0)
            img = tf.image.random_brightness(img, max_delta=15.0, seed=seed + 2)
            img = tf.clip_by_value(img, 0.0, 255.0)
            img.set_shape((img_size, img_size, config.IMG_CHANNELS))
            return img, label

        dataset = dataset.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def generate_comparison_grid(
    image_paths: Sequence[Union[Path, str]],
    labels: Optional[Sequence[str]] = None,
    output_path: Union[Path, str] = config.PREPROCESSING_COMPARISON_PATH,
    img_size: int = config.IMG_SIZE,
) -> Path:
    """Save a side-by-side comparison grid (Original | raw_crop | ben_graham_clahe)."""
    paths = [Path(p) for p in image_paths]
    if not paths:
        raise ValueError("At least one image path is required to generate the comparison grid.")

    n_rows = len(paths)
    fig, axes = plt.subplots(n_rows, 3, figsize=(12, 3.6 * n_rows), squeeze=False)
    col_titles = ["Original", "Mode: raw_crop", "Mode: ben_graham_clahe"]

    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=11, fontweight="bold")

    for row_idx, path in enumerate(paths):
        raw_rgb = load_rgb_image(path)
        raw_crop_img = preprocess_array(raw_rgb, mode="raw_crop", img_size=img_size)
        clahe_img = preprocess_array(raw_rgb, mode="ben_graham_clahe", img_size=img_size)

        row_label = labels[row_idx] if labels and row_idx < len(labels) else path.name
        panels = [raw_rgb, raw_crop_img, clahe_img]
        for col_idx, panel in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(row_label, fontsize=10, fontweight="bold")

    plt.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_file


def _collect_cli_samples(
    manifest_path: Optional[Path],
    explicit_images: Sequence[Path],
    num_samples: int,
    project_root: Path = config.PROJECT_ROOT,
) -> Tuple[List[Path], List[str]]:
    """Resolve sample image paths and labels for CLI visualization."""
    if explicit_images:
        return list(explicit_images[:num_samples]), [p.stem for p in explicit_images[:num_samples]]

    candidates = [manifest_path] if manifest_path is not None else [
        config.TRAIN_MANIFEST_PATH,
        config.MASTER_MANIFEST_PATH,
    ]
    for cand in candidates:
        if cand is not None and cand.exists():
            df = pd.read_csv(cand, keep_default_na=False)
            if not df.empty:
                sampled = df.head(num_samples)
                paths = [
                    (Path(p) if Path(p).is_absolute() else project_root / p)
                    for p in sampled["image_path"]
                ]
                lbls = [
                    f"{row['label']} ({row['image_id']})"
                    for _, row in sampled.iterrows()
                ]
                return paths, lbls

    # Fallback to demo_samples/ if manifests are empty
    demo_files = sorted(
        p
        for p in config.DEMO_SAMPLES_DIR.glob("*")
        if p.is_file() and p.suffix.lower() in config.SUPPORTED_IMAGE_EXTENSIONS
    )
    if demo_files:
        chosen = demo_files[:num_samples]
        return chosen, [p.stem for p in chosen]

    return [], []


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for preprocessing comparison grid generation."""
    parser = argparse.ArgumentParser(
        description="Generate a before/after retinal preprocessing comparison grid."
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Optional CSV manifest path.")
    parser.add_argument(
        "--images",
        type=Path,
        nargs="*",
        default=[],
        help="Optional explicit image paths to visualize.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.PREPROCESSING_COMPARISON_PATH,
        help="Output figure path.",
    )
    parser.add_argument("--num-samples", type=int, default=4, help="Number of sample rows.")
    parser.add_argument("--img-size", type=int, default=config.IMG_SIZE, help="Target image size.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entrypoint to generate preprocessing comparison grid."""
    args = parse_args(argv)
    paths, labels = _collect_cli_samples(
        manifest_path=args.manifest,
        explicit_images=args.images,
        num_samples=args.num_samples,
    )
    if not paths:
        raise FileNotFoundError(
            "No sample images found in manifests, --images, or demo_samples/."
        )
    saved = generate_comparison_grid(
        image_paths=paths,
        labels=labels,
        output_path=args.output,
        img_size=args.img_size,
    )
    print(f"Saved preprocessing comparison grid to {saved}")


if __name__ == "__main__":
    main()
