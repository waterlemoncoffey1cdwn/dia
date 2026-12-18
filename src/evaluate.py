"""Publication-ready evaluation across trained DeepDiabetic checkpoints."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config
from src.gradcam import generate_gradcam_grid
from src.models import SUPPORTED_ARCHS, normalize_arch_name
from src.preprocess import build_tf_dataset
from src.train import (  # noqa: F401 - ensures custom losses are registered
    SparseCategoricalFocalLoss,
    WeightedSparseCategoricalCrossentropy,
)


def compute_per_class_specificity(cm: np.ndarray) -> np.ndarray:
    """Compute per-class specificity TN / (TN + FP) from a confusion matrix."""
    total = cm.sum()
    specificities = np.zeros(cm.shape[0], dtype=np.float64)
    for idx in range(cm.shape[0]):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        tn = total - tp - fp - fn
        denom = tn + fp
        specificities[idx] = float(tn / denom) if denom > 0 else 0.0
    return specificities


def compute_ovr_roc_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = config.NUM_CLASSES,
) -> Tuple[float, List[float]]:
    """Compute macro one-vs-rest ROC-AUC and per-class OvR ROC-AUC safely."""
    per_class_auc: List[float] = []
    valid_aucs: List[float] = []
    for cls_idx in range(num_classes):
        y_bin = (y_true == cls_idx).astype(np.int32)
        if y_bin.min() == y_bin.max():
            per_class_auc.append(float("nan"))
            continue
        auc_val = float(roc_auc_score(y_bin, y_prob[:, cls_idx]))
        per_class_auc.append(auc_val)
        valid_aucs.append(auc_val)

    macro_auc = float(np.mean(valid_aucs)) if valid_aucs else float("nan")
    return macro_auc, per_class_auc


def measure_inference_latency_ms(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run warmup, then measure mean inference latency (ms/image) and collect predictions."""
    batches: List[Tuple[tf.Tensor, tf.Tensor]] = list(test_ds)
    if not batches:
        raise ValueError("Test dataset yielded zero batches.")

    # Warmup pass excluded from latency timing
    _ = model(batches[0][0], training=False)

    probs_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
    total_images = 0

    start_time = time.perf_counter()
    for batch_x, batch_y in batches:
        preds = model(batch_x, training=False)
        probs_list.append(preds.numpy())
        labels_list.append(batch_y.numpy())
        total_images += int(batch_x.shape[0])
    elapsed_sec = time.perf_counter() - start_time

    y_prob = np.concatenate(probs_list, axis=0)
    y_true = np.concatenate(labels_list, axis=0).astype(np.int32)
    latency_ms_per_img = (elapsed_sec * 1000.0) / max(total_images, 1)
    return y_true, y_prob, float(latency_ms_per_img)


def save_confusion_matrix_plots(
    cm: np.ndarray,
    arch_name: str,
    figures_dir: Path,
) -> Tuple[Path, Path]:
    """Save raw count and row-normalized confusion matrix PNGs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    raw_path = figures_dir / f"{arch_name}_confusion_matrix.png"
    norm_path = figures_dir / f"{arch_name}_confusion_matrix_normalized.png"

    # Raw counts
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=config.CLASS_NAMES,
        yticklabels=config.CLASS_NAMES,
        ax=ax,
    )
    ax.set_title(f"{arch_name.upper()} Confusion Matrix (Counts)", fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(raw_path, dpi=150)
    plt.close(fig)

    # Row-normalized percentages
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(np.float64),
        np.where(row_sums == 0, 1.0, row_sums),
    )
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=config.CLASS_NAMES,
        yticklabels=config.CLASS_NAMES,
        ax=ax,
    )
    ax.set_title(f"{arch_name.upper()} Confusion Matrix (Normalized)", fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(norm_path, dpi=150)
    plt.close(fig)

    return raw_path, norm_path


def save_training_curves_plot(
    history_csv: Path,
    arch_name: str,
    figures_dir: Path,
) -> Optional[Path]:
    """Plot train/val loss and accuracy curves from ``outputs/logs/{arch}_history.csv``."""
    if not history_csv.exists():
        return None
    hist_df = pd.read_csv(history_csv)
    if hist_df.empty:
        return None

    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / f"{arch_name}_training_curves.png"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = hist_df["epoch"]

    axes[0].plot(epochs, hist_df["loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, hist_df["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title(f"{arch_name.upper()} Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, hist_df["accuracy"], marker="o", label="Train Accuracy")
    axes[1].plot(epochs, hist_df["val_accuracy"], marker="s", label="Val Accuracy")
    axes[1].set_title(f"{arch_name.upper()} Accuracy Curve", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    if "stage" in hist_df.columns:
        stage2 = hist_df[hist_df["stage"] == "stage2_finetune"]
        if not stage2.empty and not hist_df[hist_df["stage"] == "stage1_warmup"].empty:
            boundary = float(stage2["epoch"].iloc[0]) - 0.5
            for ax in axes:
                ax.axvline(boundary, color="gray", linestyle="--", alpha=0.7, label="Fine-tune Start")
                ax.legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_macro_f1_vs_size_plot(
    comparison_df: pd.DataFrame,
    figures_dir: Path,
) -> Path:
    """Save Macro-F1 vs. Model-Size (MB) scatter comparison plot."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / "macro_f1_vs_model_size.png"

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.scatter(
        comparison_df["checkpoint_size_mb"],
        comparison_df["macro_f1"],
        s=140,
        color="#2b8cbe",
        edgecolors="black",
        zorder=3,
    )
    for _, row in comparison_df.iterrows():
        ax.annotate(
            f"{row['arch']} ({row['macro_f1']:.3f})",
            (float(row["checkpoint_size_mb"]), float(row["macro_f1"])),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_title("Macro-F1 vs. Checkpoint Size", fontweight="bold")
    ax.set_xlabel("Checkpoint File Size (MB)")
    ax.set_ylabel("Macro F1-Score")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3, zorder=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def evaluate_checkpoint(
    checkpoint_path: Path,
    arch_name: str,
    test_csv: Path,
    test_df: pd.DataFrame,
    batch_size: int = config.BATCH_SIZE,
    preprocess_mode: str = config.DEFAULT_PREPROCESS_MODE,
    metrics_dir: Path = config.METRICS_DIR,
    figures_dir: Path = config.FIGURES_DIR,
    logs_dir: Path = config.LOGS_DIR,
    project_root: Path = config.PROJECT_ROOT,
) -> Dict[str, object]:
    """Evaluate a single saved ``.keras`` checkpoint and export figures/CSVs."""
    model = tf.keras.models.load_model(checkpoint_path)

    test_ds = build_tf_dataset(
        csv_path=test_csv,
        training=False,
        batch_size=batch_size,
        mode=preprocess_mode,
        img_size=config.IMG_SIZE,
        seed=config.SEED,
        project_root=project_root,
    )

    y_true, y_prob, latency_ms = measure_inference_latency_ms(model, test_ds)
    y_pred = np.argmax(y_prob, axis=1).astype(np.int32)

    all_labels = list(range(config.NUM_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=all_labels)
    overall_acc = float(accuracy_score(y_true, y_pred))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=all_labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=all_labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true, y_pred, labels=all_labels, average=None, zero_division=0
    )
    per_spec = compute_per_class_specificity(cm)
    macro_auc, per_auc = compute_ovr_roc_auc(y_true, y_prob, num_classes=config.NUM_CLASSES)

    metrics_dir.mkdir(parents=True, exist_ok=True)
    per_class_rows = []
    for idx, cls_name in enumerate(config.CLASS_NAMES):
        per_class_rows.append(
            {
                "class_name": cls_name,
                "precision": float(per_p[idx]),
                "recall_sensitivity": float(per_r[idx]),
                "specificity": float(per_spec[idx]),
                "f1_score": float(per_f1[idx]),
                "roc_auc_ovr": float(per_auc[idx]) if not np.isnan(per_auc[idx]) else np.nan,
                "support": int(per_support[idx]),
            }
        )
    per_class_path = metrics_dir / f"{arch_name}_per_class.csv"
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)

    save_confusion_matrix_plots(cm, arch_name=arch_name, figures_dir=figures_dir)
    save_training_curves_plot(
        history_csv=logs_dir / f"{arch_name}_history.csv",
        arch_name=arch_name,
        figures_dir=figures_dir,
    )
    generate_gradcam_grid(
        model=model,
        arch_name=arch_name,
        test_df=test_df,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        output_path=figures_dir / f"{arch_name}_gradcam_grid.png",
        preprocess_mode=preprocess_mode,
        img_size=config.IMG_SIZE,
        project_root=project_root,
    )

    total_params = int(model.count_params())
    size_mb = float(checkpoint_path.stat().st_size / (1024.0 * 1024.0))

    return {
        "arch": arch_name,
        "accuracy": overall_acc,
        "macro_precision": float(macro_p),
        "macro_recall_sensitivity": float(macro_r),
        "macro_f1": float(macro_f1),
        "macro_specificity": float(np.mean(per_spec)),
        "weighted_precision": float(weighted_p),
        "weighted_recall_sensitivity": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "roc_auc_ovr_macro": macro_auc,
        "total_params": total_params,
        "checkpoint_size_mb": round(size_mb, 4),
        "inference_latency_ms_per_image": round(latency_ms, 4),
        "num_test_samples": int(len(y_true)),
    }


def _discover_checkpoints(
    arch: Optional[str],
    models_dir: Path,
) -> List[Tuple[str, Path]]:
    """Resolve target checkpoints in ``models_dir``."""
    if arch is not None:
        norm = normalize_arch_name(arch)
        ckpt = models_dir / f"{norm}_best.keras"
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        return [(norm, ckpt)]

    found: List[Tuple[str, Path]] = []
    for ckpt in sorted(models_dir.glob("*_best.keras")):
        name = ckpt.stem.replace("_best", "")
        found.append((name, ckpt))
    if not found:
        raise FileNotFoundError(f"No '*_best.keras' checkpoints found in {models_dir}")
    return found


def run_evaluation(
    arch: Optional[str] = None,
    test_csv: Path = config.TEST_MANIFEST_PATH,
    batch_size: int = config.BATCH_SIZE,
    preprocess_mode: str = config.DEFAULT_PREPROCESS_MODE,
    models_dir: Path = config.MODELS_DIR,
    metrics_dir: Path = config.METRICS_DIR,
    figures_dir: Path = config.FIGURES_DIR,
    logs_dir: Path = config.LOGS_DIR,
    project_root: Path = config.PROJECT_ROOT,
) -> pd.DataFrame:
    """Evaluate target checkpoints and update comparison metrics and plots."""
    test_df = pd.read_csv(test_csv, keep_default_na=False)
    if test_df.empty:
        raise ValueError(
            f"Test manifest is empty: {test_csv}. Populate data/raw/ and run "
            "`python -m src.prepare_data` first, or pass --test_csv."
        )

    targets = _discover_checkpoints(arch=arch, models_dir=models_dir)
    new_rows = [
        evaluate_checkpoint(
            checkpoint_path=ckpt,
            arch_name=arch_name,
            test_csv=test_csv,
            test_df=test_df,
            batch_size=batch_size,
            preprocess_mode=preprocess_mode,
            metrics_dir=metrics_dir,
            figures_dir=figures_dir,
            logs_dir=logs_dir,
            project_root=project_root,
        )
        for arch_name, ckpt in targets
    ]

    comparison_path = metrics_dir / "model_comparison.csv"
    new_df = pd.DataFrame(new_rows)
    if comparison_path.exists():
        existing_df = pd.read_csv(comparison_path)
        existing_df = existing_df[~existing_df["arch"].isin(new_df["arch"])]
        comparison_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        comparison_df = new_df

    comparison_df.to_csv(comparison_path, index=False)
    save_macro_f1_vs_size_plot(comparison_df, figures_dir=figures_dir)
    print(f"Saved model comparison metrics to {comparison_path}")
    return comparison_df


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for model evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate trained DeepDiabetic checkpoints.")
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        choices=list(SUPPORTED_ARCHS),
        help="Optional single architecture to evaluate (defaults to all checkpoints in models/).",
    )
    parser.add_argument("--test_csv", type=Path, default=config.TEST_MANIFEST_PATH)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument(
        "--preprocess_mode",
        type=str,
        default=config.DEFAULT_PREPROCESS_MODE,
        choices=list(config.PREPROCESS_MODES),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    run_evaluation(
        arch=args.arch,
        test_csv=args.test_csv,
        batch_size=args.batch_size,
        preprocess_mode=args.preprocess_mode,
    )


if __name__ == "__main__":
    main()
