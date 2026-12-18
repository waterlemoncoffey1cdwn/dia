"""Two-stage training pipeline for DeepDiabetic classification models.

Stage 1: Freeze pretrained backbone and warm up classification head (Adam lr=1e-3).
Stage 2: Unfreeze upper convolutional layers (keeping BatchNorm frozen when
         batch_size <= 16) and fine-tune (Adam lr=1e-5) with ReduceLROnPlateau,
         EarlyStopping, and ModelCheckpoint saving best weights to
         ``models/{arch}_best.keras``.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from src import config
from src.models import (
    SUPPORTED_ARCHS,
    build_model,
    freeze_backbone,
    normalize_arch_name,
    unfreeze_upper_layers,
)
from src.preprocess import build_tf_dataset


@keras.saving.register_keras_serializable(package="DeepDiabetic")
class WeightedSparseCategoricalCrossentropy(tf.keras.losses.Loss):
    """Class-weighted sparse categorical cross-entropy loss."""

    def __init__(
        self,
        class_weights: Sequence[float],
        name: str = "weighted_ce",
        **kwargs,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.class_weights = [float(w) for w in class_weights]

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred_clipped = tf.clip_by_value(
            tf.cast(y_pred, tf.float32),
            1e-7,
            1.0 - 1e-7,
        )
        ce = tf.keras.losses.sparse_categorical_crossentropy(
            y_true_int,
            y_pred_clipped,
        )
        weight_table = tf.constant(self.class_weights, dtype=tf.float32)
        sample_weights = tf.gather(weight_table, y_true_int)
        return ce * sample_weights

    def get_config(self) -> Dict[str, object]:
        cfg = super().get_config()
        cfg.update({"class_weights": self.class_weights})
        return cfg


@keras.saving.register_keras_serializable(package="DeepDiabetic")
class SparseCategoricalFocalLoss(tf.keras.losses.Loss):
    """Class-weighted multi-class focal loss for imbalanced retinal labels."""

    def __init__(
        self,
        class_weights: Sequence[float],
        gamma: float = 2.0,
        name: str = "focal_loss",
        **kwargs,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.class_weights = [float(w) for w in class_weights]
        self.gamma = float(gamma)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred_clipped = tf.clip_by_value(
            tf.cast(y_pred, tf.float32),
            1e-7,
            1.0 - 1e-7,
        )
        num_classes = len(self.class_weights)
        y_one_hot = tf.one_hot(y_true_int, depth=num_classes, dtype=tf.float32)
        p_t = tf.reduce_sum(y_one_hot * y_pred_clipped, axis=-1)
        focal_factor = tf.pow(1.0 - p_t, self.gamma)
        ce = -tf.math.log(p_t)
        weight_table = tf.constant(self.class_weights, dtype=tf.float32)
        alpha_t = tf.gather(weight_table, y_true_int)
        return alpha_t * focal_factor * ce

    def get_config(self) -> Dict[str, object]:
        cfg = super().get_config()
        cfg.update(
            {
                "class_weights": self.class_weights,
                "gamma": self.gamma,
            }
        )
        return cfg


def compute_balanced_class_weights(train_df: pd.DataFrame) -> List[float]:
    """Compute balanced class weights aligned with ``config.CLASS_NAMES``."""
    y_indices = np.array(
        [config.CLASS_TO_IDX[str(lbl)] for lbl in train_df["label"]],
        dtype=np.int32,
    )
    present_classes = np.unique(y_indices)
    computed = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=y_indices,
    )
    weights = [1.0] * config.NUM_CLASSES
    for cls_idx, weight_val in zip(present_classes, computed):
        weights[int(cls_idx)] = float(weight_val)
    return weights


def build_loss(loss_name: str, class_weights: Sequence[float]) -> tf.keras.losses.Loss:
    """Instantiate the requested classification loss."""
    norm = loss_name.strip().lower()
    if norm == "weighted_ce":
        return WeightedSparseCategoricalCrossentropy(class_weights=class_weights)
    if norm == "focal":
        return SparseCategoricalFocalLoss(class_weights=class_weights, gamma=2.0)
    raise ValueError(f"Unsupported loss '{loss_name}'. Choose 'weighted_ce' or 'focal'.")


def _extract_history_rows(
    history: tf.keras.callbacks.History,
    stage_name: str,
    fallback_lr: float,
    epoch_offset: int = 0,
) -> List[Dict[str, object]]:
    """Extract normalized per-epoch metrics from a Keras History object."""
    hist = history.history
    n_epochs = len(hist.get("loss", []))
    lrs = hist.get("learning_rate", hist.get("lr", [fallback_lr] * n_epochs))

    rows: List[Dict[str, object]] = []
    for idx in range(n_epochs):
        rows.append(
            {
                "stage": stage_name,
                "epoch": epoch_offset + idx + 1,
                "loss": float(hist["loss"][idx]),
                "accuracy": float(hist.get("accuracy", [0.0] * n_epochs)[idx]),
                "val_loss": float(hist.get("val_loss", [0.0] * n_epochs)[idx]),
                "val_accuracy": float(hist.get("val_accuracy", [0.0] * n_epochs)[idx]),
                "lr": float(lrs[idx]),
            }
        )
    return rows


def _prepare_dry_run_subset(
    df: pd.DataFrame,
    max_samples: int,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Sample a stratified-ish small subset in memory for ``--dry_run``."""
    if len(df) <= max_samples:
        return df.copy()
    per_cls = max(1, max_samples // max(df["label"].nunique(), 1))
    sampled = (
        df.groupby("label", group_keys=False)
        .apply(lambda grp: grp.sample(n=min(len(grp), per_cls), random_state=seed))
        .reset_index(drop=True)
    )
    if len(sampled) < max_samples:
        remaining = df.drop(index=sampled.index, errors="ignore")
        extra_n = min(max_samples - len(sampled), len(remaining))
        if extra_n > 0:
            sampled = pd.concat(
                [sampled, remaining.sample(n=extra_n, random_state=seed)],
                ignore_index=True,
            )
    return sampled.iloc[:max_samples].reset_index(drop=True)


def train_model(
    arch_name: str,
    loss_name: str = "weighted_ce",
    epochs_warmup: int = 5,
    epochs_finetune: int = 25,
    batch_size: int = config.BATCH_SIZE,
    preprocess_mode: str = config.DEFAULT_PREPROCESS_MODE,
    dropout_rate: float = 0.4,
    dry_run: bool = False,
    train_csv: Path = config.TRAIN_MANIFEST_PATH,
    val_csv: Path = config.VAL_MANIFEST_PATH,
    models_dir: Path = config.MODELS_DIR,
    logs_dir: Path = config.LOGS_DIR,
    weights: Optional[str] = "imagenet",
    project_root: Path = config.PROJECT_ROOT,
) -> Path:
    """Run two-stage training and save best checkpoint and training history CSV."""
    tf.keras.utils.set_random_seed(config.SEED)
    arch = normalize_arch_name(arch_name)

    train_df = pd.read_csv(train_csv, keep_default_na=False)
    val_df = pd.read_csv(val_csv, keep_default_na=False)
    if train_df.empty or val_df.empty:
        raise ValueError(
            f"Training or validation manifest is empty (train={len(train_df)}, val={len(val_df)}). "
            "Populate data/raw/ and run `python -m src.prepare_data` first, or pass --train_csv/--val_csv."
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = models_dir / f"{arch}_best.keras"
    history_path = logs_dir / f"{arch}_history.csv"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        effective_train_csv = train_csv
        effective_val_csv = val_csv

        if dry_run:
            epochs_warmup = 1
            epochs_finetune = 1
            dry_train = _prepare_dry_run_subset(train_df, max_samples=max(batch_size * 2, 14))
            dry_val = _prepare_dry_run_subset(val_df, max_samples=max(batch_size, 7))
            effective_train_csv = tmp / "dry_train.csv"
            effective_val_csv = tmp / "dry_val.csv"
            dry_train.to_csv(effective_train_csv, index=False)
            dry_val.to_csv(effective_val_csv, index=False)
            train_df_for_weights = dry_train
        else:
            train_df_for_weights = train_df

        class_weights = compute_balanced_class_weights(train_df_for_weights)
        loss_fn = build_loss(loss_name, class_weights)

        train_ds = build_tf_dataset(
            csv_path=effective_train_csv,
            training=True,
            batch_size=batch_size,
            mode=preprocess_mode,
            img_size=config.IMG_SIZE,
            seed=config.SEED,
            project_root=project_root,
        )
        val_ds = build_tf_dataset(
            csv_path=effective_val_csv,
            training=False,
            batch_size=batch_size,
            mode=preprocess_mode,
            img_size=config.IMG_SIZE,
            seed=config.SEED,
            project_root=project_root,
        )

        model = build_model(
            arch_name=arch,
            num_classes=config.NUM_CLASSES,
            img_size=config.IMG_SIZE,
            dropout_rate=dropout_rate,
            weights=weights,
        )

        all_history_rows: List[Dict[str, object]] = []

        # Stage 1: Freeze backbone and train head (Adam lr=1e-3)
        if epochs_warmup > 0:
            freeze_backbone(model)
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                loss=loss_fn,
                metrics=["accuracy"],
            )
            warmup_hist = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=epochs_warmup,
                verbose=1,
            )
            all_history_rows.extend(
                _extract_history_rows(
                    warmup_hist,
                    stage_name="stage1_warmup",
                    fallback_lr=1e-3,
                    epoch_offset=0,
                )
            )

        # Stage 2: Unfreeze upper convolutional layers (keep BN frozen if batch_size <= 16)
        unfreeze_upper_layers(model, arch_name=arch, batch_size=batch_size)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss=loss_fn,
            metrics=["accuracy"],
        )

        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=config.LR_REDUCE_FACTOR,
                patience=config.LR_REDUCE_PATIENCE,
                min_lr=1e-7,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=config.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_loss",
                save_best_only=True,
                verbose=1,
            ),
        ]

        if epochs_finetune > 0:
            finetune_hist = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=epochs_finetune,
                callbacks=callbacks,
                verbose=1,
            )
            all_history_rows.extend(
                _extract_history_rows(
                    finetune_hist,
                    stage_name="stage2_finetune",
                    fallback_lr=1e-5,
                    epoch_offset=epochs_warmup,
                )
            )
        else:
            model.save(checkpoint_path)

    history_df = pd.DataFrame(
        all_history_rows,
        columns=["stage", "epoch", "loss", "accuracy", "val_loss", "val_accuracy", "lr"],
    )
    history_df.to_csv(history_path, index=False)
    print(f"Saved best model checkpoint to {checkpoint_path}")
    print(f"Saved training history log to {history_path}")
    return checkpoint_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for DeepDiabetic training."""
    parser = argparse.ArgumentParser(description="Train a DeepDiabetic classification model.")
    parser.add_argument(
        "--arch",
        type=str,
        required=True,
        choices=list(SUPPORTED_ARCHS),
        help="Backbone architecture to train.",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="weighted_ce",
        choices=["weighted_ce", "focal"],
        help="Loss function.",
    )
    parser.add_argument("--epochs_warmup", type=int, default=5, help="Stage 1 warmup epochs.")
    parser.add_argument("--epochs_finetune", type=int, default=25, help="Stage 2 fine-tune epochs.")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE, help="Batch size.")
    parser.add_argument(
        "--preprocess_mode",
        type=str,
        default=config.DEFAULT_PREPROCESS_MODE,
        choices=list(config.PREPROCESS_MODES),
        help="Retinal preprocessing mode.",
    )
    parser.add_argument("--dropout_rate", type=float, default=0.4, help="Head dropout rate.")
    parser.add_argument("--dry_run", action="store_true", help="Run 1 epoch on a small subset.")
    parser.add_argument("--train_csv", type=Path, default=config.TRAIN_MANIFEST_PATH)
    parser.add_argument("--val_csv", type=Path, default=config.VAL_MANIFEST_PATH)
    parser.add_argument(
        "--weights",
        type=str,
        default="imagenet",
        help="Pretrained weights ('imagenet' or 'none').",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    weights = None if args.weights.lower() == "none" else args.weights
    train_model(
        arch_name=args.arch,
        loss_name=args.loss,
        epochs_warmup=args.epochs_warmup,
        epochs_finetune=args.epochs_finetune,
        batch_size=args.batch_size,
        preprocess_mode=args.preprocess_mode,
        dropout_rate=args.dropout_rate,
        dry_run=args.dry_run,
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        weights=weights,
    )


if __name__ == "__main__":
    main()
