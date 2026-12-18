"""Model architectures, in-graph preprocessing, and Grad-CAM layer helpers."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import keras
import tensorflow as tf

from src import config


SUPPORTED_ARCHS = ("efficientnetb0", "vgg16", "resnet152v2")

_LAST_CONV_LAYER_NAMES: Dict[str, str] = {
    "efficientnetb0": "top_conv",
    "vgg16": "block5_conv3",
    "resnet152v2": "conv5_block3_3_conv",
}

_UNFREEZE_FROM_RATIO: Dict[str, float] = {
    "efficientnetb0": 0.70,
    "vgg16": 0.75,
    "resnet152v2": 0.80,
}


@keras.saving.register_keras_serializable(package="DeepDiabetic")
class BackbonePreprocess(tf.keras.layers.Layer):
    """Serializable layer wrapping exact Keras application ``preprocess_input``."""

    def __init__(self, arch_name: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.arch_name = normalize_arch_name(arch_name)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        x = tf.cast(inputs, tf.float32)
        if self.arch_name == "efficientnetb0":
            return tf.keras.applications.efficientnet.preprocess_input(x)
        if self.arch_name == "vgg16":
            return tf.keras.applications.vgg16.preprocess_input(x)
        if self.arch_name == "resnet152v2":
            return tf.keras.applications.resnet_v2.preprocess_input(x)
        raise ValueError(f"Unsupported architecture: {self.arch_name}")

    def get_config(self) -> Dict[str, object]:
        cfg = super().get_config()
        cfg.update({"arch_name": self.arch_name})
        return cfg


def normalize_arch_name(arch_name: str) -> str:
    """Normalize and validate an architecture identifier."""
    norm = arch_name.strip().lower().replace("-", "").replace("_", "")
    if norm not in SUPPORTED_ARCHS:
        raise ValueError(
            f"Unsupported architecture '{arch_name}'. Choose from {SUPPORTED_ARCHS}."
        )
    return norm


def _create_backbone(
    arch_name: str,
    input_shape: Tuple[int, int, int],
    weights: Optional[str],
) -> tf.keras.Model:
    """Instantiate a pretrained ImageNet backbone with ``include_top=False``."""
    if arch_name == "efficientnetb0":
        return tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights=weights,
            input_shape=input_shape,
        )
    if arch_name == "vgg16":
        return tf.keras.applications.VGG16(
            include_top=False,
            weights=weights,
            input_shape=input_shape,
        )
    if arch_name == "resnet152v2":
        return tf.keras.applications.ResNet152V2(
            include_top=False,
            weights=weights,
            input_shape=input_shape,
        )
    raise ValueError(f"Unsupported architecture: {arch_name}")


def build_model(
    arch_name: str,
    num_classes: int = config.NUM_CLASSES,
    img_size: int = config.IMG_SIZE,
    dropout_rate: float = 0.4,
    weights: Optional[str] = "imagenet",
) -> tf.keras.Model:
    """Build a classification model wrapping backbone preprocessing and softmax head.

    Expects RGB inputs in ``[0, 255]`` and applies the exact Keras
    ``preprocess_input`` inside the model graph.
    """
    arch = normalize_arch_name(arch_name)
    input_shape = (img_size, img_size, config.IMG_CHANNELS)

    inputs = tf.keras.Input(shape=input_shape, name="input_rgb")
    preprocessed = BackbonePreprocess(arch_name=arch, name="backbone_preprocess")(inputs)

    backbone = _create_backbone(arch, input_shape=input_shape, weights=weights)
    backbone._name = f"{arch}_backbone"

    features = backbone(preprocessed)
    pooled = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(features)
    dropped = tf.keras.layers.Dropout(rate=dropout_rate, name="head_dropout")(pooled)
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="predictions",
    )(dropped)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"deepdiabetic_{arch}")
    return model


def get_backbone(model: tf.keras.Model) -> tf.keras.Model:
    """Return the nested pretrained backbone Model inside a DeepDiabetic model."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "backbone" in layer.name:
            return layer
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer
    raise ValueError("Could not locate nested backbone sub-model.")


def infer_arch_from_model(model: tf.keras.Model) -> str:
    """Infer normalized architecture name from a loaded DeepDiabetic model."""
    for candidate in SUPPORTED_ARCHS:
        if candidate in model.name.lower():
            return candidate
    backbone = get_backbone(model)
    for candidate in SUPPORTED_ARCHS:
        if candidate in backbone.name.lower():
            return candidate
    raise ValueError(f"Could not infer architecture from model name '{model.name}'.")


def get_last_conv_layer_name(arch_name: str, model: Optional[tf.keras.Model] = None) -> str:
    """Return the name of the final 4D convolutional layer for Grad-CAM."""
    arch = normalize_arch_name(arch_name)
    preferred = _LAST_CONV_LAYER_NAMES[arch]
    if model is None:
        return preferred

    backbone = get_backbone(model)
    try:
        layer = backbone.get_layer(preferred)
        if len(layer.output.shape) == 4:
            return preferred
    except ValueError:
        pass

    for layer in reversed(backbone.layers):
        if isinstance(layer, tf.keras.layers.Conv2D) and len(layer.output.shape) == 4:
            return layer.name
    raise ValueError(f"No 4D convolutional layer found in backbone for '{arch}'.")


def get_last_conv_layer(model: tf.keras.Model, arch_name: Optional[str] = None) -> tf.keras.layers.Layer:
    """Return the Layer reference for the final 4D convolutional layer."""
    arch = normalize_arch_name(arch_name) if arch_name else infer_arch_from_model(model)
    backbone = get_backbone(model)
    layer_name = get_last_conv_layer_name(arch, model=model)
    return backbone.get_layer(layer_name)


def freeze_backbone(model: tf.keras.Model) -> None:
    """Freeze all layers in the backbone for Stage 1 head warmup."""
    backbone = get_backbone(model)
    backbone.trainable = False


def unfreeze_upper_layers(
    model: tf.keras.Model,
    arch_name: Optional[str] = None,
    batch_size: int = config.BATCH_SIZE,
) -> int:
    """Unfreeze upper convolutional layers for Stage 2 fine-tuning.

    Keeps all ``BatchNormalization`` layers frozen whenever ``batch_size <= 16``.
    Returns the count of trainable layers in the backbone after configuration.
    """
    arch = normalize_arch_name(arch_name) if arch_name else infer_arch_from_model(model)
    backbone = get_backbone(model)
    backbone.trainable = True

    total_layers = len(backbone.layers)
    cutoff_idx = int(total_layers * _UNFREEZE_FROM_RATIO[arch])
    keep_bn_frozen = batch_size <= 16

    trainable_count = 0
    for idx, layer in enumerate(backbone.layers):
        if idx < cutoff_idx:
            layer.trainable = False
        elif keep_bn_frozen and isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
            trainable_count += 1

    return trainable_count
