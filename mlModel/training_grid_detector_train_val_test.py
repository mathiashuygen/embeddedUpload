#!/usr/bin/env python3
"""
Train a tiny 96x96 object detector from an Edge Impulse object-detection export.

Expected export layout:
    dataset/
        training/
            info.labels
            bounding_boxes.labels    # optional
            *.jpg / *.png
        testing/
            info.labels
            bounding_boxes.labels    # optional
            *.jpg / *.png

The script:
    1. Loads the Edge Impulse training split.
    2. Creates its own validation split from the training data.
    3. Trains using train/validation only.
    4. Evaluates the final model once on the untouched Edge Impulse testing split.

The model is deliberately simple and does NOT depend on Edge Impulse.
It predicts a 12x12 grid with 5 values per cell:

    [objectness, tx, ty, width, height]

where:
    objectness = probability that the dog's center lies in this cell
    tx, ty     = center offset inside the cell, each in [0, 1]
    width      = box width / image width
    height     = box height / image height

The model uses regular Conv2D layers only (no SeparableConv2D / DepthwiseConv2D),
which is intentional if you want to avoid the ESP-NN depthwise path that caused
problems in the Edge Impulse build.

This is a small, FOMO-like grid detector, but unlike FOMO it also regresses
bounding-box width and height.

Example:
    python3 training_grid_detector.py \
        --dataset /path/to/edge-impulse-export

Or explicitly:
    python3 training_grid_detector.py \
        --train-dir /path/to/edge-impulse-export/training \
        --test-dir /path/to/edge-impulse-export/testing

Outputs:
    dog_detector.keras
    dog_detector.weights.h5
    dog_detector_int8.tflite
    dog_detector_model_data.h
    detector_training_history.png
    detector_predictions.png
    detector_config.h
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from PIL import Image, ImageDraw


# ---------------------------------------------------------------------------
# Model / training configuration
# ---------------------------------------------------------------------------

# Default detector geometry.
# Input resolution and detector grid can be configured independently.
DEFAULT_IMG_SIZE = 96
DEFAULT_GRID_SIZE = 12

IMG_SIZE = DEFAULT_IMG_SIZE
GRID_SIZE = DEFAULT_GRID_SIZE
GRID_STRIDE = IMG_SIZE // GRID_SIZE

BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 1e-3
RANDOM_SEED = 42
VALIDATION_FRACTION = 0.20

OBJECT_THRESHOLD = 0.45
NMS_IOU_THRESHOLD = 0.30

# Objectness is sparse: most detector-grid cells are negatives.
# Give positive cells more weight so the network cannot win by predicting
# "nothing" everywhere.
POSITIVE_OBJECT_WEIGHT = 18.0

# Relative weight of box regression compared with objectness.
BOX_LOSS_WEIGHT = 5.0


@dataclass
class Sample:
    image_path: Path
    boxes: list[dict]


# ---------------------------------------------------------------------------
# Edge Impulse dataset loading
# ---------------------------------------------------------------------------


def build_image_index(dataset_root: Path) -> dict[str, Path]:
    """Index images recursively by relative path and basename."""
    index: dict[str, Path] = {}
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    for path in dataset_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in image_exts:
            continue

        try:
            rel = str(path.relative_to(dataset_root))
            index[rel] = path
        except ValueError:
            pass

        # Edge Impulse paths are normally unique, but basename fallback makes
        # the script resilient to a slightly different export layout.
        index.setdefault(path.name, path)

    return index


def resolve_image_path(
    dataset_root: Path,
    annotated_path: str,
    image_index: dict[str, Path],
) -> Path | None:
    """Resolve an image path from info.labels."""
    direct = dataset_root / annotated_path
    if direct.exists():
        return direct

    if annotated_path in image_index:
        return image_index[annotated_path]

    basename = Path(annotated_path).name
    return image_index.get(basename)


def load_edge_impulse_samples(dataset_root: Path, labels_path: Path) -> list[Sample]:
    """
    Load Edge Impulse info.labels.

    Positive/negative status is determined from boundingBoxes, not from the
    top-level image label. This is intentional because some exports contain
    filename-like top-level labels while their boundingBoxes are still correct.
    """
    with labels_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if "files" not in data or not isinstance(data["files"], list):
        raise ValueError(
            f"{labels_path} does not look like an Edge Impulse info.labels file "
            "(expected a top-level 'files' list)."
        )

    image_index = build_image_index(dataset_root)

    samples: list[Sample] = []
    missing = []

    for entry in data["files"]:
        annotated_path = entry.get("path")
        if not annotated_path:
            continue

        image_path = resolve_image_path(dataset_root, annotated_path, image_index)
        if image_path is None:
            missing.append(annotated_path)
            continue

        boxes = []
        for box in entry.get("boundingBoxes", []):
            if box.get("label") != "dog":
                # This trainer is one-class ("dog") by design.
                continue

            try:
                x = float(box["x"])
                y = float(box["y"])
                w = float(box["width"])
                h = float(box["height"])
            except (KeyError, TypeError, ValueError):
                continue

            if w <= 0 or h <= 0:
                continue

            boxes.append(
                {
                    "label": "dog",
                    "x": x,
                    "y": y,
                    "width": w,
                    "height": h,
                }
            )

        samples.append(Sample(image_path=image_path, boxes=boxes))

    if not samples:
        raise RuntimeError("No usable images found.")

    if missing:
        print(f"WARNING: {len(missing)} annotations had no matching image.")
        for p in missing[:10]:
            print(f"  missing: {p}")
        if len(missing) > 10:
            print("  ...")

    positives = sum(bool(s.boxes) for s in samples)
    negatives = len(samples) - positives

    print(f"Loaded {len(samples)} images")
    print(f"  positives (dog box): {positives}")
    print(f"  negatives (no box): {negatives}")

    return samples


# ---------------------------------------------------------------------------
# Target encoding
# ---------------------------------------------------------------------------


def make_grid_target(boxes: list[dict], original_w: int, original_h: int) -> np.ndarray:
    """
    Convert boxes to GRID_SIZE x GRID_SIZE x 5 target tensor.

    For every object:
      - choose the grid cell containing its center
      - obj = 1
      - tx,ty = fractional center offset inside that cell
      - w,h = normalized full-image box width/height

    Multiple objects are supported as long as their centers do not land in
    the same grid cell.
    """
    target = np.zeros((GRID_SIZE, GRID_SIZE, 5), dtype=np.float32)

    if original_w <= 0 or original_h <= 0:
        return target

    for box in boxes:
        x = box["x"] / original_w
        y = box["y"] / original_h
        w = box["width"] / original_w
        h = box["height"] / original_h

        # Clip boxes to image bounds.
        x1 = np.clip(x, 0.0, 1.0)
        y1 = np.clip(y, 0.0, 1.0)
        x2 = np.clip(x + w, 0.0, 1.0)
        y2 = np.clip(y + h, 0.0, 1.0)

        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)

        if w <= 1e-6 or h <= 1e-6:
            continue

        cx = x1 + 0.5 * w
        cy = y1 + 0.5 * h

        gx_float = cx * GRID_SIZE
        gy_float = cy * GRID_SIZE

        gx = min(GRID_SIZE - 1, max(0, int(math.floor(gx_float))))
        gy = min(GRID_SIZE - 1, max(0, int(math.floor(gy_float))))

        tx = gx_float - gx
        ty = gy_float - gy

        # In the rare case that two objects share the same cell, keep the
        # larger one.
        current_area = target[gy, gx, 3] * target[gy, gx, 4]
        new_area = w * h
        if target[gy, gx, 0] > 0.5 and current_area >= new_area:
            continue

        target[gy, gx, :] = [1.0, tx, ty, w, h]

    return target


def load_sample_numpy(sample: Sample) -> tuple[np.ndarray, np.ndarray]:
    """Load one image and construct its grid target."""
    with Image.open(sample.image_path) as im:
        im = im.convert("RGB")
        original_w, original_h = im.size
        im = im.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        image = np.asarray(im, dtype=np.float32)

    target = make_grid_target(sample.boxes, original_w, original_h)
    return image, target


# ---------------------------------------------------------------------------
# tf.data pipeline
# ---------------------------------------------------------------------------


def make_dataset(samples: list[Sample], augment: bool) -> tf.data.Dataset:
    def generator():
        for sample in samples:
            yield load_sample_numpy(sample)

    output_signature = (
        tf.TensorSpec(shape=(IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32),
        tf.TensorSpec(shape=(GRID_SIZE, GRID_SIZE, 5), dtype=tf.float32),
    )

    ds = tf.data.Dataset.from_generator(generator, output_signature=output_signature)

    if augment:
        ds = ds.shuffle(
            buffer_size=min(512, len(samples)),
            seed=RANDOM_SEED,
            reshuffle_each_iteration=True,
        )

        ds = ds.map(augment_example, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


@tf.function
def augment_example(image: tf.Tensor, target: tf.Tensor):
    """
    Camera-friendly augmentation.

    Horizontal flip also transforms the grid target:
      - columns are reversed
      - center offset tx becomes 1 - tx for positive cells
    """
    if tf.random.uniform(()) < 0.5:
        image = tf.image.flip_left_right(image)
        target = tf.reverse(target, axis=[1])

        obj = target[..., 0:1]
        tx = target[..., 1:2]
        rest = target[..., 2:5]

        tx_flipped = tf.where(obj > 0.5, 1.0 - tx, tx)
        target = tf.concat([obj, tx_flipped, rest], axis=-1)

    image = tf.image.random_brightness(image, max_delta=18.0)
    image = tf.image.random_contrast(image, lower=0.85, upper=1.15)
    image = tf.clip_by_value(image, 0.0, 255.0)

    return image, target


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def conv_block(x, filters: int, stride: int, name: str):
    """
    Regular Conv2D block.

    No depthwise/separable convolution is used, intentionally.
    """
    x = tf.keras.layers.Conv2D(
        filters,
        3,
        strides=stride,
        padding="same",
        use_bias=False,
        name=f"{name}_conv",
    )(x)
    x = tf.keras.layers.BatchNormalization(name=f"{name}_bn")(x)
    x = tf.keras.layers.ReLU(max_value=6.0, name=f"{name}_relu6")(x)
    return x


def build_detector() -> tf.keras.Model:
    """
    Build a regular-Conv2D grid detector whose downsampling depth is derived
    from IMG_SIZE / GRID_SIZE.

    Supported examples:
        96x96  -> 12x12 grid : stride 8  : 3 downsampling blocks
        128x128 -> 16x16 grid: stride 8  : 3 downsampling blocks
        128x128 -> 8x8 grid  : stride 16 : 4 downsampling blocks
        320x320 -> 20x20 grid: stride 16 : 4 downsampling blocks
    """
    if IMG_SIZE % GRID_SIZE != 0:
        raise ValueError(
            f"IMG_SIZE ({IMG_SIZE}) must be divisible by GRID_SIZE ({GRID_SIZE})."
        )

    total_stride = IMG_SIZE // GRID_SIZE

    if total_stride < 1 or (total_stride & (total_stride - 1)) != 0:
        raise ValueError(
            "IMG_SIZE / GRID_SIZE must be a power of two because each "
            f"downsampling block uses stride 2; got {total_stride}."
        )

    downsample_stages = int(math.log2(total_stride))

    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3), name="rgb_input")

    # Camera/TFLite input remains raw uint8-like RGB [0,255].
    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="normalize")(inputs)

    # Add exactly as many stride-2 blocks as required to reach GRID_SIZE.
    # Regular Conv2D only; no depthwise/separable kernels.
    filter_schedule = [16, 24, 32, 48, 64, 80]

    if downsample_stages > len(filter_schedule):
        raise ValueError(
            f"Geometry needs {downsample_stages} downsampling stages, "
            f"but only {len(filter_schedule)} are configured."
        )

    for stage in range(downsample_stages):
        x = conv_block(
            x,
            filter_schedule[stage],
            2,
            f"downsample{stage + 1}",
        )

    # Add context at the final grid resolution.
    # Scale context capacity mildly when the network is deeper.
    context_filters = max(
        48,
        filter_schedule[max(0, downsample_stages - 1)],
    )

    x = conv_block(x, context_filters, 1, "context1")
    x = conv_block(x, context_filters, 1, "context2")

    # [obj, tx, ty, w, h], all constrained to [0,1].
    outputs = tf.keras.layers.Conv2D(
        5,
        1,
        padding="same",
        activation="sigmoid",
        name="detector_head",
    )(x)

    model = tf.keras.Model(inputs, outputs, name="tiny_dog_grid_detector")

    if model.output_shape[1] != GRID_SIZE or model.output_shape[2] != GRID_SIZE:
        raise ValueError(
            f"Model produced {model.output_shape[1]}x{model.output_shape[2]} "
            f"but requested GRID_SIZE={GRID_SIZE}."
        )

    return model


# ---------------------------------------------------------------------------
# Loss and metrics
# ---------------------------------------------------------------------------


def detector_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """
    Weighted objectness BCE + Smooth-L1 box regression on positive cells only.
    """
    true_obj = y_true[..., 0]
    pred_obj = y_pred[..., 0]

    eps = tf.keras.backend.epsilon()
    pred_obj = tf.clip_by_value(pred_obj, eps, 1.0 - eps)

    bce = -(
        true_obj * tf.math.log(pred_obj)
        + (1.0 - true_obj) * tf.math.log(1.0 - pred_obj)
    )

    obj_weights = 1.0 + true_obj * (POSITIVE_OBJECT_WEIGHT - 1.0)
    obj_loss = tf.reduce_mean(bce * obj_weights)

    true_box = y_true[..., 1:5]
    pred_box = y_pred[..., 1:5]
    box_error = true_box - pred_box

    abs_error = tf.abs(box_error)
    smooth_l1 = tf.where(
        abs_error < 1.0,
        0.5 * tf.square(abs_error),
        abs_error - 0.5,
    )

    positive_mask = tf.expand_dims(true_obj, axis=-1)
    positive_count = tf.maximum(tf.reduce_sum(positive_mask), 1.0)

    box_loss = tf.reduce_sum(smooth_l1 * positive_mask) / positive_count

    return obj_loss + BOX_LOSS_WEIGHT * box_loss


def object_recall(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    true_obj = y_true[..., 0] > 0.5
    pred_obj = y_pred[..., 0] > OBJECT_THRESHOLD

    tp = tf.reduce_sum(tf.cast(tf.logical_and(true_obj, pred_obj), tf.float32))
    positives = tf.reduce_sum(tf.cast(true_obj, tf.float32))

    return tp / tf.maximum(positives, 1.0)


def object_precision(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    true_obj = y_true[..., 0] > 0.5
    pred_obj = y_pred[..., 0] > OBJECT_THRESHOLD

    tp = tf.reduce_sum(tf.cast(tf.logical_and(true_obj, pred_obj), tf.float32))
    predicted = tf.reduce_sum(tf.cast(pred_obj, tf.float32))

    return tp / tf.maximum(predicted, 1.0)


# ---------------------------------------------------------------------------
# Decode / NMS
# ---------------------------------------------------------------------------


def iou_xyxy(a, b) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0

    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def decode_predictions(
    output: np.ndarray,
    threshold: float = OBJECT_THRESHOLD,
    nms_iou: float = NMS_IOU_THRESHOLD,
) -> list[dict]:
    """Decode one 12x12x5 network output to normalized boxes."""
    candidates = []

    for gy in range(GRID_SIZE):
        for gx in range(GRID_SIZE):
            obj, tx, ty, w, h = output[gy, gx]

            if obj < threshold:
                continue

            cx = (gx + float(tx)) / GRID_SIZE
            cy = (gy + float(ty)) / GRID_SIZE

            w = float(np.clip(w, 0.0, 1.0))
            h = float(np.clip(h, 0.0, 1.0))

            x1 = np.clip(cx - 0.5 * w, 0.0, 1.0)
            y1 = np.clip(cy - 0.5 * h, 0.0, 1.0)
            x2 = np.clip(cx + 0.5 * w, 0.0, 1.0)
            y2 = np.clip(cy + 0.5 * h, 0.0, 1.0)

            candidates.append(
                {
                    "score": float(obj),
                    "box": (float(x1), float(y1), float(x2), float(y2)),
                }
            )

    candidates.sort(key=lambda x: x["score"], reverse=True)

    kept = []
    for candidate in candidates:
        if all(iou_xyxy(candidate["box"], k["box"]) < nms_iou for k in kept):
            kept.append(candidate)

    return kept


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def plot_history(history, output_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="validation")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(True)

    if "object_precision" in history.history:
        axes[1].plot(history.history["object_precision"], label="train")
        axes[1].plot(history.history["val_object_precision"], label="validation")
    axes[1].set_title("Cell precision")
    axes[1].legend()
    axes[1].grid(True)

    if "object_recall" in history.history:
        axes[2].plot(history.history["object_recall"], label="train")
        axes[2].plot(history.history["val_object_recall"], label="validation")
    axes[2].set_title("Cell recall")
    axes[2].legend()
    axes[2].grid(True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Saved {output_path}")


def visualize_predictions(
    model: tf.keras.Model,
    samples: list[Sample],
    output_path: Path,
    count: int = 12,
):
    chosen = random.sample(samples, min(count, len(samples)))

    cols = 4
    rows = math.ceil(len(chosen) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 3))
    axes = np.array(axes).reshape(-1)

    for ax, sample in zip(axes, chosen):
        image, _ = load_sample_numpy(sample)
        pred = model.predict(image[None, ...], verbose=0)[0]
        detections = decode_predictions(pred)

        display = Image.fromarray(image.astype(np.uint8))
        draw = ImageDraw.Draw(display)

        for det in detections:
            x1, y1, x2, y2 = det["box"]
            draw.rectangle(
                (
                    int(x1 * IMG_SIZE),
                    int(y1 * IMG_SIZE),
                    int(x2 * IMG_SIZE),
                    int(y2 * IMG_SIZE),
                ),
                outline="red",
                width=2,
            )
            draw.text(
                (int(x1 * IMG_SIZE), int(y1 * IMG_SIZE)),
                f"{det['score']:.2f}",
                fill="red",
            )

        ax.imshow(display)
        ax.axis("off")
        ax.set_title(
            f"GT boxes={len(sample.boxes)}, pred={len(detections)}",
            fontsize=8,
        )

    for ax in axes[len(chosen) :]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Saved {output_path}")


# ---------------------------------------------------------------------------
# TFLite INT8 export
# ---------------------------------------------------------------------------


def representative_dataset(samples: list[Sample]):
    chosen = samples[: min(150, len(samples))]

    for sample in chosen:
        image, _ = load_sample_numpy(sample)
        yield [image[None, ...].astype(np.float32)]


def export_int8_tflite(
    model: tf.keras.Model,
    representative_samples: list[Sample],
    output_path: Path,
):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_dataset(
        representative_samples
    )

    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

    # Raw camera RGB bytes in, quantized detector bytes out.
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    tflite_model = converter.convert()
    output_path.write_bytes(tflite_model)

    print(
        f"Saved {output_path} "
        f"({len(tflite_model):,} bytes / {len(tflite_model) / 1024:.1f} KiB)"
    )

    return tflite_model


def inspect_tflite(tflite_path: Path):
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    print("\nTFLite input:")
    print(f"  shape: {input_details['shape']}")
    print(f"  dtype: {input_details['dtype']}")
    print(f"  quantization: {input_details['quantization']}")

    print("TFLite output:")
    print(f"  shape: {output_details['shape']}")
    print(f"  dtype: {output_details['dtype']}")
    print(f"  quantization: {output_details['quantization']}")

    expected_input = [1, IMG_SIZE, IMG_SIZE, 3]
    expected_output = [1, GRID_SIZE, GRID_SIZE, 5]

    if list(input_details["shape"]) != expected_input:
        print(f"WARNING: expected input {expected_input}")

    if list(output_details["shape"]) != expected_output:
        print(f"WARNING: expected output {expected_output}")

    return input_details, output_details


def write_model_header(tflite_path: Path, header_path: Path):
    try:
        subprocess.run(
            [
                "xxd",
                "-i",
                "-n",
                "dog_detector_tflite",
                tflite_path.name,
                header_path.name,
            ],
            cwd=tflite_path.parent,
            check=True,
        )
    except FileNotFoundError:
        print("WARNING: xxd not installed; skipping C-header generation.")
        return

    text = header_path.read_text(encoding="utf-8")
    text = text.replace(
        "unsigned char dog_detector_tflite[] = {",
        "const unsigned char dog_detector_tflite[] = {",
        1,
    )
    text = text.replace(
        "unsigned int dog_detector_tflite_len =",
        "const unsigned int dog_detector_tflite_len =",
        1,
    )
    header_path.write_text(text, encoding="utf-8")
    print(f"Saved {header_path}")


def write_detector_config(
    output_path: Path,
    input_details,
    output_details,
):
    input_scale, input_zero_point = input_details["quantization"]
    output_scale, output_zero_point = output_details["quantization"]

    text = f"""#pragma once

// Auto-generated by training_grid_detector.py

#define DOG_DETECTOR_INPUT_WIDTH {IMG_SIZE}
#define DOG_DETECTOR_INPUT_HEIGHT {IMG_SIZE}
#define DOG_DETECTOR_GRID_WIDTH {GRID_SIZE}
#define DOG_DETECTOR_GRID_HEIGHT {GRID_SIZE}
#define DOG_DETECTOR_GRID_STRIDE {GRID_STRIDE}
#define DOG_DETECTOR_OUTPUT_CHANNELS 5

#define DOG_DETECTOR_OBJECT_THRESHOLD {OBJECT_THRESHOLD:.6f}f
#define DOG_DETECTOR_NMS_IOU_THRESHOLD {NMS_IOU_THRESHOLD:.6f}f

#define DOG_DETECTOR_INPUT_SCALE {input_scale:.12g}f
#define DOG_DETECTOR_INPUT_ZERO_POINT {input_zero_point}

#define DOG_DETECTOR_OUTPUT_SCALE {output_scale:.12g}f
#define DOG_DETECTOR_OUTPUT_ZERO_POINT {output_zero_point}

// Output channel order:
//   0 = objectness
//   1 = tx (center x offset inside grid cell)
//   2 = ty (center y offset inside grid cell)
//   3 = normalized box width
//   4 = normalized box height
"""
    output_path.write_text(text, encoding="utf-8")
    print(f"Saved {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help=(
            "Root of the Edge Impulse export containing training/ and testing/. "
            "If supplied, --train-dir defaults to DATASET/training and "
            "--test-dir defaults to DATASET/testing."
        ),
    )

    parser.add_argument(
        "--train-dir",
        type=Path,
        default=None,
        help="Training directory containing info.labels and the training images.",
    )

    parser.add_argument(
        "--test-dir",
        type=Path,
        default=None,
        help="Testing directory containing info.labels and the test images.",
    )

    parser.add_argument(
        "--train-labels",
        type=Path,
        default=None,
        help="Optional explicit path to the training info.labels file.",
    )

    parser.add_argument(
        "--test-labels",
        type=Path,
        default=None,
        help="Optional explicit path to the testing info.labels file.",
    )

    parser.add_argument(
        "--img-size",
        type=int,
        default=DEFAULT_IMG_SIZE,
        help=f"Square model input size in pixels (default: {DEFAULT_IMG_SIZE}).",
    )

    parser.add_argument(
        "--grid-size",
        type=int,
        default=None,
        help=(
            "Square detector output-grid size. If omitted, the script uses "
            "approximately the original stride-8 geometry (img_size / 8). "
            "For an architecture change at 128x128, try --grid-size 8."
        ),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=(
            "Training batch size (default: 16). For large inputs such as 320x320, "
            "use a smaller value such as 4 or 8 if GPU/CPU memory is limited."
        ),
    )

    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=VALIDATION_FRACTION,
        help=(
            "Fraction of the Edge Impulse training split to reserve for validation "
            f"(default: {VALIDATION_FRACTION:.2f})."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
    )

    args = parser.parse_args()

    if args.dataset is None and (args.train_dir is None or args.test_dir is None):
        parser.error(
            "Use either --dataset /path/to/export or both "
            "--train-dir /path/to/training and --test-dir /path/to/testing."
        )

    if not (0.05 <= args.validation_fraction <= 0.50):
        parser.error("--validation-fraction must be between 0.05 and 0.50.")

    if args.img_size <= 0:
        parser.error("--img-size must be greater than zero.")

    if args.grid_size is None:
        if args.img_size % 8 != 0:
            parser.error(
                "When --grid-size is omitted, --img-size must be divisible by 8."
            )
        args.grid_size = args.img_size // 8

    if args.grid_size <= 0:
        parser.error("--grid-size must be greater than zero.")

    if args.img_size % args.grid_size != 0:
        parser.error("--img-size must be exactly divisible by --grid-size.")

    ratio = args.img_size // args.grid_size
    if ratio < 1 or (ratio & (ratio - 1)) != 0:
        parser.error(
            "--img-size / --grid-size must be a power of two because each "
            f"downsampling block uses stride 2. Got ratio={ratio}."
        )

    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero.")

    return args


def main():
    global IMG_SIZE, GRID_SIZE, GRID_STRIDE, BATCH_SIZE

    args = parse_args()

    # Configure detector geometry from CLI options.
    IMG_SIZE = args.img_size
    GRID_SIZE = args.grid_size
    GRID_STRIDE = IMG_SIZE // GRID_SIZE
    BATCH_SIZE = args.batch_size

    print(
        f"Detector geometry: input={IMG_SIZE}x{IMG_SIZE}, "
        f"grid={GRID_SIZE}x{GRID_SIZE}, stride={GRID_STRIDE}, "
        f"downsample_stages={int(math.log2(GRID_STRIDE))}, "
        f"batch={BATCH_SIZE}"
    )

    if args.dataset is not None:
        dataset_root = args.dataset.resolve()

        train_root = (
            args.train_dir.resolve()
            if args.train_dir is not None
            else dataset_root / "training"
        )

        # Edge Impulse exports usually call this folder "testing".
        # If the export instead contains "test", accept that automatically.
        if args.test_dir is not None:
            test_root = args.test_dir.resolve()
        else:
            testing_candidate = dataset_root / "testing"
            test_candidate = dataset_root / "test"

            if testing_candidate.exists():
                test_root = testing_candidate
            elif test_candidate.exists():
                test_root = test_candidate
            else:
                test_root = testing_candidate
    else:
        train_root = args.train_dir.resolve()
        test_root = args.test_dir.resolve()

    train_labels_path = (
        args.train_labels.resolve()
        if args.train_labels is not None
        else train_root / "info.labels"
    )

    test_labels_path = (
        args.test_labels.resolve()
        if args.test_labels is not None
        else test_root / "info.labels"
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not train_root.exists():
        raise FileNotFoundError(f"Training directory not found: {train_root}")

    if not test_root.exists():
        raise FileNotFoundError(f"Testing directory not found: {test_root}")

    if not train_labels_path.exists():
        raise FileNotFoundError(f"Training labels not found: {train_labels_path}")

    if not test_labels_path.exists():
        raise FileNotFoundError(f"Testing labels not found: {test_labels_path}")

    tf.keras.utils.set_random_seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("=== Loading Edge Impulse training split ===")
    all_training_samples = load_edge_impulse_samples(
        train_root,
        train_labels_path,
    )

    print("\n=== Loading untouched Edge Impulse testing split ===")
    test_samples = load_edge_impulse_samples(
        test_root,
        test_labels_path,
    )

    # Split ONLY the Edge Impulse training data into train/validation.
    # Stratify by whether each image contains at least one dog box so that
    # positives and negatives stay balanced between the two subsets.
    presence_labels = np.array(
        [1 if sample.boxes else 0 for sample in all_training_samples],
        dtype=np.int32,
    )

    unique_classes, class_counts = np.unique(
        presence_labels,
        return_counts=True,
    )

    can_stratify = len(unique_classes) >= 2 and np.all(class_counts >= 2)

    if can_stratify:
        train_samples, val_samples = train_test_split(
            all_training_samples,
            test_size=args.validation_fraction,
            random_state=RANDOM_SEED,
            stratify=presence_labels,
        )
    else:
        print(
            "WARNING: Training split cannot be stratified because at least one "
            "presence class has fewer than 2 samples. Falling back to an "
            "unstratified validation split."
        )
        train_samples, val_samples = train_test_split(
            all_training_samples,
            test_size=args.validation_fraction,
            random_state=RANDOM_SEED,
            shuffle=True,
        )

    print("\n=== Dataset split ===")
    print(f"Training samples:   {len(train_samples)}")
    print(f"Validation samples: {len(val_samples)}")
    print(f"Testing samples:    {len(test_samples)}")

    def print_presence_stats(name, samples):
        positives = sum(bool(sample.boxes) for sample in samples)
        negatives = len(samples) - positives
        print(f"  {name:<10} positives={positives:<5} negatives={negatives:<5}")

    print("\nDog-presence balance:")
    print_presence_stats("train", train_samples)
    print_presence_stats("validation", val_samples)
    print_presence_stats("test", test_samples)

    train_ds = make_dataset(train_samples, augment=True)
    val_ds = make_dataset(val_samples, augment=False)
    test_ds = make_dataset(test_samples, augment=False)

    model = build_detector()
    model.summary()

    print(f"Parameters: {model.count_params():,}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss=detector_loss,
        metrics=[object_precision, object_recall],
    )

    weights_path = output_dir / "dog_detector.weights.h5"
    keras_path = output_dir / "dog_detector.keras"
    history_path = output_dir / "detector_training_history.png"
    validation_predictions_path = output_dir / "validation_predictions.png"
    test_predictions_path = output_dir / "test_predictions.png"
    tflite_path = output_dir / "dog_detector_int8.tflite"
    header_path = output_dir / "dog_detector_model_data.h"
    config_path = output_dir / "detector_config.h"
    test_metrics_path = output_dir / "test_metrics.txt"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=5,
            factor=0.5,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            weights_path,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # Ensure the best validation checkpoint is active.
    if weights_path.exists():
        model.load_weights(weights_path)

    # Save the final selected model.
    model.save(keras_path, include_optimizer=False)
    print(f"Saved {keras_path}")

    # Training/validation diagnostics.
    plot_history(history, history_path)
    visualize_predictions(
        model,
        val_samples,
        validation_predictions_path,
    )

    # ---------------------------------------------------------------
    # FINAL TEST EVALUATION
    # ---------------------------------------------------------------
    # The test split has not been used for optimizer updates, early
    # stopping, learning-rate scheduling, or checkpoint selection.
    print("\n=== Final evaluation on untouched Edge Impulse test split ===")

    test_results = model.evaluate(
        test_ds,
        verbose=1,
        return_dict=True,
    )

    test_lines = []
    for name, value in test_results.items():
        line = f"{name}: {float(value):.6f}"
        print(line)
        test_lines.append(line)

    test_metrics_path.write_text(
        "\n".join(test_lines) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {test_metrics_path}")

    visualize_predictions(
        model,
        test_samples,
        test_predictions_path,
    )

    # ---------------------------------------------------------------
    # INT8 EXPORT
    # ---------------------------------------------------------------
    # Representative calibration data comes from training samples only.
    export_int8_tflite(
        model,
        train_samples,
        tflite_path,
    )

    input_details, output_details = inspect_tflite(tflite_path)

    write_model_header(
        tflite_path,
        header_path,
    )

    write_detector_config(
        config_path,
        input_details,
        output_details,
    )

    print("\nDone.")
    print("Important ESP32 inference details:")
    print(f"  input:  1 x {IMG_SIZE} x {IMG_SIZE} x 3 uint8 RGB")
    print(f"  output: 1 x {GRID_SIZE} x {GRID_SIZE} x 5 uint8")
    print("  dequantize each output byte with:")
    print("      real = scale * (uint8_value - zero_point)")
    print("  then decode [objectness, tx, ty, width, height].")

    print("\nFiles written:")
    print(f"  {keras_path.name}")
    print(f"  {weights_path.name}")
    print(f"  {history_path.name}")
    print(f"  {validation_predictions_path.name}")
    print(f"  {test_predictions_path.name}")
    print(f"  {test_metrics_path.name}")
    print(f"  {tflite_path.name}")
    print(f"  {header_path.name}")
    print(f"  {config_path.name}")


if __name__ == "__main__":
    main()
