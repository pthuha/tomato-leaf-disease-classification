"""Model 2 (Custom CNN) & Model 3 (VGG16 Transfer Learning) với TensorFlow/Keras."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16, vgg16
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

import evaluate


def build_custom_cnn(
    num_classes: int, input_shape: tuple[int, int, int] = (128, 128, 3)
) -> tf.keras.Model:
    """CNN 3 block (Conv-BN-ReLU-Pool) + GlobalAveragePooling2D."""
    layer_list: list[layers.Layer] = [layers.Input(shape=input_shape)]
    for filters in (32, 64, 128):
        layer_list.extend(
            [
                layers.Conv2D(filters, 3, padding="same", use_bias=False),
                layers.BatchNormalization(),
                layers.ReLU(),
                layers.MaxPooling2D(2),
            ]
        )
    layer_list.extend(
        [
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.4),
            layers.Dense(128, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    return models.Sequential(layer_list, name="custom_cnn")


def build_vgg16(
    num_classes: int,
    input_shape: tuple[int, int, int] = (224, 224, 3),
    weights: str | None = "imagenet",
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """VGG16 backbone đóng băng + GlobalAveragePooling2D classification head."""
    base_model = VGG16(weights=weights, include_top=False, input_shape=input_shape)
    base_model.trainable = False

    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=base_model.input, outputs=outputs, name="vgg16")
    return model, base_model


def unfreeze_block5(base_model: tf.keras.Model) -> None:
    """Chỉ mở khóa block5 của VGG16 để fine-tune."""
    base_model.trainable = True
    for layer in base_model.layers:
        layer.trainable = layer.name.startswith("block5")


def make_datasets(
    data_dir: Path,
    img_size: tuple[int, int],
    batch_size: int,
    seed: int,
    preprocess_fn,
):
    """Tạo train/val/test tf.data.Dataset với augmentation cho train và kiểm tra khớp lớp."""
    for split_name in ("train", "val", "test"):
        if not (data_dir / split_name).is_dir():
            raise FileNotFoundError(f"Thiếu thư mục split: {data_dir / split_name}")

    train_raw = tf.keras.utils.image_dataset_from_directory(
        data_dir / "train",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        data_dir / "val",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )
    test_raw = tf.keras.utils.image_dataset_from_directory(
        data_dir / "test",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )

    class_names = list(train_raw.class_names)
    if list(val_raw.class_names) != class_names or list(test_raw.class_names) != class_names:
        raise ValueError("Danh sách lớp giữa train/val/test không khớp nhau.")

    augment = models.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ],
        name="train_augment",
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_raw.map(
        lambda x, y: (preprocess_fn(augment(x, training=True)), y),
        num_parallel_calls=autotune,
    ).prefetch(autotune)
    val_ds = val_raw.map(
        lambda x, y: (preprocess_fn(x), y), num_parallel_calls=autotune
    ).prefetch(autotune)
    test_ds = test_raw.map(
        lambda x, y: (preprocess_fn(x), y), num_parallel_calls=autotune
    ).prefetch(autotune)

    y_test = np.concatenate([y.numpy() for _, y in test_raw], axis=0)
    return class_names, train_ds, val_ds, test_ds, y_test


def merge_histories(h1, h2) -> dict[str, list[float]]:
    """Nối history của giai đoạn 1 và giai đoạn 2 khi fine-tune."""
    keys = ("accuracy", "val_accuracy", "loss", "val_loss")
    return {k: list(h1.history.get(k, [])) + list(h2.history.get(k, [])) for k in keys}


def make_callbacks(
    model_path: Path,
    patience: int,
    min_lr: float,
    initial_value_threshold: float | None = None,
) -> list:
    """Tạo bộ callback chuẩn (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint)."""
    ckpt_kwargs = {"monitor": "val_loss", "save_best_only": True}
    if initial_value_threshold is not None:
        ckpt_kwargs["initial_value_threshold"] = initial_value_threshold
    return [
        EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=min_lr),
        ModelCheckpoint(model_path, **ckpt_kwargs),
    ]


def train_vgg16_two_stage(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    train_ds,
    val_ds,
    model_path: Path,
    epochs: int,
    finetune_epochs: int,
) -> dict[str, list[float]]:
    """Huấn luyện VGG16 theo 2 giai đoạn: đóng băng backbone rồi fine-tune block5."""
    model.compile(
        optimizer=Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    print("=== Stage 1: Huấn luyện head (đóng băng VGG16 backbone) ===")
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=make_callbacks(model_path, patience=4, min_lr=1e-6),
    )
    if finetune_epochs <= 0:
        return h1.history

    best_s1_val_loss = min(h1.history["val_loss"])
    print("=== Stage 2: Fine-tune block5 VGG16 ===")
    # Keras 2.15 EarlyStopping only restores weights when it stops early; reload best Stage 1 checkpoint.
    best_s1 = tf.keras.models.load_model(model_path, compile=False)
    model.set_weights(best_s1.get_weights())
    del best_s1
    unfreeze_block5(base_model)
    model.compile(
        optimizer=Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=finetune_epochs,
        callbacks=make_callbacks(
            model_path,
            patience=4,
            min_lr=1e-7,
            initial_value_threshold=best_s1_val_loss,
        ),
    )
    return merge_histories(h1, h2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện Custom CNN hoặc VGG16 Transfer Learning."
    )
    parser.add_argument("--model", choices=["custom_cnn", "vgg16"], required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--finetune-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.models_dir / f"{args.model}.keras"

    if args.model == "custom_cnn":
        img_size = (128, 128)
        preprocess_fn = lambda x: tf.cast(x, tf.float32) / 255.0
        epochs = args.epochs if args.epochs is not None else 20
    else:
        img_size = (224, 224)
        preprocess_fn = lambda x: vgg16.preprocess_input(tf.cast(x, tf.float32))
        epochs = args.epochs if args.epochs is not None else 10

    if epochs < 1:
        raise ValueError("--epochs phải >= 1.")
    if args.finetune_epochs < 0:
        raise ValueError("--finetune-epochs phải >= 0.")

    class_names, train_ds, val_ds, test_ds, y_test = make_datasets(
        data_dir=args.data_dir,
        img_size=img_size,
        batch_size=args.batch_size,
        seed=args.seed,
        preprocess_fn=preprocess_fn,
    )

    t0 = time.perf_counter()
    if args.model == "custom_cnn":
        model = build_custom_cnn(len(class_names), input_shape=(*img_size, 3))
        model.compile(
            optimizer=Adam(1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        hist = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=make_callbacks(model_path, patience=5, min_lr=1e-6),
        )
        history_dict = hist.history
    else:
        model, base_model = build_vgg16(len(class_names), input_shape=(*img_size, 3))
        history_dict = train_vgg16_two_stage(
            model=model,
            base_model=base_model,
            train_ds=train_ds,
            val_ds=val_ds,
            model_path=model_path,
            epochs=epochs,
            finetune_epochs=args.finetune_epochs,
        )

    train_seconds = time.perf_counter() - t0
    best_model = tf.keras.models.load_model(model_path, compile=False)
    (args.models_dir / f"{args.model}_classes.json").write_text(
        json.dumps(class_names, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    t1 = time.perf_counter()
    probs = best_model.predict(test_ds, verbose=0)
    infer_ms = ((time.perf_counter() - t1) / len(y_test)) * 1000.0
    y_pred = np.argmax(probs, axis=1)

    evaluate.plot_history(history_dict, model_name=args.model, results_dir=args.results_dir)
    evaluate.save_eval_outputs(
        model_name=args.model,
        y_true=y_test,
        y_pred=y_pred,
        class_names=class_names,
        results_dir=args.results_dir,
        extra={
            "train_seconds": round(train_seconds, 2),
            "infer_ms_per_image": round(infer_ms, 3),
        },
    )


if __name__ == "__main__":
    main()
