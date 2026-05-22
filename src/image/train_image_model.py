import os
from pathlib import Path

import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

IMG_SIZE = (128, 128)
BATCH_SIZE = 8
EPOCHS = 3

RAW_DIR = "data/images/train_raw"
SYN_DIR = "data/images/train_synthetic"

os.makedirs("outputs/reports", exist_ok=True)


def folder_ready(folder_path: str) -> bool:
    folder = Path(folder_path)
    if not folder.exists():
        return False

    class_dirs = [d for d in folder.iterdir() if d.is_dir()]
    if len(class_dirs) < 2:
        return False

    total_images = 0
    for class_dir in class_dirs:
        total_images += len([f for f in class_dir.iterdir() if f.is_file()])

    return total_images > 0


def build_model(num_classes: int):
    model = models.Sequential([
        layers.Input(shape=(128, 128, 3)),
        layers.Rescaling(1.0 / 255),

        layers.Conv2D(16, (3, 3), activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax")
    ])
    return model


def train_on_folder(folder_path: str, label: str):
    print(f"\n=== TRAINING ON {label} ===")

    datagen = ImageDataGenerator(validation_split=0.2)

    train_data = datagen.flow_from_directory(
        folder_path,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True
    )

    val_data = datagen.flow_from_directory(
        folder_path,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )

    model = build_model(train_data.num_classes)

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        verbose=1
    )

    loss, acc = model.evaluate(val_data, verbose=0)
    print(f"{label} Accuracy: {acc:.4f}")
    return acc


def main():
    raw_ready = folder_ready(RAW_DIR)
    syn_ready = folder_ready(SYN_DIR)

    if not raw_ready:
        print(f"Training folder not ready: {RAW_DIR}")
        print("Expected structure:")
        print("data/images/train_raw/class1/*.jpg")
        print("data/images/train_raw/class2/*.jpg")
        return

    if not syn_ready:
        print(f"Training folder not ready: {SYN_DIR}")
        print("Expected structure:")
        print("data/images/train_synthetic/class1/*.jpg")
        print("data/images/train_synthetic/class2/*.jpg")
        return

    raw_acc = train_on_folder(RAW_DIR, "RAW IMAGES")
    syn_acc = train_on_folder(SYN_DIR, "SYNTHETIC IMAGES")

    results = pd.DataFrame({
        "dataset": ["Raw Images", "Synthetic Images"],
        "accuracy": [raw_acc, syn_acc]
    })

    results.to_csv("outputs/reports/image_model_results.csv", index=False)

    print("\n=== IMAGE MODEL COMPARISON ===")
    print(results)
    print("\nSaved: outputs/reports/image_model_results.csv")


if __name__ == "__main__":
    main()