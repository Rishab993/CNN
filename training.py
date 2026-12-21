import argparse
from pathlib import Path

import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

from keras import layers, models

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 64
EPOCHS = 10

tf.keras.utils.set_random_seed(42)


# -----------------------------
# Dataset preprocessing
# -----------------------------

def preprocess(image, label, mode):

    image = tf.cast(image, tf.float32) / 255.0

    if mode == "letters":
        # Correct EMNIST image orientation
        image = tf.transpose(image, perm=[1, 0, 2])

        # EMNIST letter labels range from 1 to 26
        label = label - 1

    return image, label


# -----------------------------
# Load dataset
# -----------------------------

def load_dataset(mode):

    dataset_name = (
        "mnist" if mode == "digits"
        else "emnist/letters"
    )

    train_ds, val_ds, test_ds = tfds.load(
        dataset_name,
        split=[
            "train[:90%]",
            "train[90%:]",
            "test"
        ],
        as_supervised=True
    )

    def prepare(ds, training=False):

        ds = ds.map(
            lambda image, label:
                preprocess(image, label, mode),
            num_parallel_calls=tf.data.AUTOTUNE
        )

        if training:
            ds = ds.shuffle(10000)

        return (
            ds.batch(BATCH_SIZE)
              .prefetch(tf.data.AUTOTUNE)
        )

    return (
        prepare(train_ds, training=True),
        prepare(val_ds),
        prepare(test_ds)
    )


# -----------------------------
# Build CNN
# -----------------------------

def build_model(num_classes):

    model = models.Sequential([

        layers.Input(shape=(28, 28, 1)),

        # Data augmentation
        layers.RandomRotation(0.05),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomZoom(0.1),

        # First convolution block
        layers.Conv2D(
            filters=32,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),

        layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # Second convolution block
        layers.Conv2D(
            filters=64,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),

        layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # Classification layers
        layers.Flatten(),

        layers.Dense(
            128,
            activation="relu"
        ),

        layers.Dropout(0.3),

        layers.Dense(
            num_classes,
            activation="softmax"
        )
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# -----------------------------
# Training graphs
# -----------------------------

def plot_history(history, mode):

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.plot(
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Model Loss")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        MODEL_DIR / f"{mode}_training.png"
    )

    plt.show()


# -----------------------------
# Train and evaluate
# -----------------------------

def train(mode, epochs):

    num_classes = 10 if mode == "digits" else 26

    print(f"\nTraining {mode} model...\n")

    train_ds, val_ds, test_ds = load_dataset(mode)

    model = build_model(num_classes)

    model.summary()

    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks
    )

    test_loss, test_accuracy = model.evaluate(
        test_ds
    )

    print(f"\nTest Loss: {test_loss:.4f}")

    print(
        f"Test Accuracy: "
        f"{test_accuracy * 100:.2f}%"
    )

    model_path = MODEL_DIR / f"{mode}.keras"

    model.save(model_path)

    print(f"Model saved to: {model_path}")

    plot_history(history, mode)


# -----------------------------
# Entry point
# -----------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["digits", "letters"],
        default="digits"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    args = parser.parse_args()

    train(args.mode, args.epochs)