from pathlib import Path
import math
import sys

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
tf.config.experimental.enable_op_determinism()

TARGET_FPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1
SAMPLE_STRIDE = TARGET_FPS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / f"prediction_train_{TARGET_FPS}fps"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HEIGHT = 64
WIDTH = 128
BATCH_SIZE = 32
EPOCHS = 10

files = sorted(DATA_DIR.glob("*.npy"), key=lambda path: int(path.stem))

def generate_pairs():
    for file_path in files:
        frames = np.load(file_path)

        for i in range(0, len(frames) - 1, SAMPLE_STRIDE):
            x = frames[i].astype(np.float32) / 255.0
            y = frames[i + 1].astype(np.float32) / 255.0

            yield x[..., np.newaxis], y[..., np.newaxis]

total_pairs = sum(
    len(range(0, len(np.load(file_path, mmap_mode="r")) - 1, SAMPLE_STRIDE))
    for file_path in files
)

dataset = tf.data.Dataset.from_generator(
    generate_pairs,
    output_signature=(
        tf.TensorSpec(shape=(HEIGHT, WIDTH, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(HEIGHT, WIDTH, 1), dtype=tf.float32),
    ),
)

dataset = dataset.apply(
    tf.data.experimental.assert_cardinality(total_pairs)
)

dataset = dataset.shuffle(
    buffer_size=4096,
    seed=42,
    reshuffle_each_iteration=True,
)

dataset = dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

inputs = keras.Input(shape=(HEIGHT, WIDTH, 1))

x = layers.Conv2D(16, 3, activation="relu", padding="same")(inputs)
x = layers.MaxPooling2D(2, padding="same")(x)
x = layers.Conv2D(8, 3, activation="relu", padding="same")(x)
x = layers.MaxPooling2D(2, padding="same")(x)
x = layers.Conv2D(8, 3, activation="relu", padding="same")(x)
x = layers.UpSampling2D(2)(x)
x = layers.Conv2D(8, 3, activation="relu", padding="same")(x)
x = layers.UpSampling2D(2)(x)
x = layers.Conv2D(16, 3, activation="relu", padding="same")(x)

outputs = layers.Conv2D(1, 3, activation="sigmoid", padding="same")(x)

model = keras.Model(inputs, outputs)

model.compile(
    optimizer="adam",
    loss="mse",
)

model.summary()

print(f"FPS: {TARGET_FPS}")
print(f"Krok próbkowania treningowego: {SAMPLE_STRIDE}")
print(f"Liczba nagrań: {len(files)}")
print(f"Liczba par treningowych: {total_pairs}")
print(f"Liczba batchy na epokę: {math.ceil(total_pairs / BATCH_SIZE)}")

model.fit(
    dataset,
    epochs=EPOCHS,
)

output_path = RESULTS_DIR / f"cnn_predictor_{TARGET_FPS}fps.keras"
model.save(output_path)

print(f"Model zapisany: {output_path}")