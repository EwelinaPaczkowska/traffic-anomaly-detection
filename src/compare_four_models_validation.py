from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.metrics import roc_auc_score, average_precision_score

TARGET_FPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = Path(
    r"C:\Users\eweli\Downloads\AICity21-Track4-Anomaly-Detection\AIC21-Track4-Anomaly-Detection"
)

TRAIN_DIR = DATASET_ROOT / "aic21-track4-train-data"
ANNOTATIONS = DATASET_ROOT / "train-anomaly-results.txt"

CAE_PATH = PROJECT_ROOT / "results" / f"cae_full_{TARGET_FPS}fps.keras"
CONVLSTM_AE_PATH = PROJECT_ROOT / "results" / f"convlstm_ae_full_{TARGET_FPS}fps_len5.keras"
CNN_PRED_PATH = PROJECT_ROOT / "results" / f"cnn_predictor_{TARGET_FPS}fps.keras"
CONVLSTM_PRED_PATH = PROJECT_ROOT / "results" / f"convlstm_predictor_{TARGET_FPS}fps_len5.keras"

RESULTS_PATH = PROJECT_ROOT / "results" / f"four_models_validation_{TARGET_FPS}fps_len5.csv"

VALIDATION = [14, 35, 51, 73, 91]

WIDTH = 128
HEIGHT = 64
SEQUENCE_LENGTH = 5
SMOOTH_SECONDS = 5
SMOOTH_WINDOW = TARGET_FPS * SMOOTH_SECONDS

SINGLE_BATCH_SIZE = 64
TEMPORAL_BATCH_SIZE = 8

annotations = {}

with open(ANNOTATIONS, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()

        if len(parts) == 3:
            video, start, end = map(int, parts)
            annotations.setdefault(video, []).append((start, end))

cae = keras.models.load_model(CAE_PATH)
convlstm_ae = keras.models.load_model(CONVLSTM_AE_PATH)
cnn_pred = keras.models.load_model(CNN_PRED_PATH)
convlstm_pred = keras.models.load_model(CONVLSTM_PRED_PATH)


def load_video(video_path):
    cap = cv2.VideoCapture(str(video_path))

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    frames = []
    times = []

    frame_number = 0
    next_sample_time = 0.0
    sample_interval = 1.0 / TARGET_FPS

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        current_time = frame_number / source_fps

        if current_time + 1e-9 >= next_sample_time:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (WIDTH, HEIGHT))
            gray = gray.astype(np.float32) / 255.0

            frames.append(gray[..., np.newaxis])
            times.append(current_time)

            next_sample_time += sample_interval

        frame_number += 1

    cap.release()

    return (
        np.asarray(frames, dtype=np.float32),
        np.asarray(times, dtype=np.float32)
    )


def evaluate_single(model, frames, mode):
    scores = []

    indexes = range(SEQUENCE_LENGTH, len(frames))

    for start in range(SEQUENCE_LENGTH, len(frames), SINGLE_BATCH_SIZE):
        end = min(start + SINGLE_BATCH_SIZE, len(frames))

        targets = frames[start:end]

        if mode == "cae":
            inputs = targets
        else:
            inputs = frames[start - 1:end - 1]

        outputs = model(inputs, training=False).numpy()

        batch_scores = np.mean(
            np.square(targets - outputs),
            axis=(1, 2, 3)
        )

        scores.extend(batch_scores)

    return np.asarray(scores, dtype=np.float32)


def evaluate_temporal(model, frames, mode):
    scores = []

    current = SEQUENCE_LENGTH

    while current < len(frames):
        end = min(
            current + TEMPORAL_BATCH_SIZE,
            len(frames)
        )

        inputs = []
        targets = []

        for j in range(current, end):
            if mode == "ae":
                sequence = frames[
                    j - SEQUENCE_LENGTH + 1:
                    j + 1
                ]
            else:
                sequence = frames[
                    j - SEQUENCE_LENGTH:
                    j
                ]

            inputs.append(sequence)
            targets.append(frames[j])

        inputs = np.asarray(inputs, dtype=np.float32)
        targets = np.asarray(targets, dtype=np.float32)

        outputs = model(inputs, training=False).numpy()

        batch_scores = np.mean(
            np.square(targets - outputs),
            axis=(1, 2, 3)
        )

        scores.extend(batch_scores)

        current = end

    return np.asarray(scores, dtype=np.float32)


results = []

for video_number in VALIDATION:
    print()
    print(f"Analiza {video_number}.mp4")

    video_path = TRAIN_DIR / f"{video_number}.mp4"

    frames, times = load_video(video_path)

    target_times = times[SEQUENCE_LENGTH:]

    print(f"Klatki: {len(frames)}")

    cae_scores = evaluate_single(
        cae,
        frames,
        "cae"
    )

    cnn_scores = evaluate_single(
        cnn_pred,
        frames,
        "predictor"
    )

    convlstm_ae_scores = evaluate_temporal(
        convlstm_ae,
        frames,
        "ae"
    )

    convlstm_pred_scores = evaluate_temporal(
        convlstm_pred,
        frames,
        "predictor"
    )

    scores = {
        "cae": cae_scores,
        "convlstm_ae": convlstm_ae_scores,
        "cnn_pred": cnn_scores,
        "convlstm_pred": convlstm_pred_scores,
    }

    kernel = np.ones(
        SMOOTH_WINDOW,
        dtype=np.float32
    ) / SMOOTH_WINDOW

    for name in scores:
        scores[name] = np.convolve(
            scores[name],
            kernel,
            mode="same"
        )

    labels = np.zeros(
        len(target_times),
        dtype=np.int32
    )

    for start, end in annotations[video_number]:
        labels[
            (target_times >= start) &
            (target_times <= end)
        ] = 1

    auc = {
        name: roc_auc_score(labels, value)
        for name, value in scores.items()
    }

    pr = {
        name: average_precision_score(labels, value)
        for name, value in scores.items()
    }

    results.append(
        {
            "video": f"{video_number}.mp4",
            "cae_auc": auc["cae"],
            "convlstm_ae_auc": auc["convlstm_ae"],
            "cnn_pred_auc": auc["cnn_pred"],
            "convlstm_pred_auc": auc["convlstm_pred"],
            "delta_temporal_reconstruction":
                auc["convlstm_ae"] - auc["cae"],
            "delta_prediction_single":
                auc["cnn_pred"] - auc["cae"],
            "delta_temporal_prediction":
                auc["convlstm_pred"] - auc["cnn_pred"],
            "delta_prediction_temporal":
                auc["convlstm_pred"] - auc["convlstm_ae"],
            "cae_pr": pr["cae"],
            "convlstm_ae_pr": pr["convlstm_ae"],
            "cnn_pred_pr": pr["cnn_pred"],
            "convlstm_pred_pr": pr["convlstm_pred"],
        }
    )

    print(f"CAE: {auc['cae']:.4f}")
    print(f"ConvLSTM-AE: {auc['convlstm_ae']:.4f}")
    print(f"CNN Predictor: {auc['cnn_pred']:.4f}")
    print(f"ConvLSTM Predictor: {auc['convlstm_pred']:.4f}")
    print(
        f"Delta ConvLSTM-AE - CAE: "
        f"{auc['convlstm_ae'] - auc['cae']:+.4f}"
    )
    print(
        f"Delta CNN Predictor - CAE: "
        f"{auc['cnn_pred'] - auc['cae']:+.4f}"
    )
    print(
        f"Delta ConvLSTM Predictor - CNN Predictor: "
        f"{auc['convlstm_pred'] - auc['cnn_pred']:+.4f}"
    )
    print(
        f"Delta ConvLSTM Predictor - ConvLSTM-AE: "
        f"{auc['convlstm_pred'] - auc['convlstm_ae']:+.4f}"
    )

df = pd.DataFrame(results)

df.to_csv(
    RESULTS_PATH,
    index=False
)

print()
print(df)
print()

for column in [
    "cae_auc",
    "convlstm_ae_auc",
    "cnn_pred_auc",
    "convlstm_pred_auc"
]:
    print(
        f"Średnie {column}: "
        f"{df[column].mean():.4f}"
    )

print()
print(
    f"Średnie Delta temporal reconstruction: "
    f"{df['delta_temporal_reconstruction'].mean():+.4f}"
)
print(
    f"Średnie Delta prediction single: "
    f"{df['delta_prediction_single'].mean():+.4f}"
)
print(
    f"Średnie Delta temporal prediction: "
    f"{df['delta_temporal_prediction'].mean():+.4f}"
)
print(
    f"Średnie Delta prediction temporal: "
    f"{df['delta_prediction_temporal'].mean():+.4f}"
)

print()
print(f"FPS: {TARGET_FPS}")
print(
    f"Smoothing: {SMOOTH_SECONDS} s "
    f"({SMOOTH_WINDOW} próbek)"
)
print(f"Wyniki zapisane: {RESULTS_PATH}")