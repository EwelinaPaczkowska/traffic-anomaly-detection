from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = Path(
    r"C:\Users\eweli\Downloads\AICity21-Track4-Anomaly-Detection\AIC21-Track4-Anomaly-Detection"
)

TRAIN_DIR = DATASET_ROOT / "aic21-track4-train-data"
ANNOTATIONS = DATASET_ROOT / "train-anomaly-results.txt"

CNN_MODEL_PATH = PROJECT_ROOT / "results" / "cnn_predictor_1fps.keras"
CONVLSTM_MODEL_PATH = PROJECT_ROOT / "results" / "convlstm_predictor_1fps_len5.keras"

RESULTS_PATH = PROJECT_ROOT / "results" / "predictors_validation_1fps_len5.csv"

VALIDATION = [14, 35, 51, 73, 91]

TARGET_FPS = 1
WIDTH = 128
HEIGHT = 64
SEQUENCE_LENGTH = 5
SMOOTH_WINDOW = 5

annotations = {}

with open(ANNOTATIONS, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()

        if len(parts) == 3:
            video, start, end = map(int, parts)
            annotations.setdefault(video, []).append((start, end))

cnn_model = keras.models.load_model(CNN_MODEL_PATH)
convlstm_model = keras.models.load_model(CONVLSTM_MODEL_PATH)

results = []

for video_number in VALIDATION:
    video_path = TRAIN_DIR / f"{video_number}.mp4"

    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_step = max(1, round(fps / TARGET_FPS))

    frames = []
    times = []

    frame_number = 0

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        if frame_number % frame_step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (WIDTH, HEIGHT))
            gray = gray.astype(np.float32) / 255.0

            frames.append(gray[..., np.newaxis])
            times.append(frame_number / fps)

        frame_number += 1

    cap.release()

    frames = np.asarray(frames, dtype=np.float32)
    times = np.asarray(times, dtype=np.float32)

    cnn_x = frames[SEQUENCE_LENGTH - 1:-1]
    targets = frames[SEQUENCE_LENGTH:]
    target_times = times[SEQUENCE_LENGTH:]

    convlstm_x = np.asarray(
        [
            frames[i:i + SEQUENCE_LENGTH]
            for i in range(len(frames) - SEQUENCE_LENGTH)
        ],
        dtype=np.float32
    )

    cnn_predictions = cnn_model.predict(
        cnn_x,
        batch_size=32,
        verbose=0
    )

    convlstm_predictions = convlstm_model.predict(
        convlstm_x,
        batch_size=4,
        verbose=0
    )

    cnn_scores = np.mean(
        np.square(targets - cnn_predictions),
        axis=(1, 2, 3)
    )

    convlstm_scores = np.mean(
        np.square(targets - convlstm_predictions),
        axis=(1, 2, 3)
    )

    kernel = np.ones(SMOOTH_WINDOW) / SMOOTH_WINDOW

    cnn_scores = np.convolve(
        cnn_scores,
        kernel,
        mode="same"
    )

    convlstm_scores = np.convolve(
        convlstm_scores,
        kernel,
        mode="same"
    )

    labels = np.zeros(len(target_times), dtype=np.int32)

    for start, end in annotations[video_number]:
        labels[
            (target_times >= start) &
            (target_times <= end)
        ] = 1

    cnn_auc = roc_auc_score(labels, cnn_scores)
    convlstm_auc = roc_auc_score(labels, convlstm_scores)

    cnn_pr = average_precision_score(labels, cnn_scores)
    convlstm_pr = average_precision_score(labels, convlstm_scores)

    delta_auc = convlstm_auc - cnn_auc
    delta_pr = convlstm_pr - cnn_pr

    results.append(
        {
            "video": f"{video_number}.mp4",
            "cnn_auc": cnn_auc,
            "convlstm_auc": convlstm_auc,
            "delta_auc": delta_auc,
            "cnn_pr_auc": cnn_pr,
            "convlstm_pr_auc": convlstm_pr,
            "delta_pr_auc": delta_pr,
        }
    )

    print(f"{video_number}.mp4")
    print(f"CNN ROC AUC: {cnn_auc:.4f}")
    print(f"ConvLSTM ROC AUC: {convlstm_auc:.4f}")
    print(f"Delta AUC: {delta_auc:+.4f}")
    print(f"CNN PR AUC: {cnn_pr:.4f}")
    print(f"ConvLSTM PR AUC: {convlstm_pr:.4f}")
    print(f"Delta PR AUC: {delta_pr:+.4f}")
    print()

df = pd.DataFrame(results)
df.to_csv(RESULTS_PATH, index=False)

print(df)
print()
print(f"Średni CNN ROC AUC: {df['cnn_auc'].mean():.4f}")
print(f"Średni ConvLSTM ROC AUC: {df['convlstm_auc'].mean():.4f}")
print(f"Średnie Delta AUC: {df['delta_auc'].mean():+.4f}")
print(f"Średni CNN PR AUC: {df['cnn_pr_auc'].mean():.4f}")
print(f"Średni ConvLSTM PR AUC: {df['convlstm_pr_auc'].mean():.4f}")
print(f"Wyniki zapisane: {RESULTS_PATH}")