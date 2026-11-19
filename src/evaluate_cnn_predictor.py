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
MODEL_PATH = PROJECT_ROOT / "results" / "cnn_predictor_1fps.keras"
RESULTS_PATH = PROJECT_ROOT / "results" / "cnn_predictor_validation_1fps.csv"

VALIDATION = [14, 35, 51, 73, 91]

TARGET_FPS = 1
WIDTH = 128
HEIGHT = 64
SMOOTH_WINDOW = 5

annotations = {}

with open(ANNOTATIONS, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()

        if len(parts) == 3:
            video, start, end = map(int, parts)
            annotations.setdefault(video, []).append((start, end))

model = keras.models.load_model(MODEL_PATH)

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

    x = frames[:-1]
    y = frames[1:]
    target_times = times[1:]

    predictions = model.predict(
        x,
        batch_size=32,
        verbose=0
    )

    scores = np.mean(
        np.square(y - predictions),
        axis=(1, 2, 3)
    )

    if SMOOTH_WINDOW > 1:
        kernel = np.ones(SMOOTH_WINDOW) / SMOOTH_WINDOW
        scores = np.convolve(scores, kernel, mode="same")

    labels = np.zeros(len(target_times), dtype=np.int32)

    for start, end in annotations[video_number]:
        labels[
            (target_times >= start) &
            (target_times <= end)
        ] = 1

    roc_auc = roc_auc_score(labels, scores)
    pr_auc = average_precision_score(labels, scores)

    normal_scores = scores[labels == 0]
    anomaly_scores = scores[labels == 1]

    results.append(
        {
            "video": f"{video_number}.mp4",
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "normal_mean": np.mean(normal_scores),
            "normal_median": np.median(normal_scores),
            "anomaly_mean": np.mean(anomaly_scores),
            "anomaly_median": np.median(anomaly_scores),
        }
    )

    print(f"{video_number}.mp4")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")
    print(f"Normal mean: {np.mean(normal_scores):.6f}")
    print(f"Anomaly mean: {np.mean(anomaly_scores):.6f}")
    print()

df = pd.DataFrame(results)
df.to_csv(RESULTS_PATH, index=False)

print(df)
print()
print(f"Średni ROC AUC: {df['roc_auc'].mean():.4f}")
print(f"Średni PR AUC: {df['pr_auc'].mean():.4f}")
print(f"Wyniki zapisane: {RESULTS_PATH}")