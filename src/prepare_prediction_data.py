from pathlib import Path

import cv2
import numpy as np

DATASET_ROOT = Path(
    r"C:\Users\eweli\Downloads\AICity21-Track4-Anomaly-Detection\AIC21-Track4-Anomaly-Detection"
)
TRAIN_DIR = DATASET_ROOT / "aic21-track4-train-data"
ANNOTATIONS = DATASET_ROOT / "train-anomaly-results.txt"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TARGET_FPS = 1
WIDTH = 128
HEIGHT = 64

OUTPUT_DIR = PROJECT_ROOT / "data" / f"prediction_train_{TARGET_FPS}fps"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

anomalous_videos = set()

with open(ANNOTATIONS, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if parts:
            anomalous_videos.add(int(parts[0]))

video_paths = sorted(
    TRAIN_DIR.glob("*.mp4"),
    key=lambda path: int(path.stem)
)

normal_videos = [
    path for path in video_paths
    if int(path.stem) not in anomalous_videos
]

print(f"Nagrania normalne: {len(normal_videos)}")

total_frames = 0

for index, video_path in enumerate(normal_videos, start=1):
    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_step = max(1, round(fps / TARGET_FPS))

    frames = []
    frame_number = 0

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        if frame_number % frame_step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (WIDTH, HEIGHT))
            frames.append(gray)

        frame_number += 1

    cap.release()

    frames = np.asarray(frames, dtype=np.uint8)

    output_path = OUTPUT_DIR / f"{video_path.stem}.npy"
    np.save(output_path, frames)

    total_frames += len(frames)

    print(
        f"[{index}/{len(normal_videos)}] "
        f"{video_path.name}: {len(frames)} klatek"
    )

print(f"Łącznie zapisano: {total_frames} klatek")
print(f"Folder: {OUTPUT_DIR}")