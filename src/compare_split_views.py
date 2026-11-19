from pathlib import Path

import cv2
import matplotlib.pyplot as plt

DATASET_DIR = Path(
    r"C:\Users\eweli\Downloads\AICity21-Track4-Anomaly-Detection\AIC21-Track4-Anomaly-Detection\aic21-track4-train-data"
)

VALIDATION = [14, 35, 51, 73, 91]
TEST = [2, 9, 49, 74, 83]

videos = [("VAL", n) for n in VALIDATION] + [("TEST", n) for n in TEST]

fig, axes = plt.subplots(2, 5, figsize=(18, 7))

for ax, (split, number) in zip(axes.flat, videos):
    video_path = DATASET_DIR / f"{number}.mp4"

    cap = cv2.VideoCapture(str(video_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)

    ok, frame = cap.read()
    cap.release()

    if ok:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ax.imshow(frame)

    ax.set_title(f"{split} | {number}.mp4")
    ax.axis("off")

plt.tight_layout()
plt.show()