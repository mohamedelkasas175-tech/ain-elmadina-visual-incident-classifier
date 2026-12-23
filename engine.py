"""Preprocessing and inference for the saved four-class CNN."""

import math
from collections import Counter

import cv2
import numpy as np

CLASSES = ("Fire", "Smoke", "Accident", "Normal")
IMAGE_SIZE = (128, 128)
MAX_SAMPLES = 240
BATCH_SIZE = 16


def _prepare(rgb):
    # The CNN contains its own rescaling layer, so keep pixel values in [0, 255].
    return cv2.resize(rgb, IMAGE_SIZE)


def _predict(model, frames):
    scores = np.asarray(model.predict(np.stack(frames), verbose=0))
    if scores.shape != (len(frames), len(CLASSES)) or not np.isfinite(scores).all():
        raise ValueError("The model did not return four valid scores per image.")
    return scores


def predict_image(model, data):
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode this image. Try a JPG or PNG.")
    return _predict(model, [_prepare(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))])[0]


def predict_video(model, path, interval):
    """Return timestamped labels and scores for a bounded sample of the video."""
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("Sampling interval must be positive.")
    capture = cv2.VideoCapture(str(path))
    rows, frames, times = [], [], []

    def flush():
        for timestamp, scores in zip(times, _predict(model, frames)):
            top = int(np.argmax(scores))
            rows.append({"Time (s)": timestamp, "Prediction": CLASSES[top],
                         "Top score": float(scores[top])})
        frames.clear()
        times.clear()

    try:
        if not capture.isOpened():
            raise ValueError("Could not open this video. Try an H.264 MP4.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        assumed_fps = not math.isfinite(fps) or fps <= 0
        if assumed_fps:
            fps = 25.0
        frame_index, next_sample = 0, 0.0
        truncated = False
        while capture.grab():
            timestamp = frame_index / fps
            frame_index += 1
            if timestamp + 1e-9 < next_sample:
                continue
            if len(rows) + len(frames) >= MAX_SAMPLES:
                truncated = True
                break
            ok, bgr = capture.retrieve()
            if not ok:
                continue
            frames.append(_prepare(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            times.append(timestamp)
            next_sample = (math.floor((timestamp + 1e-9) / interval) + 1) * interval
            if len(frames) == BATCH_SIZE:
                flush()
        if frames:
            flush()
    finally:
        capture.release()

    if not rows:
        raise ValueError("This video did not contain any readable frames.")
    votes = Counter(row["Prediction"] for row in rows)
    high = max(votes.values())
    winners = [label for label in CLASSES if votes[label] == high]
    return rows, votes, winners, assumed_fps, truncated
