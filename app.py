# Visual Incident Classification - Streamlit app
# Upload an image or a short video, and the trained CNN says: Fire, Smoke, Accident or Normal.
# Run it:  streamlit run app.py   (ain_cnn_simple.keras must be in the same folder)
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

CLASSES = ["Fire", "Smoke", "Accident", "Normal"]   # same order as in training
IMG_SIZE = 128                                       # same size as in training
MODEL_PATH = Path(__file__).parent / "ain_cnn_simple.keras"


@st.cache_resource              # load the model only once, not on every click
def load_model():
    return keras.models.load_model(MODEL_PATH)


def predict_image(rgb):
    """rgb: image as a numpy array (height, width, 3). Returns the 4 class probabilities."""
    small = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
    return load_model().predict(small[None], verbose=0)[0]


def predict_video(path, every_seconds=0.5):
    """Take one frame every half second, classify each one, then majority vote."""
    video = cv2.VideoCapture(path)
    fps = video.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(fps * every_seconds))
    frames, i = [], 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if i % step == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)          # OpenCV reads BGR, the model learned RGB
            frames.append(cv2.resize(frame, (IMG_SIZE, IMG_SIZE)))
        i += 1
    video.release()
    if not frames:
        raise ValueError("Could not read any frames from the video.")
    probs = load_model().predict(np.array(frames), verbose=0)
    votes = [CLASSES[p.argmax()] for p in probs]
    return Counter(votes).most_common(1)[0][0], votes


# ---------------- The page ----------------
st.set_page_config(page_title="Visual Incident Classification", page_icon="🔥")
st.title("Visual Incident Classification · Scene Classifier")
st.write("Upload an **image** or a **short video** (a few seconds). The CNN classifies it as Fire, Smoke, Accident or Normal.")

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH.name}. Put it next to app.py.")
    st.stop()

uploaded = st.file_uploader("Choose a file", type=["jpg", "jpeg", "png", "mp4", "mov", "avi"])

if uploaded is not None:
    if uploaded.type.startswith("image"):
        data = np.frombuffer(uploaded.read(), np.uint8)
        rgb = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        st.image(rgb, width="stretch")
        probs = predict_image(rgb)
        st.subheader(f"Result: {CLASSES[probs.argmax()]} ({probs.max():.0%})")
        st.bar_chart(pd.Series(probs, index=CLASSES, name="probability"), sort=False)
    else:
        st.video(uploaded)
        with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix) as tmp:
            tmp.write(uploaded.getvalue())       # OpenCV needs a real file on disk
            tmp.flush()
            with st.spinner("Classifying frames..."):
                answer, votes = predict_video(tmp.name)
        st.subheader(f"Result: {answer}")
        st.write(f"{len(votes)} frames checked (one every half second). Votes per class:")
        st.bar_chart(pd.Series(Counter(votes)).reindex(CLASSES, fill_value=0), sort=False)