"""Streamlit interface for the Visual Incident Classification prototype."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st

from engine import CLASSES, MAX_SAMPLES, predict_image, predict_video

MODEL_PATH = Path(__file__).with_name("ain_cnn_simple.keras")
IMAGE_TYPES = {"jpg", "jpeg", "png"}
MAX_BYTES = 100 * 1024 * 1024

st.set_page_config(page_title="AIN | Visual Incident Classification", page_icon="◉", layout="wide")


@st.cache_resource
def load_model(path, modified):
    from tensorflow import keras

    return keras.models.load_model(path, compile=False)


st.title("AIN · Visual Incident Classification")
st.write("Upload an image or short video to classify **Fire, Smoke, Accident or Normal**.")
st.caption("A course research prototype. It does not locate objects or verify emergencies.")

with st.sidebar:
    st.header("Analysis settings")
    interval = st.select_slider("Sample a frame every", options=[0.25, 0.5, 1.0, 2.0],
                                value=0.5, format_func=lambda seconds: f"{seconds:g} s")
    st.caption(f"Up to {MAX_SAMPLES} video samples. Changing the interval requires a fresh analysis.")
    st.divider()
    st.header("Model at a glance")
    st.write("128 × 128 RGB · five convolution blocks · four output classes")
    st.caption("91.31% reported test accuracy on still images, not a video accuracy result.")

model_ready = MODEL_PATH.is_file()
if not model_ready:
    st.warning("To analyze media, generate ain_cnn_simple.keras with train.ipynb through Part 7a "
               "and place it next to app.py. No model file is bundled with this repository.")

media, output = st.columns([1, 1], gap="large")
with media:
    st.subheader("1. Choose a scene")
    uploaded = st.file_uploader("Image or short video", type=["jpg", "jpeg", "png", "mp4", "mov", "avi"],
                                help="Use a JPG or PNG image, or a short video. H.264 MP4 is recommended.")
    too_large = uploaded is not None and uploaded.size > MAX_BYTES
    data = uploaded.getvalue() if uploaded is not None and not too_large else None
    suffix = Path(uploaded.name).suffix.lower() if uploaded is not None else ""
    is_image = suffix.lstrip(".") in IMAGE_TYPES
    if too_large:
        st.error("Choose a file up to 100 MB.")
    elif data:
        try:
            if is_image:
                st.image(data)
            else:
                st.video(data, format=uploaded.type or "video/mp4")
        except (ValueError, RuntimeError):
            st.caption("Preview unavailable. You can still try running analysis.")
    analyze = st.button("Analyze scene", type="primary", disabled=not data or not model_ready)

cache_key = None
if data and model_ready:
    cache_key = (hashlib.sha256(data).hexdigest(), suffix, None if is_image else interval,
                 MODEL_PATH.stat().st_mtime_ns)
if uploaded is None:
    st.session_state.pop("analysis", None)

with output:
    st.subheader("2. Explore the results")
    if analyze and cache_key:
        st.session_state.pop("analysis", None)
        with st.spinner("Classifying scene…"):
            try:
                model = load_model(str(MODEL_PATH), cache_key[-1])
                if is_image:
                    result = predict_image(model, data)
                else:
                    with TemporaryDirectory(prefix="ain-") as folder:
                        path = Path(folder) / ("clip" + suffix)
                        path.write_bytes(data)
                        result = predict_video(model, path, interval)
                st.session_state["analysis"] = (cache_key, result)
            except Exception as exc:
                st.error(f"Analysis could not finish: {exc}")

    cached = st.session_state.get("analysis")
    if cached is None or cached[0] != cache_key:
        st.info("Choose a file and select Analyze scene to see the classifier output.")
    elif is_image:
        scores = cached[1]
        top = int(scores.argmax())
        st.metric("Top prediction", CLASSES[top], f"{scores[top]:.1%} model score", delta_color="off")
        st.bar_chart(pd.Series(scores, index=CLASSES, name="Model score"), sort=False)
    else:
        records, votes, winners, assumed_fps, truncated = cached[1]
        timeline = pd.DataFrame(records)
        if len(winners) == 1:
            winner = winners[0]
            st.metric("Most frequent label", winner,
                      f"{votes[winner] / len(records):.1%} of sampled frames", delta_color="off")
        else:
            st.warning("Tied labels: " + ", ".join(winners) + ". Inspect the timeline.")
        if truncated:
            st.warning(f"Stopped at {MAX_SAMPLES} samples; the remaining clip was not analyzed.")
        if assumed_fps:
            st.caption("Frame rate unavailable. Timestamps are estimated using 25 FPS.")
        st.bar_chart(pd.Series([votes[label] for label in CLASSES], index=CLASSES,
                               name="Frame votes"), sort=False)
        if len(records) > 1:
            selected = st.select_slider(
                "Inspect a sampled time", options=list(range(len(records))),
                format_func=lambda i: f'{records[i]["Time (s)"]:.2f} s',
                key="sample-" + cache_key[0] + f"-{interval:g}",
            )
        else:
            selected = 0
        row = records[selected]
        st.write(f'**{row["Time (s)"]:.2f} s · {row["Prediction"]}** '
                 f'({row["Top score"]:.1%} model score)')
        with st.expander("Frame-by-frame timeline"):
            st.dataframe(timeline, hide_index=True,
                         column_config={"Time (s)": st.column_config.NumberColumn(format="%.2f")})
        st.download_button("Download timeline CSV", timeline.to_csv(index=False),
                           file_name="ain-video-timeline.csv", mime="text/csv")

st.divider()
st.caption("Video labels summarize sampled frames. Brief incidents may be missed; "
           "a Normal label does not establish safety.")
